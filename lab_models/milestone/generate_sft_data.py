"""
Teacher data generation for SFT training.

This script generates the SFT training dataset using the teacher model (kimi-k2).
The output follows the JSON schema defined in the specification.

Each record contains:
  - example_id, domain, question_text, answer_choices, gold_answer
  - retrieved_entries (top-3 with rank, text, cosine_similarity, entry_id)
  - teacher_output (entries_used, entries_ignored, reasoning, final_answer, is_correct)
  - For rationale variant: retrieval_rationale per entry
  - split (train/val/test)

Key design decisions:
  - Teacher output uses STRUCTURED JSON to ensure deterministic parsing
  - Dry run mode for manual verification before full generation
  - Parse success tracking with detailed failure logs
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_from_disk
from labbench_litqa2_components import LitQA2EmbeddingMemory


# ============================================================
# Configuration
# ============================================================


@dataclass
class TeacherConfig:
    """Configuration for teacher data generation."""
    
    dataset_path: str = "data/LABBench/LitQA2"
    embeddings_csv: str = "embeddings/LABBench_LitQA2.csv"
    output_path: str = "data/sft_train.json"
    eval_output_path: str = "data/sft_eval.json"
    
    teacher_model: str = "kimi-k2"
    temperature: float = 0.0
    top_k: int = 3
    
    train_split_ratio: float = 0.85
    include_rationale: bool = True
    
    max_examples: Optional[int] = None
    
    dry_run: bool = False
    dry_run_count: int = 10
    verbose: bool = False


# ============================================================
# Teacher Prompts - Structured JSON Output
# ============================================================


def build_teacher_system_prompt() -> str:
    return (
        "You are an expert biology research assistant helping to answer "
        "multiple choice questions. You have access to a set of memory entries "
        "retrieved from prior experimental knowledge. Use only the entries that "
        "are directly relevant to the question. Ignore entries that introduce "
        "unrelated information.\n\n"
        "IMPORTANT: You must output your response in a specific structured format. "
        "Follow the format instructions exactly."
    )


def build_teacher_user_prompt_structured(
    question_text: str,
    choices: Dict[str, str],
    entries: List[Dict[str, Any]],
    include_rationale: bool = True,
) -> str:
    """
    Build teacher prompt with STRUCTURED JSON output requirement.
    
    This forces deterministic parsing by requiring the model to output
    a JSON block in a specific format.
    """
    choices_str = "\n".join(f"{k}: {v}" for k, v in sorted(choices.items()))
    entries_str = "\n".join(f"[{e['rank']}] {e['text']}" for e in entries)
    
    if include_rationale:
        json_format = '''{
  "entry_assessments": [
    {"rank": 1, "relevant": true, "reason": "<one sentence explanation>"},
    {"rank": 2, "relevant": false, "reason": "<one sentence explanation>"},
    {"rank": 3, "relevant": true, "reason": "<one sentence explanation>"}
  ],
  "entries_used": [1, 3],
  "entries_ignored": [2],
  "reasoning": "<your step-by-step reasoning here>",
  "final_answer": "B"
}'''
    else:
        json_format = '''{
  "entries_used": [1, 3],
  "entries_ignored": [2],
  "reasoning": "<your step-by-step reasoning here>",
  "final_answer": "B"
}'''
    
    return f"""Question: {question_text}

Answer choices:
{choices_str}

Retrieved memory entries:
{entries_str}

Instructions:
1. For each memory entry, determine if it is relevant to answering this question.
2. Reason step by step using only the relevant entries.
3. Determine the correct answer.

After your analysis, output a JSON block in this EXACT format (no markdown code fences):
{json_format}

CRITICAL: 
- Output ONLY the JSON block, nothing else after it.
- entries_used and entries_ignored must together include all entry ranks (1, 2, 3).
- final_answer must be a single letter (A, B, C, or D).
- Do not include any text after the closing brace."""


# ============================================================
# Output Parsing - Structured JSON
# ============================================================


@dataclass
class ParseResult:
    """Result of parsing teacher output."""
    success: bool
    entries_used: List[int]
    entries_ignored: List[int]
    reasoning: str
    final_answer: str
    retrieval_rationale: Optional[List[Dict[str, Any]]]
    error_message: Optional[str] = None
    raw_output: Optional[str] = None


def parse_teacher_output_structured(
    output: str,
    num_entries: int,
    include_rationale: bool,
) -> ParseResult:
    """
    Parse teacher model output expecting STRUCTURED JSON format.
    
    Falls back to regex-based parsing if JSON parsing fails.
    """
    output = output.strip()
    
    json_match = re.search(r'\{[\s\S]*\}', output)
    
    if json_match:
        json_str = json_match.group(0)
        try:
            data = json.loads(json_str)
            
            entries_used = data.get("entries_used", [])
            entries_ignored = data.get("entries_ignored", [])
            reasoning = data.get("reasoning", "")
            final_answer = data.get("final_answer", "").strip().upper()
            
            if not entries_used and not entries_ignored:
                raise ValueError("Both entries_used and entries_ignored are empty")
            if not final_answer or final_answer not in "ABCDEFGH":
                raise ValueError(f"Invalid final_answer: {final_answer}")
            
            retrieval_rationale = None
            if include_rationale and "entry_assessments" in data:
                retrieval_rationale = []
                for assessment in data["entry_assessments"]:
                    retrieval_rationale.append({
                        "entry_rank": assessment["rank"],
                        "used": assessment["relevant"],
                        "reason": assessment["reason"],
                    })
            
            return ParseResult(
                success=True,
                entries_used=entries_used,
                entries_ignored=entries_ignored,
                reasoning=reasoning,
                final_answer=final_answer[0] if final_answer else "",
                retrieval_rationale=retrieval_rationale,
            )
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            pass
    
    return _parse_teacher_output_fallback(output, num_entries, include_rationale)


def _parse_teacher_output_fallback(
    output: str,
    num_entries: int,
    include_rationale: bool,
) -> ParseResult:
    """
    Fallback regex-based parsing for non-JSON teacher outputs.
    """
    lines = output.strip().split("\n")
    
    final_answer = ""
    for line in reversed(lines):
        line_stripped = line.strip()
        if len(line_stripped) == 1 and line_stripped.upper() in "ABCDEFGH":
            final_answer = line_stripped.upper()
            break
        match = re.search(r'\b([A-H])\b\s*$', line_stripped)
        if match:
            final_answer = match.group(1).upper()
            break
        match = re.search(r'"final_answer"\s*:\s*"([A-H])"', line_stripped, re.IGNORECASE)
        if match:
            final_answer = match.group(1).upper()
            break
    
    retrieval_rationale = []
    reasoning_start_idx = 0
    
    if include_rationale:
        entry_pattern = re.compile(
            r'Entry\s*\[(\d+)\]:\s*(relevant|not relevant)\s*[—\-–]\s*(.+)',
            re.IGNORECASE
        )
        
        for i, line in enumerate(lines):
            match = entry_pattern.match(line.strip())
            if match:
                rank = int(match.group(1))
                is_relevant = match.group(2).lower() == "relevant"
                reason = match.group(3).strip()
                retrieval_rationale.append({
                    "entry_rank": rank,
                    "used": is_relevant,
                    "reason": reason,
                })
                reasoning_start_idx = i + 1
        
        while reasoning_start_idx < len(lines) and not lines[reasoning_start_idx].strip():
            reasoning_start_idx += 1
    
    reasoning_lines = lines[reasoning_start_idx:]
    if reasoning_lines and reasoning_lines[-1].strip() == final_answer:
        reasoning_lines = reasoning_lines[:-1]
    reasoning = "\n".join(reasoning_lines).strip()
    
    if retrieval_rationale:
        entries_used = [r["entry_rank"] for r in retrieval_rationale if r["used"]]
        entries_ignored = [r["entry_rank"] for r in retrieval_rationale if not r["used"]]
    else:
        bracket_refs = set(map(int, re.findall(r'\[(\d+)\]', reasoning)))
        entries_used = [i for i in range(1, num_entries + 1) if i in bracket_refs]
        entries_ignored = [i for i in range(1, num_entries + 1) if i not in bracket_refs]
    
    if not final_answer:
        return ParseResult(
            success=False,
            entries_used=entries_used,
            entries_ignored=entries_ignored,
            reasoning=reasoning,
            final_answer="",
            retrieval_rationale=retrieval_rationale if retrieval_rationale else None,
            error_message="Could not extract final_answer",
            raw_output=output[:500],
        )
    
    return ParseResult(
        success=True,
        entries_used=entries_used,
        entries_ignored=entries_ignored,
        reasoning=reasoning,
        final_answer=final_answer,
        retrieval_rationale=retrieval_rationale if retrieval_rationale else None,
    )


# ============================================================
# Data Generation
# ============================================================


def call_teacher_model(
    system_prompt: str,
    user_prompt: str,
    model_name: str = "kimi-k2",
    temperature: float = 0.0,
) -> str:
    """
    Call the teacher model to generate a response.
    """
    try:
        from dynamic_cheatsheet.language_model import LanguageModel
        
        lm = LanguageModel(model_name=model_name)
        response = lm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=1024,
        )
        return response
    except ImportError:
        print("Warning: LanguageModel not available. Using mock response.")
        return _mock_teacher_response()


def _mock_teacher_response() -> str:
    """Generate a mock teacher response for testing."""
    return """{
  "entry_assessments": [
    {"rank": 1, "relevant": true, "reason": "Contains the experimental protocol directly relevant to the question."},
    {"rank": 2, "relevant": false, "reason": "Describes a different organism and is not applicable here."},
    {"rank": 3, "relevant": true, "reason": "Provides the buffer concentration referenced in answer choice B."}
  ],
  "entries_used": [1, 3],
  "entries_ignored": [2],
  "reasoning": "Based on the experimental protocol in entry [1], the cloning step requires a specific buffer concentration. Entry [3] confirms that the buffer concentration is 50mM Tris-HCl, which matches answer choice B.",
  "final_answer": "B"
}"""


def parse_labbench_input(input_text: str) -> Tuple[str, Dict[str, str]]:
    """Parse LAB-Bench input text into question and choices."""
    parts = input_text.strip().split("\n\n")
    
    if len(parts) >= 2:
        question = parts[0].strip()
        choices_text = "\n\n".join(parts[1:])
    else:
        question = input_text.strip()
        choices_text = ""
    
    choices: Dict[str, str] = {}
    
    paren_pattern = re.compile(r'\(([A-H])\)\s*(.+?)(?=\([A-H]\)|$)', re.DOTALL)
    matches = paren_pattern.findall(choices_text)
    if matches:
        for letter, text in matches:
            choices[letter.upper()] = text.strip()
    else:
        colon_pattern = re.compile(r'([A-H])[:\.]\s*(.+?)(?=[A-H][:\.]\s|$)', re.DOTALL)
        matches = colon_pattern.findall(choices_text)
        for letter, text in matches:
            choices[letter.upper()] = text.strip()
    
    if not choices:
        for letter in "ABCD":
            choices[letter] = f"Option {letter}"
    
    return question, choices


def generate_sft_dataset(config: TeacherConfig) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate the complete SFT dataset from LAB-Bench using the teacher model.
    
    Returns:
        (records, stats) where stats contains parse success rates and errors.
    """
    print(f"Loading dataset from {config.dataset_path}...")
    dataset = load_from_disk(config.dataset_path)
    
    print(f"Loading embeddings from {config.embeddings_csv}...")
    memory_bank = LitQA2EmbeddingMemory.from_csv(config.embeddings_csv)
    
    inputs = dataset["input"]
    targets = dataset["target"]
    
    n_examples = len(inputs)
    if config.dry_run:
        n_examples = min(config.dry_run_count, n_examples)
        print(f"\n*** DRY RUN MODE: Processing only {n_examples} examples ***\n")
    elif config.max_examples:
        n_examples = min(config.max_examples, n_examples)
    
    inputs = inputs[:n_examples]
    targets = targets[:n_examples]
    
    print(f"Generating teacher outputs for {len(inputs)} examples...")
    
    all_records: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "parse_success": 0,
        "parse_failures": [],
        "correct": 0,
    }
    
    for idx, (input_text, target) in enumerate(tqdm(zip(inputs, targets), total=len(inputs))):
        stats["total"] += 1
        example_id = f"litqa2_{idx:04d}"
        
        question_text, answer_choices = parse_labbench_input(input_text)
        
        gold_answer = target.strip().upper()
        if gold_answer.startswith("(") and gold_answer.endswith(")"):
            gold_answer = gold_answer[1:-1]
        gold_answer = gold_answer[0] if gold_answer else "A"
        
        top_k_texts = memory_bank.retrieve_top_k(input_text, config.top_k)
        
        retrieved_entries = []
        query_emb = memory_bank.get_embedding(input_text)
        
        for rank, entry_text in enumerate(top_k_texts, start=1):
            entry_idx = memory_bank.text_to_idx.get(entry_text)
            if entry_idx is not None:
                entry_emb = memory_bank.embeddings[entry_idx]
                cos_sim = float(np.dot(query_emb, entry_emb) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(entry_emb) + 1e-8
                ))
            else:
                cos_sim = 0.0
            
            retrieved_entries.append({
                "rank": rank,
                "text": entry_text,
                "cosine_similarity": round(cos_sim, 4),
                "entry_id": f"litqa2_mem_{entry_idx:04d}" if entry_idx is not None else f"litqa2_mem_unk_{rank}",
            })
        
        system_prompt = build_teacher_system_prompt()
        user_prompt = build_teacher_user_prompt_structured(
            question_text, answer_choices, retrieved_entries, config.include_rationale
        )
        
        if config.verbose or config.dry_run:
            print(f"\n{'='*60}")
            print(f"EXAMPLE {idx}: {example_id}")
            print(f"{'='*60}")
            print(f"Question: {question_text[:200]}...")
            print(f"Gold answer: {gold_answer}")
            print(f"\nUser prompt (truncated):\n{user_prompt[:500]}...")
        
        teacher_response = call_teacher_model(
            system_prompt, user_prompt, config.teacher_model, config.temperature
        )
        
        if config.verbose or config.dry_run:
            print(f"\nTeacher response:\n{teacher_response[:800]}...")
        
        parsed = parse_teacher_output_structured(
            teacher_response, len(retrieved_entries), config.include_rationale
        )
        
        if parsed.success:
            stats["parse_success"] += 1
        else:
            stats["parse_failures"].append({
                "example_id": example_id,
                "error": parsed.error_message,
                "raw_output": parsed.raw_output,
            })
            if config.verbose or config.dry_run:
                print(f"\n*** PARSE FAILURE: {parsed.error_message} ***")
        
        is_correct = parsed.final_answer == gold_answer
        if is_correct:
            stats["correct"] += 1
        
        if config.verbose or config.dry_run:
            print(f"\nParsed result:")
            print(f"  success: {parsed.success}")
            print(f"  entries_used: {parsed.entries_used}")
            print(f"  entries_ignored: {parsed.entries_ignored}")
            print(f"  final_answer: {parsed.final_answer} (gold: {gold_answer}, correct: {is_correct})")
            if parsed.retrieval_rationale:
                print(f"  rationale entries: {len(parsed.retrieval_rationale)}")
        
        teacher_output = {
            "entries_used": parsed.entries_used,
            "entries_ignored": parsed.entries_ignored,
            "reasoning": parsed.reasoning,
            "final_answer": parsed.final_answer,
            "is_correct": is_correct,
        }
        
        if parsed.retrieval_rationale:
            teacher_output["retrieval_rationale"] = parsed.retrieval_rationale
        
        record = {
            "example_id": example_id,
            "domain": "LitQA2",
            "question_text": question_text,
            "answer_choices": answer_choices,
            "gold_answer": gold_answer,
            "retrieved_entries": retrieved_entries,
            "teacher_output": teacher_output,
            "split": "train",
        }
        
        all_records.append(record)
    
    parse_rate = stats["parse_success"] / stats["total"] * 100 if stats["total"] > 0 else 0
    correct_rate = stats["correct"] / stats["total"] * 100 if stats["total"] > 0 else 0
    
    print(f"\n{'='*60}")
    print("GENERATION STATISTICS")
    print(f"{'='*60}")
    print(f"Total examples: {stats['total']}")
    print(f"Parse success rate: {stats['parse_success']}/{stats['total']} ({parse_rate:.1f}%)")
    print(f"Teacher accuracy: {stats['correct']}/{stats['total']} ({correct_rate:.1f}%)")
    
    if stats["parse_failures"]:
        print(f"\nParse failures ({len(stats['parse_failures'])}):")
        for failure in stats["parse_failures"][:5]:
            print(f"  - {failure['example_id']}: {failure['error']}")
        if len(stats["parse_failures"]) > 5:
            print(f"  ... and {len(stats['parse_failures']) - 5} more")
    
    if parse_rate < 90:
        print(f"\n*** WARNING: Parse success rate ({parse_rate:.1f}%) is below 90% threshold ***")
        print("Consider reviewing teacher prompts or adding more structured output requirements.")
    
    return all_records, stats


def split_and_save(
    records: List[Dict[str, Any]],
    config: TeacherConfig,
) -> Tuple[int, int]:
    """Split records into train/eval and save to JSON files."""
    if config.dry_run:
        print("\n*** DRY RUN: Skipping file save ***")
        return 0, 0
    
    n_total = len(records)
    n_train = int(n_total * config.train_split_ratio)
    
    indices = list(range(n_total))
    np.random.seed(42)
    np.random.shuffle(indices)
    
    train_indices = set(indices[:n_train])
    
    train_records = []
    eval_records = []
    
    for i, record in enumerate(records):
        if i in train_indices:
            record["split"] = "train"
            train_records.append(record)
        else:
            record["split"] = "eval"
            eval_records.append(record)
    
    os.makedirs(os.path.dirname(config.output_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(config.eval_output_path) or ".", exist_ok=True)
    
    with open(config.output_path, "w") as f:
        json.dump(train_records, f, indent=2)
    print(f"Saved {len(train_records)} training examples to {config.output_path}")
    
    with open(config.eval_output_path, "w") as f:
        json.dump(eval_records, f, indent=2)
    print(f"Saved {len(eval_records)} eval examples to {config.eval_output_path}")
    
    correct_train = sum(1 for r in train_records if r["teacher_output"]["is_correct"])
    correct_eval = sum(1 for r in eval_records if r["teacher_output"]["is_correct"])
    
    print(f"\nDataset statistics:")
    print(f"  Train: {len(train_records)} total, {correct_train} correct ({100*correct_train/max(1,len(train_records)):.1f}%)")
    print(f"  Eval:  {len(eval_records)} total, {correct_eval} correct ({100*correct_eval/max(1,len(eval_records)):.1f}%)")
    
    return len(train_records), len(eval_records)


# ============================================================
# Dry Run Verification
# ============================================================


def verify_training_format(records: List[Dict[str, Any]], config: TeacherConfig) -> None:
    """
    Verify training format by showing formatted training strings.
    
    This helps manually verify loss masking is applied correctly.
    """
    if not config.dry_run:
        return
    
    print(f"\n{'='*60}")
    print("TRAINING FORMAT VERIFICATION")
    print(f"{'='*60}")
    
    from labbench_sft import SFTExample, SFTVariant, format_student_input, format_as_chat
    
    for i, record in enumerate(records[:3]):
        example = SFTExample.from_dict(record)
        
        for variant in [SFTVariant.BASE, SFTVariant.RATIONALE]:
            system, user, assistant = format_student_input(example, variant)
            full_text = format_as_chat(system, user, assistant)
            
            print(f"\n--- Example {i}, {variant.value} ---")
            print(f"Full training string (showing <|assistant|> marker for loss mask):")
            
            marker_pos = full_text.find("<|assistant|>")
            if marker_pos != -1:
                print(f"\n[MASKED - no loss] {full_text[:marker_pos+13]}")
                print(f"\n[IN LOSS] {full_text[marker_pos+13:marker_pos+500]}...")
            else:
                print(f"WARNING: Could not find <|assistant|> marker!")
                print(full_text[:500])


# ============================================================
# CLI
# ============================================================


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate SFT training data using teacher model"
    )
    parser.add_argument(
        "--dataset_path", type=str, default="data/LABBench/LitQA2",
        help="Path to LAB-Bench dataset"
    )
    parser.add_argument(
        "--embeddings_csv", type=str, default="embeddings/LABBench_LitQA2.csv",
        help="Path to embeddings CSV"
    )
    parser.add_argument(
        "--output", type=str, default="data/sft_train.json",
        help="Output path for training data"
    )
    parser.add_argument(
        "--eval_output", type=str, default="data/sft_eval.json",
        help="Output path for eval data"
    )
    parser.add_argument(
        "--teacher_model", type=str, default="kimi-k2",
        help="Teacher model to use"
    )
    parser.add_argument(
        "--top_k", type=int, default=3,
        help="Number of memory entries to retrieve"
    )
    parser.add_argument(
        "--train_split", type=float, default=0.85,
        help="Fraction of data for training"
    )
    parser.add_argument(
        "--include_rationale", action="store_true", default=True,
        help="Include per-entry rationale in teacher prompts"
    )
    parser.add_argument(
        "--max_examples", type=int, default=None,
        help="Maximum number of examples to process"
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Run on 10 examples with verbose logging for verification"
    )
    parser.add_argument(
        "--dry_run_count", type=int, default=10,
        help="Number of examples for dry run"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging for all examples"
    )
    
    args = parser.parse_args()
    
    config = TeacherConfig(
        dataset_path=args.dataset_path,
        embeddings_csv=args.embeddings_csv,
        output_path=args.output,
        eval_output_path=args.eval_output,
        teacher_model=args.teacher_model,
        top_k=args.top_k,
        train_split_ratio=args.train_split,
        include_rationale=args.include_rationale,
        max_examples=args.max_examples,
        dry_run=args.dry_run,
        dry_run_count=args.dry_run_count,
        verbose=args.verbose,
    )
    
    print("=" * 60)
    print("SFT Data Generation")
    print("=" * 60)
    print(f"Teacher model: {config.teacher_model}")
    print(f"Include rationale: {config.include_rationale}")
    print(f"Top-k entries: {config.top_k}")
    if config.dry_run:
        print(f"MODE: DRY RUN ({config.dry_run_count} examples)")
    print()
    
    records, stats = generate_sft_dataset(config)
    
    if config.dry_run:
        verify_training_format(records, config)
    
    split_and_save(records, config)
    
    print("\nDone!")
