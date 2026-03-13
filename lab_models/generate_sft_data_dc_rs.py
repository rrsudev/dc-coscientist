"""
Teacher data generation using Dynamic Cheatsheet Retrieval-Synthesis (DC-RS).

This script generates SFT training data via the DC-RS approach from the
dynamic_cheatsheet folder: for each question, it retrieves similar previous
(question, solution) pairs, runs a curator to synthesize a cheatsheet, then
runs the generator to produce the answer. The first example uses retrieved
memory bank passages as the initial cheatsheet; subsequent examples benefit
from in-batch retrieval over previous solutions.

Output schema matches generate_sft_data.py for compatibility with labbench_sft.

Usage:
  python generate_sft_data_dc_rs.py --dataset_path ... --embeddings_csv ... [options]

Toggle between baseline and DC-RS:
  python run_generate_sft_data.py --mode baseline ...   # uses generate_sft_data.py
  python run_generate_sft_data.py --mode dc_rs ...      # uses this script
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
from sklearn.metrics.pairwise import cosine_similarity

try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(_env_path)
except ImportError:
    pass
from tqdm import tqdm

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "lab_models"))

from datasets import load_from_disk
from labbench_litqa2_components import LitQA2EmbeddingMemory

# Import DC utilities
from dynamic_cheatsheet.utils.extractor import extract_answer, extract_cheatsheet
from semantic_answer_utils import (
    load_ideal_by_question,
    extract_answer_text_for_similarity,
    is_correct_semantic,
)


# ============================================================
# LAB-Bench Task Filtering
# ============================================================

VISUAL_TASKS = {"FigQA", "TableQA"}
TEXT_TASKS = {"LitQA2", "DbQA", "ProtocolQA", "SeqQA", "SuppQA", "CloningScenarios"}


def validate_task_is_text_only(dataset_path: str) -> None:
    path_str = str(dataset_path)
    for visual_task in VISUAL_TASKS:
        if visual_task in path_str:
            raise ValueError(
                f"Visual task '{visual_task}' detected. "
                f"Use text-only tasks: {sorted(TEXT_TASKS)}"
            )


# ============================================================
# Configuration
# ============================================================


@dataclass
class TeacherConfigDC:
    """Configuration for DC-RS teacher data generation."""

    dataset_path: str = "data/LABBench/LitQA2"
    embeddings_csv: str = "embeddings/LABBench_LitQA2.csv"
    output_path: str = "data/sft_train.json"
    eval_output_path: str = "data/sft_eval.json"
    domain: str = "LitQA2"

    teacher_model: str = "Qwen/Qwen2.5-32B-Instruct"
    backend: str = "modal"  # api, claude, local, mock, modal
    temperature: float = 0.0
    top_k: int = 3
    dc_retrieve_top_k: int = 3  # top-k similar previous (input, output) pairs for DC-RS

    generator_prompt_path: str = "prompts/generator_prompt.txt"
    curator_prompt_path: str = "prompts/curator_prompt_for_dc_retrieval_synthesis.txt"

    train_split_ratio: float = 0.85
    include_rationale: bool = True  # kept for schema compatibility; DC-RS does not produce it
    max_examples: Optional[int] = None

    dry_run: bool = False
    dry_run_count: int = 10
    verbose: bool = False

    cache_path: str = "data/teacher_cache_dc_rs.json"
    use_cache: bool = True
    save_cache: bool = True


# ============================================================
# Caching (cache key includes dc_rs to avoid mixing with baseline)
# ============================================================


def load_cache(cache_path: str) -> Dict[str, Any]:
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                cache = json.load(f)
            print(f"Loaded cache with {len(cache)} entries from {cache_path}")
            return cache
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load cache: {e}")
            return {}
    return {}


def save_cache(cache: Dict[str, Any], cache_path: str) -> None:
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"Saved cache with {len(cache)} entries to {cache_path}")


def get_cache_key(example_id: str, config: TeacherConfigDC) -> str:
    return f"{example_id}|{config.backend}|dc_rs"


# ============================================================
# Input Parsing
# ============================================================


def parse_labbench_input(input_text: str) -> Tuple[str, Dict[str, str]]:
    """Parse LAB-Bench input into question and answer choices."""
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
        for letter, text in colon_pattern.findall(choices_text):
            choices[letter.upper()] = text.strip()

    if not choices:
        for letter in "ABCD":
            choices[letter] = f"Option {letter}"

    return question, choices


def build_input_txt(question_text: str) -> str:
    """Build input string for DC. No answer choices—we use ideal + semantic comparison."""
    return f"Question: {question_text}"


# ============================================================
# DC-RS Generation
# ============================================================


def _call_teacher(system_prompt: str, user_prompt: str, config: TeacherConfigDC) -> str:
    """Call teacher model (delegates to generate_sft_data)."""
    from generate_sft_data import call_teacher_model
    return call_teacher_model(
        system_prompt,
        user_prompt,
        model_name=config.teacher_model,
        temperature=config.temperature,
        backend=config.backend,
    )


def run_dc_rs_single(
    input_txt: str,
    retrieved_entries: List[Dict[str, Any]],
    original_input_corpus: List[str],
    original_input_embeddings: np.ndarray,
    generator_outputs_so_far: List[str],
    current_cheatsheet: str,
    generator_template: str,
    curator_template: str,
    config: TeacherConfigDC,
) -> Tuple[str, str, str]:
    """
    Run one DC-RS step: retrieve similar pairs, curator synthesizes, generator answers.

    Returns:
        (final_output, final_answer, new_cheatsheet)
    """
    # 1) Retrieve top-k similar previous (input, output) pairs
    # original_input_embeddings: last row = current query, first N rows = previous
    has_previous = original_input_embeddings.shape[0] > 1 and len(original_input_corpus) > 0
    if has_previous:
        current_emb = original_input_embeddings[-1:]
        prev_embs = original_input_embeddings[:-1]
        sims = cosine_similarity(current_emb, prev_embs)[0]
        top_k_idx = np.argsort(sims)[::-1][: config.dc_retrieve_top_k]
        top_k_inputs = [original_input_corpus[i] for i in top_k_idx]
        top_k_outputs = [generator_outputs_so_far[i] for i in top_k_idx]
        top_k_sims = sims[top_k_idx]

        curated_pairs = (
            "### PREVIOUS SOLUTIONS (START)\n\n"
            "Note: The input-output pairs below are from previous examples. "
            "Use them as reference but verify correctness for this question.\n\n"
        )
        for i, (inp, out, sim) in enumerate(
            zip(top_k_inputs[::-1], top_k_outputs[::-1], top_k_sims[::-1]), 1
        ):
            curated_pairs += f"#### Previous Input #{i} (Similarity: {sim:.2f}):\n\n{inp}\n\n"
            curated_pairs += f"#### Model Solution to Previous Input #{i}:\n\n{out}\n---\n---\n\n"
        curated_pairs += "#### PREVIOUS SOLUTIONS (END)"
    else:
        curated_pairs = "(empty)"

    # 2) Run curator to synthesize cheatsheet (DC-RS)
    previous_cheatsheet = current_cheatsheet
    curator_prompt = curator_template.replace("[[PREVIOUS_INPUT_OUTPUT_PAIRS]]", curated_pairs)
    curator_prompt = curator_prompt.replace("[[NEXT_INPUT]]", input_txt)
    curator_prompt = curator_prompt.replace("[[PREVIOUS_CHEATSHEET]]", previous_cheatsheet)

    curator_output = _call_teacher(
        "You are a cheatsheet curator. Synthesize a concise cheatsheet from the given materials.",
        curator_prompt,
        config,
    )
    curated_cheatsheet = extract_cheatsheet(curator_output, previous_cheatsheet)

    # 3) Run generator with synthesized cheatsheet
    generator_prompt = generator_template.replace("[[QUESTION]]", input_txt)
    generator_prompt = generator_prompt.replace("[[CHEATSHEET]]", curated_cheatsheet)

    generator_output = _call_teacher(
        "You are an expert problem-solving assistant. Use the cheatsheet and reason step by step.",
        generator_prompt,
        config,
    )

    final_answer = extract_answer(generator_output)
    return generator_output, final_answer, curated_cheatsheet


# ============================================================
# Output Parsing (DC generator outputs freeform; we extract what we can)
# ============================================================


def parse_dc_output(
    raw_output: str,
    num_entries: int,
) -> Tuple[List[int], List[int], str, str]:
    """
    Parse DC generator output into our schema.
    DC does not output structured JSON; we extract final_answer and use full output as reasoning.
    """
    final_answer = extract_answer(raw_output)
    reasoning = raw_output.strip()

    # Default: assume all entries contributed (DC doesn't tag which)
    entries_used = list(range(1, num_entries + 1))
    entries_ignored = []

    # Normalize final_answer to single letter
    if final_answer:
        ans = final_answer.strip().upper()
        for c in "ABCDEFGH":
            if c in ans or f"({c})" in ans:
                final_answer = c
                break
        else:
            m = re.search(r"\b([A-H])\b", ans)
            if m:
                final_answer = m.group(1)

    return entries_used, entries_ignored, reasoning, final_answer or "A"


# ============================================================
# Dataset Generation
# ============================================================


def generate_sft_dataset_dc_rs(config: TeacherConfigDC) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate SFT dataset using Dynamic Cheatsheet Retrieval-Synthesis."""

    validate_task_is_text_only(config.dataset_path)

    print("Loading prompts...")
    prompts_dir = Path(__file__).resolve().parent.parent
    gen_path = prompts_dir / config.generator_prompt_path
    cur_path = prompts_dir / config.curator_prompt_path
    if not gen_path.exists():
        raise FileNotFoundError(f"Generator prompt not found: {gen_path}")
    if not cur_path.exists():
        raise FileNotFoundError(f"Curator prompt not found: {cur_path}")

    generator_template = gen_path.read_text(encoding="utf-8")
    curator_template = cur_path.read_text(encoding="utf-8")

    print(f"Loading dataset from {config.dataset_path}...")
    dataset = load_from_disk(config.dataset_path)

    print(f"Loading embeddings from {config.embeddings_csv}...")
    memory_bank = LitQA2EmbeddingMemory.from_csv(config.embeddings_csv)

    inputs = dataset["input"]
    targets = dataset["target"]

    n_examples = len(inputs)
    if config.dry_run:
        n_examples = min(config.dry_run_count, n_examples)
        print(f"\n*** DRY RUN: Processing {n_examples} examples ***\n")
    elif config.max_examples:
        n_examples = min(config.max_examples, n_examples)

    inputs = inputs[:n_examples]
    targets = targets[:n_examples]

    cache: Dict[str, Any] = {}
    if config.use_cache:
        cache = load_cache(config.cache_path)

    all_records: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "parse_success": 0,
        "parse_failures": [],
        "correct": 0,
        "cache_hits": 0,
        "cache_misses": 0,
    }

    # DC-RS state (sequential processing)
    original_input_corpus: List[str] = []
    original_input_embeddings_list: List[np.ndarray] = []
    generator_outputs_so_far: List[str] = []
    current_cheatsheet: str = ""

    # Load ideal answers from HF for all tasks—we use ideal + semantic comparison, no answer choices
    ideal_by_question: Optional[Dict[str, str]] = load_ideal_by_question(config.dataset_path)
    if ideal_by_question:
        print(f"Loaded {len(ideal_by_question)} ideal answers for semantic matching")

    for idx, (input_text, target) in enumerate(tqdm(zip(inputs, targets), total=len(inputs))):
        stats["total"] += 1
        example_id = f"{config.domain.lower()}_{idx:04d}"
        cache_key = get_cache_key(example_id, config)

        question_text, _ = parse_labbench_input(input_text)
        input_txt = build_input_txt(question_text)

        # Retrieve from memory bank
        top_k_texts = memory_bank.retrieve_top_k(input_text, config.top_k)
        try:
            query_emb = memory_bank.get_embedding(input_text)
        except KeyError:
            query_emb = memory_bank._embed_query(input_text)

        retrieved_entries = []
        for rank, entry_text in enumerate(top_k_texts, start=1):
            entry_idx = memory_bank.text_to_idx.get(entry_text)
            if entry_idx is not None:
                entry_emb = memory_bank.embeddings[entry_idx]
                cos_sim = float(
                    np.dot(query_emb, entry_emb)
                    / (np.linalg.norm(query_emb) * np.linalg.norm(entry_emb) + 1e-8)
                )
            else:
                cos_sim = 0.0
            retrieved_entries.append({
                "rank": rank,
                "text": entry_text,
                "cosine_similarity": round(cos_sim, 4),
                "entry_id": f"mem_{entry_idx:04d}" if entry_idx is not None else f"mem_unk_{rank}",
            })

        if config.use_cache and cache_key in cache:
            stats["cache_hits"] += 1
            cached = cache[cache_key]
            final_output = cached.get("raw_output", "")
            final_cheatsheet = cached.get("final_cheatsheet", current_cheatsheet)
            if config.verbose:
                print(f"[CACHE HIT] {example_id}")
            # Update DC state for subsequent examples (even on cache hit)
            current_cheatsheet = final_cheatsheet
            original_input_corpus.append(input_txt)
            original_input_embeddings_list.append(np.array(query_emb, dtype=np.float32))
            generator_outputs_so_far.append(final_output)
        else:
            stats["cache_misses"] += 1

            # Initial cheatsheet for first example: use retrieved passages
            if len(original_input_corpus) == 0:
                current_cheatsheet = "\n\n".join(e["text"] for e in retrieved_entries)
                if not current_cheatsheet.strip():
                    current_cheatsheet = "(empty)"

            prev_embs = np.stack(original_input_embeddings_list, axis=0) if original_input_embeddings_list else np.zeros((0, query_emb.shape[0]))
            # Embs for DC-RS: previous + current (last row = current query)
            embs_with_current = np.vstack([prev_embs, query_emb.reshape(1, -1)])

            final_output, final_answer, final_cheatsheet = run_dc_rs_single(
                input_txt=input_txt,
                retrieved_entries=retrieved_entries,
                original_input_corpus=original_input_corpus,
                original_input_embeddings=embs_with_current,
                generator_outputs_so_far=generator_outputs_so_far,
                current_cheatsheet=current_cheatsheet,
                generator_template=generator_template,
                curator_template=curator_template,
                config=config,
            )

            current_cheatsheet = final_cheatsheet
            original_input_corpus.append(input_txt)
            original_input_embeddings_list.append(np.array(query_emb, dtype=np.float32))
            generator_outputs_so_far.append(final_output)

            if config.save_cache:
                cache[cache_key] = {
                    "example_id": example_id,
                    "teacher_output": {
                        "entries_used": list(range(1, len(retrieved_entries) + 1)),
                        "entries_ignored": [],
                        "reasoning": final_output,
                        "final_answer": final_answer,
                    },
                    "raw_output": final_output,
                    "final_cheatsheet": final_cheatsheet,
                }

        if config.save_cache and stats["total"] % 10 == 0:
            save_cache(cache, config.cache_path)

        entries_used, entries_ignored, reasoning, final_answer = parse_dc_output(
            final_output if not (config.use_cache and cache_key in cache) else cache[cache_key]["raw_output"],
            len(retrieved_entries),
        )

        if cache_key in cache and "teacher_output" in cache[cache_key]:
            to = cache[cache_key]["teacher_output"]
            entries_used = to.get("entries_used", entries_used)
            entries_ignored = to.get("entries_ignored", entries_ignored)
            reasoning = to.get("reasoning", reasoning)
            final_answer = to.get("final_answer", final_answer)

        parse_ok = bool(final_answer)
        if parse_ok:
            stats["parse_success"] += 1
        else:
            stats["parse_failures"].append({"example_id": example_id, "raw_output": reasoning[:500]})

        ideal = ideal_by_question.get(question_text.strip()) if ideal_by_question else None
        pred_text = extract_answer_text_for_similarity(reasoning)
        is_correct = is_correct_semantic(pred_text, ideal) if ideal else False

        if is_correct:
            stats["correct"] += 1

        teacher_output = {
            "entries_used": entries_used,
            "entries_ignored": entries_ignored,
            "reasoning": reasoning,
            "final_answer": final_answer,
            "is_correct": is_correct,
        }

        record = {
            "example_id": example_id,
            "domain": config.domain,
            "question_text": question_text,
            "answer_choices": {},
            "gold_answer": "",
            "ideal": ideal,
            "retrieved_entries": retrieved_entries,
            "teacher_output": teacher_output,
            "split": "train",
        }
        all_records.append(record)

    if config.save_cache and stats["cache_misses"] > 0:
        save_cache(cache, config.cache_path)

    parse_rate = 100 * stats["parse_success"] / max(1, stats["total"])
    correct_rate = 100 * stats["correct"] / max(1, stats["total"])

    print(f"\n{'='*60}")
    print("DC-RS GENERATION STATISTICS")
    print(f"{'='*60}")
    print(f"Total: {stats['total']} | Cache hits: {stats['cache_hits']} | Misses: {stats['cache_misses']}")
    print(f"Parse success: {stats['parse_success']}/{stats['total']} ({parse_rate:.1f}%)")
    print(f"Teacher accuracy: {stats['correct']}/{stats['total']} ({correct_rate:.1f}%)")

    return all_records, stats


def split_and_save(
    records: List[Dict[str, Any]],
    config: TeacherConfigDC,
) -> Tuple[int, int]:
    """Split records and save to train/eval JSON."""
    if config.dry_run:
        print("\n*** DRY RUN: Skipping file save ***")
        return 0, 0

    n_total = len(records)
    n_train = int(n_total * config.train_split_ratio)
    indices = list(range(n_total))
    np.random.seed(42)
    np.random.shuffle(indices)
    train_indices = set(indices[:n_train])

    train_records = [r for i, r in enumerate(records) if i in train_indices]
    eval_records = [r for i, r in enumerate(records) if i not in train_indices]

    for r in train_records:
        r["split"] = "train"
    for r in eval_records:
        r["split"] = "eval"

    os.makedirs(os.path.dirname(config.output_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(config.eval_output_path) or ".", exist_ok=True)

    with open(config.output_path, "w") as f:
        json.dump(train_records, f, indent=2)
    with open(config.eval_output_path, "w") as f:
        json.dump(eval_records, f, indent=2)

    print(f"Saved {len(train_records)} train -> {config.output_path}")
    print(f"Saved {len(eval_records)} eval -> {config.eval_output_path}")
    return len(train_records), len(eval_records)


# ============================================================
# CLI
# ============================================================


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate SFT data using Dynamic Cheatsheet Retrieval-Synthesis (DC-RS)"
    )
    parser.add_argument("--dataset_path", type=str, default="data/LABBench/LitQA2")
    parser.add_argument("--embeddings_csv", type=str, default="embeddings/LABBench_LitQA2.csv")
    parser.add_argument("--output", type=str, default="data/sft_train_dc_rs.json")
    parser.add_argument("--eval_output", type=str, default="data/sft_eval_dc_rs.json")
    parser.add_argument("--teacher_model", type=str, default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--backend", type=str, default="modal", choices=["api", "claude", "local", "mock", "modal"])
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--dc_retrieve_top_k", type=int, default=3,
        help="Top-k similar previous (input, output) pairs for DC-RS")
    parser.add_argument("--generator_prompt", type=str, default="prompts/generator_prompt.txt")
    parser.add_argument("--curator_prompt", type=str,
        default="prompts/curator_prompt_for_dc_retrieval_synthesis.txt")
    parser.add_argument("--train_split", type=float, default=0.85)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--dry_run_count", type=int, default=10)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--domain", type=str, default="LitQA2")
    parser.add_argument("--cache_path", type=str, default="data/teacher_cache_dc_rs.json")

    args = parser.parse_args()

    config = TeacherConfigDC(
        dataset_path=args.dataset_path,
        embeddings_csv=args.embeddings_csv,
        output_path=args.output,
        eval_output_path=args.eval_output,
        teacher_model=args.teacher_model,
        backend=args.backend,
        top_k=args.top_k,
        dc_retrieve_top_k=args.dc_retrieve_top_k,
        generator_prompt_path=args.generator_prompt,
        curator_prompt_path=args.curator_prompt,
        train_split_ratio=args.train_split,
        max_examples=args.max_examples,
        dry_run=args.dry_run,
        dry_run_count=args.dry_run_count,
        verbose=args.verbose,
        domain=args.domain,
        cache_path=args.cache_path,
    )

    print("=" * 60)
    print("SFT Data Generation (DC-RS)")
    print("=" * 60)
    print(f"Teacher: {config.teacher_model} | Backend: {config.backend}")
    print(f"DC retrieve top-k: {config.dc_retrieve_top_k}")
    if config.dry_run:
        print(f"MODE: DRY RUN ({config.dry_run_count} examples)")
    print()

    records, stats = generate_sft_dataset_dc_rs(config)
    split_and_save(records, config)
    print("\nDone!")
