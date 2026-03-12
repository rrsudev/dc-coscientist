"""
Teacher data generation with Verification-Gated Memory (VMG).

This script extends the baseline SFT data generator by adding a verifier gate:

Three-step loop per example:
  1) Generate: teacher sees question + top-k retrieved passages and produces
     structured reasoning + answer (same format as generate_sft_data.py).
  2) Verify: verifier gets reasoning + retrieved passages and returns a
     verification_report over individual claims.
  3) Gate: if the report passes a grounding threshold, the record is kept;
     otherwise the model may revise once and be re-verified. On failure,
     records can be dropped or kept with a failure flag (configurable).

The core record schema (question_text, retrieved_entries, teacher_output, ...)
remains compatible with labbench_sft. VMG adds a verification_report field:

  verification_report:
    passes_gate: bool
    revision_attempted: bool
    claims:
      - claim: str
        supporting_span: str | null
        source_entry_rank: int | null
        grounded: bool
    verifier_notes: str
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

# Reuse helpers from the baseline generator
from generate_sft_data import (
    TeacherConfig as _BaseTeacherConfig,
    load_cache,
    save_cache,
    get_cache_key as _base_get_cache_key,
    build_teacher_system_prompt,
    build_teacher_user_prompt_structured,
    parse_labbench_input,
    parse_teacher_output_structured,
    validate_task_is_text_only,
    call_teacher_model,
)


# ============================================================
# Configuration
# ============================================================


@dataclass
class TeacherConfigVMG:
    """Configuration for VMG teacher data generation."""

    dataset_path: str = "data/LABBench/LitQA2"
    embeddings_csv: str = "embeddings/LABBench_LitQA2.csv"
    output_path: str = "data/sft_train_vmg.json"
    eval_output_path: str = "data/sft_eval_vmg.json"
    domain: str = "LitQA2"

    teacher_model: str = "Qwen/Qwen2.5-32B-Instruct"
    backend: str = "api"  # "api", "claude", "local", "mock", "modal"
    temperature: float = 0.0
    top_k: int = 3

    train_split_ratio: float = 0.85
    include_rationale: bool = True

    max_examples: Optional[int] = None

    dry_run: bool = False
    dry_run_count: int = 10
    verbose: bool = False

    # Caching (separate from baseline cache)
    cache_path: str = "data/teacher_cache_vmg.json"
    use_cache: bool = True
    save_cache: bool = True

    # VMG-specific
    verification_threshold: float = 1.0  # fraction of claims that must be grounded
    allow_revision: bool = True         # whether to allow a second generate+verify
    drop_on_fail: bool = True           # if True, examples failing gate are dropped
    # Verifier scope: \"retrieval\" = check grounding in retrieved passages only;
    # \"global\" = check broader factual correctness (optionally using passages).
    verifier_scope: str = "retrieval"


def get_cache_key(example_id: str, config: TeacherConfigVMG) -> str:
    """Derive a cache key distinct from the baseline generator."""
    dummy = _BaseTeacherConfig(backend=config.backend)
    base_key = _base_get_cache_key(example_id, dummy)
    return f"{base_key}|vmg"


# ============================================================
# Verifier prompts and parsing
# ============================================================


def build_verifier_user_prompt(
    question_text: str,
    answer_choices: Dict[str, str],
    retrieved_entries: List[Dict[str, Any]],
    reasoning: str,
    final_answer: str,
) -> str:
    """
    Build a structured verifier prompt that checks grounding in the retrieved passages.

    The verifier should:
      - Extract atomic factual claims from the reasoning.
      - For each, either quote a supporting span from one of the passages
        or mark it unsupported.
      - Emit JSON with fields: passes_gate, claims, verifier_notes.
    """
    choices_str = "\n".join(f"{k}: {v}" for k, v in sorted(answer_choices.items()))
    passages_str = "\n\n".join(
        f"[{e['rank']}] {e['text']}" for e in retrieved_entries
    )

    json_format = """{
  "passes_gate": true,
  "claims": [
    {
      "claim": "<short atomic factual claim>",
      "supporting_span": "<verbatim quote from one retrieved passage or null>",
      "source_entry_rank": 1,
      "grounded": true
    }
  ],
  "verifier_notes": "<free-form comments about any limitations or uncertainties>"
}"""

    return f"""You are a verification assistant.
Your job is to check whether the model's reasoning is grounded in the retrieved passages.

Question:
{question_text}

Answer choices:
{choices_str}

Retrieved passages (memory entries):
{passages_str}

Candidate reasoning and answer from the model:
Reasoning:
{reasoning}

Final answer: {final_answer}

Instructions:
1. Break the reasoning into a list of short, atomic factual claims.
2. For each claim, determine whether it is directly supported by at least one retrieved passage.
3. If supported, copy the minimal supporting span verbatim and record the passage rank.
4. If not supported, set supporting_span = null and source_entry_rank = null, and grounded = false.
5. Decide passes_gate based on whether the reasoning is sufficiently grounded in the passages.

Output your analysis as a single JSON object in EXACTLY this format (no markdown fences, no extra text):
{json_format}
"""


def build_verifier_user_prompt_global(
    question_text: str,
    answer_choices: Dict[str, str],
    retrieved_entries: List[Dict[str, Any]],
    reasoning: str,
    final_answer: str,
) -> str:
    """
    Build a verifier prompt that checks broader factual correctness, not just curriculum grounding.

    The verifier should:
      - Extract atomic factual claims from the reasoning.
      - Judge whether each claim is scientifically correct based on general biology knowledge
        (you may optionally use the retrieved passages as additional context).
      - Emit JSON with fields: passes_gate, claims, verifier_notes.
    """
    choices_str = "\n".join(f"{k}: {v}" for k, v in sorted(answer_choices.items()))
    passages_str = "\n\n".join(
        f"[{e['rank']}] {e['text']}" for e in retrieved_entries
    )

    json_format = """{
  "passes_gate": true,
  "claims": [
    {
      "claim": "<short atomic factual claim>",
      "supporting_span": "<short justification or null>",
      "source_entry_rank": null,
      "grounded": true
    }
  ],
  "verifier_notes": "<free-form comments about any limitations or uncertainties>"
}"""

    return f"""You are a verification assistant.
Your job is to check whether the model's reasoning is scientifically correct using your broader biology knowledge.

Question:
{question_text}

Answer choices:
{choices_str}

Optional retrieved passages (you may use these as supporting evidence, but you are not limited to them):
{passages_str}

Candidate reasoning and answer from the model:
Reasoning:
{reasoning}

Final answer: {final_answer}

Instructions:
1. Break the reasoning into a list of short, atomic factual claims.
2. For each claim, decide whether it is scientifically correct based on your general knowledge (and the passages if helpful).
3. If correct, provide a brief supporting_span (your justification) and set grounded = true.
4. If incorrect or highly speculative, set supporting_span = null and grounded = false.
5. Decide passes_gate based on whether the overall reasoning is sufficiently correct and reliable.

Output your analysis as a single JSON object in EXACTLY this format (no markdown fences, no extra text):
{json_format}
"""


def parse_verifier_output(raw: str) -> Dict[str, Any]:
    """Parse verifier JSON. On failure, return a conservative failure report."""
    raw = raw.strip()
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return {
            "passes_gate": False,
            "claims": [],
            "verifier_notes": "Failed to parse verifier JSON.",
        }
    try:
        data = json.loads(m.group(0))
        if "claims" not in data or not isinstance(data["claims"], list):
            data["claims"] = []
        if "verifier_notes" not in data:
            data["verifier_notes"] = ""
        if "passes_gate" not in data:
            data["passes_gate"] = False
        return data
    except json.JSONDecodeError:
        return {
            "passes_gate": False,
            "claims": [],
            "verifier_notes": "JSON decode error in verifier output.",
        }


def apply_verification_threshold(
    report: Dict[str, Any],
    threshold: float,
) -> bool:
    """Combine verifier's passes_gate with a grounded-claims fraction threshold."""
    claims = report.get("claims") or []
    if not claims:
        # If there are no explicit claims, fall back to verifier's own decision.
        return bool(report.get("passes_gate", False))

    grounded = sum(1 for c in claims if c.get("grounded"))
    frac = grounded / max(1, len(claims))
    return bool(report.get("passes_gate", False)) and frac >= threshold


# ============================================================
# Dataset generation with VMG
# ============================================================


def generate_sft_dataset_vmg(
    config: TeacherConfigVMG,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate SFT dataset with a verification-gated write step.

    The teacher call and parsing are shared with the baseline generator.
    VMG adds a verifier call and a gate-based decision to keep, revise,
    or drop each record.
    """
    validate_task_is_text_only(config.dataset_path)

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

    print(f"Generating teacher outputs with VMG for {len(inputs)} examples...")

    cache: Dict[str, Any] = {}
    if config.use_cache:
        cache = load_cache(config.cache_path)

    all_records: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "kept": 0,
        "dropped": 0,
        "verification_failed": 0,
        "parse_success": 0,
        "parse_failures": [],
        "correct": 0,
        "cache_hits": 0,
        "cache_misses": 0,
    }

    for idx, (input_text, target) in enumerate(tqdm(zip(inputs, targets), total=len(inputs))):
        stats["total"] += 1
        example_id = f"{config.domain.lower()}_{idx:04d}"
        cache_key = get_cache_key(example_id, config)

        question_text, answer_choices = parse_labbench_input(input_text)

        gold_answer = target.strip().upper()
        if gold_answer.startswith("'") and gold_answer.endswith("'"):
            gold_answer = gold_answer[1:-1]
        if gold_answer.startswith("(") and gold_answer.endswith(")"):
            gold_answer = gold_answer[1:-1]
        gold_answer = gold_answer[0] if gold_answer else "A"

        top_k_texts = memory_bank.retrieve_top_k(input_text, config.top_k)

        retrieved_entries: List[Dict[str, Any]] = []
        try:
            query_emb = memory_bank.get_embedding(input_text)
        except KeyError:
            query_emb = memory_bank._embed_query(input_text)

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
            retrieved_entries.append(
                {
                    "rank": rank,
                    "text": entry_text,
                    "cosine_similarity": round(cos_sim, 4),
                    "entry_id": f"mem_{entry_idx:04d}" if entry_idx is not None else f"mem_unk_{rank}",
                }
            )

        # ---------- Step 1: Teacher generate (may come from cache) ----------
        if config.use_cache and cache_key in cache:
            stats["cache_hits"] += 1
            cached = cache[cache_key]
            teacher_raw = cached["teacher_raw"]
            parsed = parse_teacher_output_structured(
                teacher_raw, len(retrieved_entries), config.include_rationale
            )
            verification_report = cached.get("verification_report")
            if config.verbose:
                print(f"[CACHE HIT] {example_id}")
        else:
            stats["cache_misses"] += 1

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

            teacher_raw = call_teacher_model(
                system_prompt,
                user_prompt,
                model_name=config.teacher_model,
                temperature=config.temperature,
                backend=config.backend,
            )

            parsed = parse_teacher_output_structured(
                teacher_raw, len(retrieved_entries), config.include_rationale
            )
            verification_report = None

        if parsed.success:
            stats["parse_success"] += 1
        else:
            stats["parse_failures"].append(
                {
                    "example_id": example_id,
                    "error": parsed.error_message,
                    "raw_output": parsed.raw_output,
                }
            )
            # On parse failure, skip verification and optionally drop
            if config.drop_on_fail:
                stats["dropped"] += 1
                continue

        # ---------- Step 2: Verify (and optional revision) ----------
        revision_attempted = False

        def _run_verifier(reasoning: str, final_answer: str) -> Dict[str, Any]:
            if config.verifier_scope == "global":
                v_user = build_verifier_user_prompt_global(
                    question_text,
                    answer_choices,
                    retrieved_entries,
                    reasoning,
                    final_answer,
                )
            else:
                v_user = build_verifier_user_prompt(
                    question_text,
                    answer_choices,
                    retrieved_entries,
                    reasoning,
                    final_answer,
                )
            v_raw = call_teacher_model(
                "You are a strict verifier. Follow the instructions exactly and emit JSON only.",
                v_user,
                model_name=config.teacher_model,
                temperature=0.0,
                backend=config.backend,
            )
            return parse_verifier_output(v_raw)

        # First verification pass
        verification_report = verification_report or _run_verifier(
            parsed.reasoning, parsed.final_answer
        )
        passes_gate = apply_verification_threshold(
            verification_report, config.verification_threshold
        )

        # Optional revision if gate fails
        if not passes_gate and config.allow_revision:
            revision_attempted = True
            unsupported = [
                c
                for c in verification_report.get("claims", [])
                if not c.get("grounded")
            ]
            feedback_lines = [
                "The verifier found the following unsupported claims:"
            ]
            for c in unsupported:
                feedback_lines.append(f"- {c.get('claim', '')}")
            feedback_lines.append(
                "Revise your reasoning so that every factual claim is directly supported "
                "by the retrieved passages. Remove or rephrase unsupported claims."
            )
            feedback = "\n".join(feedback_lines)

            # Second teacher call with feedback appended to the original prompt
            system_prompt = build_teacher_system_prompt()
            user_prompt = build_teacher_user_prompt_structured(
                question_text, answer_choices, retrieved_entries, config.include_rationale
            )
            user_prompt = f"{user_prompt}\n\nVerifier feedback:\n{feedback}"

            revised_raw = call_teacher_model(
                system_prompt,
                user_prompt,
                model_name=config.teacher_model,
                temperature=config.temperature,
                backend=config.backend,
            )
            parsed_revised = parse_teacher_output_structured(
                revised_raw, len(retrieved_entries), config.include_rationale
            )
            if parsed_revised.success:
                parsed = parsed_revised
                teacher_raw = revised_raw
                verification_report = _run_verifier(
                    parsed.reasoning, parsed.final_answer
                )
                passes_gate = apply_verification_threshold(
                    verification_report, config.verification_threshold
                )

        verification_report = verification_report or {
            "passes_gate": False,
            "claims": [],
            "verifier_notes": "Verification not run.",
        }
        verification_report["passes_gate"] = bool(passes_gate)
        verification_report["revision_attempted"] = bool(revision_attempted)

        if not passes_gate:
            stats["verification_failed"] += 1
            if config.drop_on_fail:
                stats["dropped"] += 1
                # Still update cache so failures are reproducible
                if config.save_cache:
                    cache[cache_key] = {
                        "example_id": example_id,
                        "teacher_raw": teacher_raw,
                        "verification_report": verification_report,
                    }
                continue

        # ---------- Step 3: Build record and update cache ----------
        is_correct = parsed.final_answer == gold_answer
        if is_correct:
            stats["correct"] += 1

        teacher_output: Dict[str, Any] = {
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
            "domain": config.domain,
            "question_text": question_text,
            "answer_choices": answer_choices,
            "gold_answer": gold_answer,
            "retrieved_entries": retrieved_entries,
            "teacher_output": teacher_output,
            "verification_report": verification_report,
            "split": "train",
        }

        all_records.append(record)
        stats["kept"] += 1

        if config.save_cache:
            cache[cache_key] = {
                "example_id": example_id,
                "teacher_raw": teacher_raw,
                "verification_report": verification_report,
            }
            if stats["total"] % 10 == 0:
                save_cache(cache, config.cache_path)

    if config.save_cache and stats["cache_misses"] > 0:
        save_cache(cache, config.cache_path)

    parse_rate = stats["parse_success"] / stats["total"] * 100 if stats["total"] else 0.0
    correct_rate = stats["correct"] / stats["total"] * 100 if stats["total"] else 0.0

    print(f"\n{'='*60}")
    print("VMG GENERATION STATISTICS")
    print(f"{'='*60}")
    print(f"Total examples:      {stats['total']}")
    print(f"Kept after gating:   {stats['kept']}")
    print(f"Dropped:             {stats['dropped']}")
    print(f"Verification failed: {stats['verification_failed']}")
    print(f"Cache hits:          {stats['cache_hits']} | misses: {stats['cache_misses']}")
    print(f"Parse success rate:  {stats['parse_success']}/{stats['total']} ({parse_rate:.1f}%)")
    print(f"Teacher accuracy:    {stats['correct']}/{stats['total']} ({correct_rate:.1f}%)")

    return all_records, stats


def split_and_save(
    records: List[Dict[str, Any]],
    config: TeacherConfigVMG,
) -> Tuple[int, int]:
    """Split VMG records into train/eval and save JSON files."""
    if config.dry_run:
        print("\n*** DRY RUN: Skipping file save ***")
        return 0, 0

    n_total = len(records)
    n_train = int(n_total * config.train_split_ratio)

    idxs = list(range(n_total))
    np.random.seed(42)
    np.random.shuffle(idxs)
    train_idx = set(idxs[:n_train])

    train_records: List[Dict[str, Any]] = []
    eval_records: List[Dict[str, Any]] = []

    for i, r in enumerate(records):
        if i in train_idx:
            r["split"] = "train"
            train_records.append(r)
        else:
            r["split"] = "eval"
            eval_records.append(r)

    os.makedirs(os.path.dirname(config.output_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(config.eval_output_path) or ".", exist_ok=True)

    with open(config.output_path, "w") as f:
        json.dump(train_records, f, indent=2)
    with open(config.eval_output_path, "w") as f:
        json.dump(eval_records, f, indent=2)

    print(f"Saved {len(train_records)} training examples to {config.output_path}")
    print(f"Saved {len(eval_records)} eval examples to {config.eval_output_path}")

    return len(train_records), len(eval_records)


# ============================================================
# CLI
# ============================================================


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate SFT training data with Verification-Gated Memory (VMG)",
    )
    parser.add_argument(
        "--dataset_path", type=str, default="data/LABBench/LitQA2",
        help="Path to LAB-Bench dataset",
    )
    parser.add_argument(
        "--embeddings_csv", type=str, default="embeddings/LABBench_LitQA2.csv",
        help="Path to embeddings CSV",
    )
    parser.add_argument(
        "--output", type=str, default="data/sft_train_vmg.json",
        help="Output path for training data",
    )
    parser.add_argument(
        "--eval_output", type=str, default="data/sft_eval_vmg.json",
        help="Output path for eval data",
    )
    parser.add_argument(
        "--teacher_model", type=str, default="Qwen/Qwen2.5-32B-Instruct",
        help="Teacher model identifier",
    )
    parser.add_argument(
        "--backend", type=str, default="api",
        choices=["api", "claude", "local", "mock", "modal"],
        help="Model backend",
    )
    parser.add_argument(
        "--top_k", type=int, default=3,
        help="Number of memory entries to retrieve",
    )
    parser.add_argument(
        "--train_split", type=float, default=0.85,
        help="Fraction of data for training",
    )
    parser.add_argument(
        "--max_examples", type=int, default=None,
        help="Max examples to process",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Process only a few examples with verbose logging",
    )
    parser.add_argument(
        "--dry_run_count", type=int, default=10,
        help="Number of examples for dry run",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--domain", type=str, default="LitQA2",
        help="Task domain / label prefix",
    )
    parser.add_argument(
        "--cache_path", type=str, default="data/teacher_cache_vmg.json",
        help="Path to VMG teacher cache",
    )
    parser.add_argument(
        "--verification_threshold", type=float, default=1.0,
        help="Fraction of claims that must be grounded for passes_gate=True",
    )
    parser.add_argument(
        "--allow_revision", action="store_true",
        help="Allow a single revision attempt when the gate fails",
    )
    parser.add_argument(
        "--no_drop_on_fail", action="store_true",
        help="If set, keep records even when verification fails (drop_on_fail=False)",
    )
    parser.add_argument(
        "--verifier_scope",
        type=str,
        default="retrieval",
        choices=["retrieval", "global"],
        help="Verification scope: 'retrieval' = check grounding in retrieved passages; 'global' = check broader factual correctness",
    )

    args = parser.parse_args()

    config = TeacherConfigVMG(
        dataset_path=args.dataset_path,
        embeddings_csv=args.embeddings_csv,
        output_path=args.output,
        eval_output_path=args.eval_output,
        teacher_model=args.teacher_model,
        backend=args.backend,
        top_k=args.top_k,
        train_split_ratio=args.train_split,
        max_examples=args.max_examples,
        dry_run=args.dry_run,
        dry_run_count=args.dry_run_count,
        verbose=args.verbose,
        domain=args.domain,
        cache_path=args.cache_path,
        verification_threshold=args.verification_threshold,
        allow_revision=args.allow_revision,
        drop_on_fail=not args.no_drop_on_fail,
        verifier_scope=args.verifier_scope,
    )

    print("=" * 60)
    print("SFT Data Generation with Verification-Gated Memory (VMG)")
    print("=" * 60)
    print(f"Teacher model: {config.teacher_model}")
    print(f"Backend:       {config.backend}")
    print(f"Top-k entries: {config.top_k}")
    print(f"Verification threshold: {config.verification_threshold}")
    print(f"Allow revision: {config.allow_revision}")
    print(f"Drop on fail:   {config.drop_on_fail}")
    if config.dry_run:
        print(f"MODE: DRY RUN ({config.dry_run_count} examples)")
    print()

    records, stats = generate_sft_dataset_vmg(config)
    split_and_save(records, config)
    print("\nDone!")

