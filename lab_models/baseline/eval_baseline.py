#!/usr/bin/env python
"""
Evaluate baseline outputs using the same semantic matching (0.7 threshold) as the SFT pipeline.

Reads baseline JSON files, extracts model answers, and compares to ideal references
using extract_answer_text_for_similarity + is_correct_semantic from semantic_answer_utils.
"""

import argparse
import json
import sys
from pathlib import Path

# Load .env (HF_TOKEN) before any HuggingFace/sentence-transformers calls
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

# Add lab_models to path for semantic_answer_utils
_LAB_MODELS = Path(__file__).resolve().parent.parent
if str(_LAB_MODELS) not in sys.path:
    sys.path.insert(0, str(_LAB_MODELS))

from semantic_answer_utils import (
    extract_answer_text_for_similarity,
    is_correct_semantic,
    load_ideal_by_question,
)


def infer_task_from_path(path: Path) -> str | None:
    """Infer LAB-Bench task name from baseline filename (e.g. sft_eval_DbQA -> DbQA)."""
    stem = path.stem
    # baseline_qwen2.5-7b_sft_eval_DbQA -> sft_eval_DbQA -> DbQA
    parts = stem.split("_")
    tasks = ["LitQA2", "DbQA", "ProtocolQA", "SeqQA", "SuppQA", "CloningScenarios"]
    for t in tasks:
        if t in stem:
            return t
    return None


def get_question_for_lookup(row: dict) -> str | None:
    """Get question text for ideal lookup (question_text or question)."""
    return row.get("question_text") or row.get("question")


def evaluate_file(
    baseline_path: Path,
    ideal_by_question: dict | None,
    threshold: float = 0.7,
) -> tuple[int, int, float]:
    """Evaluate one baseline JSON. Returns (correct, total, accuracy_pct)."""
    with baseline_path.open("r") as f:
        rows = json.load(f)

    if not isinstance(rows, list):
        raise ValueError(f"Expected list of examples in {baseline_path}")

    correct = 0
    for row in rows:
        model_answer = row.get("model_answer", "")
        gold_answer = row.get("gold_answer", "")
        question = get_question_for_lookup(row)
        ideal = row.get("ideal") or (ideal_by_question.get(question.strip()) if ideal_by_question and question else None)

        pred_text = extract_answer_text_for_similarity(model_answer)

        if ideal:
            is_correct = is_correct_semantic(pred_text, ideal, threshold=threshold)
        else:
            # Fallback: treat gold_answer as ideal for semantic match (e.g. when it's full text)
            if gold_answer and len(str(gold_answer).strip()) > 1:
                is_correct = is_correct_semantic(pred_text, str(gold_answer), threshold=threshold)
            else:
                # Letter-only gold (e.g. "A"): exact match after normalization
                pred_norm = pred_text.strip().upper()
                gold_norm = str(gold_answer).strip().upper()
                is_correct = gold_norm in pred_norm or pred_norm == gold_norm

        if is_correct:
            correct += 1

    total = len(rows)
    acc = (correct / total * 100.0) if total else 0.0
    return correct, total, acc


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate baseline outputs with 0.7 semantic matching (same as SFT pipeline)."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Baseline JSON files to evaluate (e.g. baseline_qwen2.5_7b/baseline_*.json).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Semantic similarity threshold (default: 0.7).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional JSON path to save report.",
    )
    args = parser.parse_args()

    all_results = []
    print("=" * 60)
    print("Baseline evaluation (semantic matching, threshold={})".format(args.threshold))
    print("=" * 60)

    for path_str in args.inputs:
        path = Path(path_str)
        if not path.exists():
            print(f"  SKIP (not found): {path}")
            continue

        task = infer_task_from_path(path)
        ideal_map = load_ideal_by_question(str(path)) if task else None
        if ideal_map:
            print(f"  Loaded {len(ideal_map)} ideal refs from LAB-Bench for {task}")
        else:
            print(f"  No ideal map for {path.name} (will use gold_answer fallback)")

        correct, total, acc = evaluate_file(path, ideal_map, threshold=args.threshold)
        subtask = path.stem
        all_results.append({
            "subtask": subtask,
            "correct": correct,
            "total": total,
            "accuracy": round(acc, 2),
        })
        print(f"  {subtask}: {correct}/{total} ({acc:.1f}%)")
        print()

    # Summary
    total_correct = sum(r["correct"] for r in all_results)
    total_examples = sum(r["total"] for r in all_results)
    overall_acc = (total_correct / total_examples * 100) if total_examples else 0
    print("-" * 60)
    print(f"Overall: {total_correct}/{total_examples} ({overall_acc:.1f}%)")
    print("=" * 60)

    if args.output:
        report = {
            "threshold": args.threshold,
            "per_subtask": all_results,
            "overall": {"correct": total_correct, "total": total_examples, "accuracy": round(overall_acc, 2)},
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
