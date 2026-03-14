#!/usr/bin/env python
"""
Evaluate a checkpointed SFT model using MCQ format and exact-match scoring.

- Prompt: letter-only (matches non-instruct MCQ baseline) unless --no-letter-only
- Sampling: full set if <100, else 100 with seed 42
- Evaluation: direct/exact match

Usage:
  python eval_checkpoint_mcq.py --checkpoint checkpoints/sft_dc_rs_DbQA_qwen2.5-7b \\
    --eval-data data/sft_eval_DbQA_dc_rs.json --output results/sft_dc_rs_DbQA_mcq.json

  # Multiple eval files (one per subtask)
  python eval_checkpoint_mcq.py --checkpoint checkpoints/sft_default_LitQA2_qwen2.5-7b \\
    --eval-data data/sft_eval_LitQA2.json data/sft_eval_DbQA.json \\
    --output-dir results/checkpoint_mcq
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Add lab_models for imports
_lab = Path(__file__).resolve().parent.parent
if str(_lab) not in sys.path:
    sys.path.insert(0, str(_lab))
_mcq = Path(__file__).resolve().parent
if str(_mcq) not in sys.path:
    sys.path.insert(0, str(_mcq))

from labbench_sft import SFTConfig, SFTExample, SFTVariant
from labbench_sft_mcq import evaluate_model_mcq

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sample_eval(examples: list, max_n: int = 100, seed: int = 42) -> list:
    """If len > max_n, subsample max_n with seed. Else return all."""
    if len(examples) <= max_n:
        return examples
    rng = random.Random(seed)
    return rng.sample(examples, max_n)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SFT checkpoint with MCQ format and exact-match scoring"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to SFT checkpoint (directory with model + tokenizer)",
    )
    parser.add_argument(
        "--eval-data",
        nargs="+",
        required=True,
        help="Eval JSON file(s); if >1, evaluated separately and results merged",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: results/checkpoint_mcq_<checkpoint_name>.json)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory when evaluating multiple files",
    )
    parser.add_argument(
        "--max-eval",
        type=int,
        default=100,
        help="Max examples per eval file; if file has more, subsample (default: 100)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subsampling (default: 42)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Max tokens (used only with --no-letter-only; letter-only uses 8)",
    )
    parser.add_argument(
        "--no-letter-only",
        action="store_true",
        help="Use original MCQ prompt with <ANSWER> tag (default: letter-only prompt)",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    print(f"Loading model from {checkpoint}...")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint),
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    config = SFTConfig(
        inference_backend="local",
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
        max_eval_per_subtask=args.max_eval,
        eval_seed=args.seed,
    )

    all_metrics = {}
    all_results = []

    for eval_path in args.eval_data:
        eval_path = Path(eval_path)
        if not eval_path.exists():
            print(f"  SKIP (not found): {eval_path}")
            continue
        with open(eval_path, "r") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            print(f"  SKIP (not a list): {eval_path}")
            continue
        eval_examples = [SFTExample.from_dict(r) for r in raw]
        eval_examples = sample_eval(eval_examples, max_n=args.max_eval, seed=args.seed)
        print(f"  Evaluating {eval_path.name}: {len(eval_examples)} examples")

        metrics = evaluate_model_mcq(
            model, tokenizer, eval_examples, config, SFTVariant.BASE,
            use_letter_only_prompt=not args.no_letter_only,
        )
        for domain, m in metrics.items():
            all_metrics[f"{eval_path.stem}/{domain}"] = m
        all_results.append({
            "file": str(eval_path),
            "n_eval": len(eval_examples),
            "metrics": metrics,
        })

    # Print summary
    print("\n" + "=" * 60)
    print("MCQ Evaluation (exact match)")
    print("=" * 60)
    total_correct, total_n = 0, 0
    for k, m in all_metrics.items():
        n = m["n_examples"]
        acc = m["accuracy"]
        correct = int(n * acc / 100)
        total_correct += correct
        total_n += n
        print(f"  {k}: {acc:.1f}% ({correct}/{n})")
    if total_n:
        print(f"  Overall: {100 * total_correct / total_n:.1f}% ({total_correct}/{total_n})")

    # Save
    report = {
        "checkpoint": str(checkpoint),
        "max_eval_per_subtask": args.max_eval,
        "eval_seed": args.seed,
        "metrics": {k: {"accuracy": v["accuracy"], "n_examples": v["n_examples"]} for k, v in all_metrics.items()},
        "overall": {"correct": total_correct, "total": total_n, "accuracy": round(100 * total_correct / total_n, 2) if total_n else 0},
    }
    out_path = args.output
    if not out_path:
        ckpt_name = checkpoint.name
        out_path = f"{args.output_dir}/checkpoint_mcq_{ckpt_name}.json"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
