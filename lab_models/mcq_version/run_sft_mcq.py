#!/usr/bin/env python
"""
Run MCQ SFT for default, DC_RS, or VMG data variants.

Uses evaluation harness with exact-match scoring (no semantic similarity).

Usage:
  python run_sft_mcq.py --mode default --task LitQA2
  python run_sft_mcq.py --mode dc_rs --task SeqQA
  python run_sft_mcq.py --mode vmg --task ProtocolQA --modal
"""

import argparse
import sys
from pathlib import Path

# Ensure mcq_version and lab_models are on path
_mcq = Path(__file__).resolve().parent
_lab = _mcq.parent
for p in [_mcq, _lab]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from labbench_sft import SFTConfig, SFTVariant
from labbench_sft_mcq import train_sft_mcq

# Data path conventions
TASKS = ["LitQA2", "DbQA", "ProtocolQA", "SeqQA", "CloningScenarios"]
DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data"


def _data_paths(mode: str, task: str) -> tuple[str, str]:
    """Return (train_path, eval_path) for given mode and task."""
    base = task
    if mode == "default":
        train = f"sft_train_{base}.json"
        eval_f = f"sft_eval_{base}.json"
    elif mode == "dc_rs":
        train = f"sft_train_{base}_dc_rs.json"
        eval_f = f"sft_eval_{base}_dc_rs.json"
    elif mode == "vmg":
        train = f"sft_train_{base}_vmg_global.json"
        eval_f = f"sft_eval_{base}_vmg_global.json"
    else:
        raise ValueError(f"Unknown mode: {mode}. Use default, dc_rs, or vmg.")

    train_path = DATA_ROOT / train
    eval_path = DATA_ROOT / eval_f
    if not train_path.exists():
        raise FileNotFoundError(f"Train data not found: {train_path}")
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval data not found: {eval_path}")
    return str(train_path), str(eval_path)


def main():
    parser = argparse.ArgumentParser(
        description="Run MCQ SFT (default / DC_RS / VMG) with exact-match evaluation"
    )
    parser.add_argument(
        "--mode",
        choices=["default", "dc_rs", "vmg"],
        required=True,
        help="Data variant: default, dc_rs, or vmg",
    )
    parser.add_argument(
        "--task",
        choices=TASKS,
        required=True,
        help="LAB-Bench task",
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Base model for SFT",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Checkpoint output dir (default: checkpoints_mcq_{mode}_{task})",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Results JSON output dir",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
    )
    parser.add_argument(
        "--filter-correct-only",
        action="store_true",
        help="Train only on teacher-correct examples",
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Run training on Modal (not implemented for MCQ; run locally)",
    )
    args = parser.parse_args()

    train_path, eval_path = _data_paths(args.mode, args.task)

    out_name = args.output_dir or f"checkpoints_mcq_{args.mode}_{args.task}"
    model_slug = args.model_name.split("/")[-1].lower().replace(" ", "-")
    output_dir = f"{out_name}_{model_slug}"
    results_path = f"{args.results_dir}/sft_mcq_{args.mode}_{args.task}_{model_slug}.json"

    config = SFTConfig(
        train_data_path=train_path,
        eval_data_path=eval_path,
        model_name=args.model_name,
        variant=SFTVariant.BASE,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        output_dir=output_dir,
        results_path=results_path,
        filter_correct_only=args.filter_correct_only,
    )

    if args.modal:
        print("Modal not yet wired for MCQ; running locally.")
        # Future: add train_sft_mcq_modal if needed

    print(f"MCQ SFT: mode={args.mode}, task={args.task}")
    print(f"  Train: {train_path}")
    print(f"  Eval:  {eval_path}")
    print(f"  Output: {output_dir}")
    train_sft_mcq(config)


if __name__ == "__main__":
    main()
