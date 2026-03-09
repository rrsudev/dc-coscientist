#!/usr/bin/env python3
"""
SFT training pipeline runner for memory-augmented LAB-Bench QA.

This script orchestrates the full training and inference workflow:
  1. (Optional) Generate teacher data using kimi-k2
  2. Run SFT training with one of four variants
  3. Run DC-Bank + SFT-Policy inference (the key experimental condition)

Usage:
    # Dry run to verify data generation and training format
    python run_pipeline.py --dry_run
    
    # Run full pipeline with default settings
    python run_pipeline.py --variant base

    # Run all ablations
    python run_pipeline.py --variant all

    # Skip data generation (use existing data)
    python run_pipeline.py --variant rationale --skip_data_gen

    # Run DC-Bank + SFT-Policy inference only
    python run_pipeline.py --inference_only --sft_checkpoint checkpoints/sft_base/
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def run_data_generation(args: argparse.Namespace) -> None:
    """Generate teacher training data."""
    from generate_sft_data import TeacherConfig, generate_sft_dataset, split_and_save, verify_training_format
    
    print("\n" + "=" * 70)
    print("STAGE 0: Generating Teacher Data")
    print("=" * 70 + "\n")
    
    config = TeacherConfig(
        dataset_path=args.dataset_path,
        embeddings_csv=args.embeddings_csv,
        output_path=args.train_data,
        eval_output_path=args.eval_data,
        teacher_model=args.teacher_model,
        top_k=3,
        train_split_ratio=0.85,
        include_rationale=True,
        max_examples=args.max_examples,
        dry_run=args.dry_run,
        dry_run_count=args.dry_run_count,
        verbose=args.verbose,
    )
    
    records, stats = generate_sft_dataset(config)
    
    if args.dry_run:
        verify_training_format(records, config)
        print("\n*** DRY RUN COMPLETE - Review output above before full generation ***")
        return
    
    split_and_save(records, config)


def run_sft_stage(args: argparse.Namespace) -> str:
    """Run SFT training and return checkpoint path."""
    from labbench_sft import (
        SFTConfig,
        SFTVariant,
        train_sft,
        run_all_ablations,
        validate_no_leakage,
    )
    
    print("\n" + "=" * 70)
    print("STAGE 1: Supervised Fine-Tuning (SFT)")
    print("=" * 70 + "\n")
    
    validate_no_leakage(args.train_data, args.eval_data)
    
    base_config = SFTConfig(
        train_data_path=args.train_data,
        eval_data_path=args.eval_data,
        model_name=args.model,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_epochs=args.sft_epochs,
        learning_rate=args.sft_lr,
        output_dir=args.output_dir,
    )
    
    if args.variant == "all":
        run_all_ablations(base_config)
        return os.path.join(args.output_dir + "_sft_base", "")
    else:
        variant_map = {
            "base": SFTVariant.BASE,
            "rationale": SFTVariant.RATIONALE,
            "oracle": SFTVariant.ORACLE,
            "shuffle": SFTVariant.SHUFFLE,
        }
        base_config.variant = variant_map[args.variant]
        base_config.output_dir = f"{args.output_dir}_{args.variant}"
        base_config.results_path = f"results/sft_{args.variant}.json"
        
        train_sft(base_config)
        return base_config.output_dir


def run_dc_bank_inference(args: argparse.Namespace) -> None:
    """Run DC-Bank + SFT-Policy inference."""
    from labbench_sft import SFTConfig, run_dc_bank_sft_policy_inference
    
    print("\n" + "=" * 70)
    print("STAGE 2: DC-Bank + SFT-Policy Inference")
    print("=" * 70 + "\n")
    
    print("This is the key experimental condition:")
    print("  - Memory bank: constructed by Dynamic Cheatsheet (DC)")
    print("  - Policy: SFT-trained model")
    print()
    
    inference_config = SFTConfig(
        eval_data_path=args.eval_data,
        temperature=0.0,
        max_new_tokens=512,
    )
    
    run_dc_bank_sft_policy_inference(
        sft_model_path=args.sft_checkpoint,
        dc_memory_bank_path=args.dc_memory_bank,
        eval_data_path=args.eval_data,
        config=inference_config,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run SFT training pipeline for LAB-Bench"
    )
    
    parser.add_argument(
        "--variant", type=str, default="base",
        choices=["base", "rationale", "oracle", "shuffle", "all"],
        help="SFT training variant"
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
        "--train_data", type=str, default="data/sft_train.json",
        help="Path to SFT training JSON"
    )
    parser.add_argument(
        "--eval_data", type=str, default="data/sft_eval.json",
        help="Path to SFT eval JSON"
    )
    
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
        help="Base model for SFT"
    )
    parser.add_argument(
        "--teacher_model", type=str, default="kimi-k2",
        help="Teacher model for data generation"
    )
    
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--sft_epochs", type=int, default=3)
    parser.add_argument("--sft_lr", type=float, default=2e-5)
    
    parser.add_argument("--output_dir", type=str, default="checkpoints/sft")
    parser.add_argument("--max_examples", type=int, default=None)
    
    parser.add_argument(
        "--skip_data_gen", action="store_true",
        help="Skip teacher data generation (use existing data)"
    )
    parser.add_argument(
        "--data_gen_only", action="store_true",
        help="Only run data generation, skip training"
    )
    parser.add_argument(
        "--inference_only", action="store_true",
        help="Only run DC-Bank + SFT-Policy inference (requires --sft_checkpoint)"
    )
    parser.add_argument(
        "--sft_checkpoint", type=str, default=None,
        help="Path to trained SFT checkpoint"
    )
    parser.add_argument(
        "--dc_memory_bank", type=str, default="embeddings/dc_memory_bank.csv",
        help="Path to DC-constructed memory bank"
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
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("LAB-Bench SFT Training Pipeline")
    print("=" * 70)
    print(f"Variant: {args.variant}")
    print(f"Model: {args.model}")
    print(f"SFT epochs: {args.sft_epochs}")
    if args.dry_run:
        print("MODE: DRY RUN")
    print()
    
    if args.inference_only:
        if not args.sft_checkpoint:
            parser.error("--inference_only requires --sft_checkpoint")
        run_dc_bank_inference(args)
        return
    
    if args.dry_run:
        run_data_generation(args)
        print("\n*** DRY RUN COMPLETE ***")
        print("Review the output above. If everything looks correct, run without --dry_run")
        return
    
    if not args.skip_data_gen:
        if not os.path.exists(args.train_data) or not os.path.exists(args.eval_data):
            run_data_generation(args)
        else:
            print(f"Using existing data: {args.train_data}, {args.eval_data}")
    
    if args.data_gen_only:
        print("Data generation complete. Exiting (--data_gen_only specified).")
        return
    
    sft_checkpoint = run_sft_stage(args)
    
    if os.path.exists(args.dc_memory_bank):
        print("\nDC memory bank found. Running DC-Bank + SFT-Policy inference...")
        args.sft_checkpoint = sft_checkpoint
        run_dc_bank_inference(args)
    else:
        print(f"\nNote: DC memory bank not found at {args.dc_memory_bank}")
        print("To run DC-Bank + SFT-Policy inference, create the DC memory bank and run:")
        print(f"  python run_pipeline.py --inference_only --sft_checkpoint {sft_checkpoint}")
    
    print("\n" + "=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
