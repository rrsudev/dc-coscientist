#!/usr/bin/env python3
"""
Generate embeddings for LAB-Bench subtasks.

This script downloads LAB-Bench configs from HuggingFace and generates
embeddings using sentence-transformers, saving them in the same format
as the existing embedding CSVs.

Usage:
    python generate_labbench_embeddings.py                    # All text-only configs
    python generate_labbench_embeddings.py --configs LitQA2 DbQA  # Specific configs
    python generate_labbench_embeddings.py --list             # List available configs
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset, get_dataset_config_names
from tqdm import tqdm

# Configs that require images (skip by default)
SKIP_KEYWORDS = ["FigQA", "TableQA"]


def is_text_only_config(name: str) -> bool:
    """Check if config is text-only (no images)."""
    return not any(k.lower() in name.lower() for k in SKIP_KEYWORDS)


def format_input(example: dict) -> str:
    """Format a LAB-Bench example into the standard input format."""
    question = example.get("question", "")
    ideal = example.get("ideal", "")
    distractors = example.get("distractors", [])
    
    # Build choices list
    choices = [ideal] + list(distractors)
    
    # Format as (A), (B), (C), ...
    letters = [chr(ord("A") + i) for i in range(len(choices))]
    choice_lines = [f"({L}) {c}" for L, c in zip(letters, choices)]
    
    return f"{question}\n\n" + "\n".join(choice_lines)


def generate_embeddings(
    configs: list[str],
    output_dir: Path,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
):
    """Generate embeddings for specified LAB-Bench configs."""
    
    # Import sentence-transformers (lazy import for faster --list)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Error: sentence-transformers not installed.")
        print("Install with: pip install sentence-transformers")
        sys.exit(1)
    
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for cfg_name in configs:
        print(f"\n{'='*60}")
        print(f"Processing: {cfg_name}")
        print(f"{'='*60}")
        
        # Load dataset
        try:
            ds = load_dataset("futurehouse/lab-bench", cfg_name)
        except Exception as e:
            print(f"  Error loading {cfg_name}: {e}")
            continue
        
        # Get available split
        split = next((s for s in ["test", "validation", "train"] if s in ds), list(ds.keys())[0])
        data = ds[split]
        print(f"  Split: {split}, Examples: {len(data)}")
        
        # Format inputs
        inputs = []
        for ex in tqdm(data, desc="  Formatting"):
            try:
                formatted = format_input(ex)
                inputs.append(formatted)
            except Exception as e:
                print(f"  Warning: Could not format example: {e}")
                inputs.append("")
        
        # Filter out empty inputs
        valid_inputs = [(i, inp) for i, inp in enumerate(inputs) if inp.strip()]
        if not valid_inputs:
            print(f"  Warning: No valid inputs for {cfg_name}, skipping")
            continue
        
        indices, texts = zip(*valid_inputs)
        texts = list(texts)
        
        # Generate embeddings
        print(f"  Generating embeddings for {len(texts)} examples...")
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        
        # Save to CSV
        output_file = output_dir / f"LABBench_{cfg_name}.csv"
        
        rows = []
        for text, emb in zip(texts, embeddings):
            rows.append({
                "input": text,
                "embedding": emb.tolist(),
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        print(f"  Saved: {output_file}")
        print(f"  Shape: {len(rows)} x {embeddings.shape[1]}")


def main():
    parser = argparse.ArgumentParser(description="Generate LAB-Bench embeddings")
    parser.add_argument(
        "--configs",
        nargs="+",
        help="Specific configs to process (default: all text-only)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available configs and exit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent,
        help="Output directory (default: embeddings/)",
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding (default: 32)",
    )
    
    args = parser.parse_args()
    
    # Get available configs
    print("Fetching available configs...")
    all_configs = get_dataset_config_names("futurehouse/lab-bench")
    text_configs = [c for c in all_configs if is_text_only_config(c)]
    
    if args.list:
        print("\nAvailable text-only configs:")
        for c in text_configs:
            existing = (args.output_dir / f"LABBench_{c}.csv").exists()
            status = " [EXISTS]" if existing else ""
            print(f"  - {c}{status}")
        print(f"\nSkipped (require images): {[c for c in all_configs if not is_text_only_config(c)]}")
        return
    
    # Determine which configs to process
    if args.configs:
        configs = [c for c in args.configs if c in all_configs]
        invalid = [c for c in args.configs if c not in all_configs]
        if invalid:
            print(f"Warning: Invalid configs ignored: {invalid}")
    else:
        configs = text_configs
    
    if not configs:
        print("No configs to process!")
        return
    
    print(f"\nConfigs to process: {configs}")
    
    generate_embeddings(
        configs=configs,
        output_dir=args.output_dir,
        model_name=args.model,
        batch_size=args.batch_size,
    )
    
    print("\n" + "="*60)
    print("Done!")


if __name__ == "__main__":
    main()
