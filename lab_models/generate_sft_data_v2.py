#!/usr/bin/env python3
"""
Teacher data generation for SFT training with two modes:

1. ORACLE MODE (--oracle): Injects gold key_passage at rank-1
   - Use ONLY for SFT-Oracle ablation (upper bound condition)
   - Output: sft_train_oracle.json, sft_eval_oracle.json
   
2. NATURAL MODE (--natural, default): Uses rich corpus retrieval only
   - Use for SFT-Base, SFT-Rationale, SFT-Shuffle
   - No gold injection - tests genuine retrieval quality
   - Output: sft_train_natural.json, sft_eval_natural.json

WARNING: Do NOT train SFT-Base/Rationale/Shuffle on oracle data!
Oracle injection creates rank-1 memorization bias that corrupts:
- SFT-Shuffle (no longer tests rank bias)
- avg-k measurement (low avg-k would be rank memorization, not selectivity)
- DC-Bank inference (DC won't put gold at rank-1)

Usage:
    # Natural retrieval (for SFT-Base, SFT-Rationale, SFT-Shuffle)
    python generate_sft_data_oracle.py --natural --output ../data/sft_train_natural.json
    
    # Oracle injection (ONLY for SFT-Oracle upper bound)
    python generate_sft_data_oracle.py --oracle --output ../data/sft_train_oracle.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from labbench_litqa2_components import LitQA2EmbeddingMemory
from generate_sft_data import (
    TeacherConfig,
    build_teacher_system_prompt,
    build_teacher_user_prompt_structured,
    call_teacher_model,
    parse_teacher_output_structured,
    load_cache,
    save_cache,
    get_cache_key,
)


@dataclass
class OracleConfig(TeacherConfig):
    """Extended config for oracle/natural data generation."""
    
    litqa2_json: str = "../data/litqa2_full.json"
    
    # Mode selection
    mode: str = "natural"  # "oracle" or "natural"
    
    # Oracle mode: inject key_passage at rank-1 (ONLY for SFT-Oracle)
    inject_key_passage: bool = False  # Set by mode
    
    # Natural mode: how many entries to retrieve from corpus
    top_k: int = 3
    
    # Oracle mode: how many distractors to add after key_passage
    distractor_count: int = 2
    
    def __post_init__(self):
        """Set inject_key_passage based on mode."""
        if self.mode == "oracle":
            self.inject_key_passage = True
        else:
            self.inject_key_passage = False


def load_litqa2_questions(json_path: str) -> List[Dict[str, Any]]:
    """Load questions with key_passages from litqa2_full.json."""
    with open(json_path) as f:
        questions = json.load(f)
    
    print(f"Loaded {len(questions)} questions from {json_path}")
    return questions


def format_answer_choices(question: Dict[str, Any]) -> Dict[str, str]:
    """Format answer choices from question dict as a letter -> text dict."""
    ideal = question["ideal"]
    distractors = question.get("distractors", [])
    
    # Create choices list with ideal answer first, then shuffle for fairness
    all_choices = [ideal] + distractors
    
    # For reproducibility, sort alphabetically
    all_choices = sorted(set(all_choices))
    
    # Convert to dict with A, B, C, ... keys
    return {chr(65 + i): choice for i, choice in enumerate(all_choices)}


def generate_oracle_dataset(config: OracleConfig) -> Tuple[List[Dict], Dict]:
    """
    Generate SFT training data in oracle or natural mode.
    
    Oracle mode: Injects gold key_passage at rank-1 (for SFT-Oracle only)
    Natural mode: Uses pure retrieval from rich corpus (for Base/Rationale/Shuffle)
    
    Returns:
        records: List of training records
        stats: Statistics dict (includes gold_in_top_k tracking for natural mode)
    """
    # Load questions with key_passages
    questions = load_litqa2_questions(config.litqa2_json)
    
    # Load embedding memory
    memory_bank = None
    try:
        memory_bank = LitQA2EmbeddingMemory.from_csv(config.embeddings_csv)
        print(f"Loaded memory bank with {len(memory_bank.texts)} entries")
    except Exception as e:
        print(f"Warning: Could not load memory bank: {e}")
        if config.mode == "natural":
            raise ValueError("Natural mode requires a working memory bank for retrieval")
    
    # Apply limits
    n_examples = len(questions)
    if config.dry_run:
        n_examples = min(config.dry_run_count, n_examples)
    if config.max_examples:
        n_examples = min(config.max_examples, n_examples)
    
    questions = questions[:n_examples]
    
    mode_str = "ORACLE" if config.inject_key_passage else "NATURAL"
    print(f"Generating teacher outputs for {len(questions)} examples ({mode_str} mode)...")
    
    # Load cache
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
        "entries_used_count": 0,
        # Natural mode tracking
        "gold_in_top1": 0,
        "gold_in_top3": 0,
        "gold_not_retrieved": 0,
    }
    
    for idx, question in enumerate(tqdm(questions)):
        stats["total"] += 1
        
        example_id = question.get("question_id", f"litqa2_{idx:04d}")
        # Cache key includes mode to keep oracle/natural caches separate
        cache_key = f"{example_id}|{config.mode}|{config.backend}|{config.teacher_model}"
        
        question_text = question["question"]
        answer_choices = format_answer_choices(question)
        gold_answer = question["ideal"]
        key_passage = question.get("key_passage", "")
        
        # Build retrieved entries based on mode
        retrieved_entries = []
        gold_rank = None  # Track where gold passage appears naturally
        
        if config.mode == "oracle" and key_passage:
            # ORACLE MODE: Inject gold key_passage at rank-1
            retrieved_entries.append({
                "rank": 1,
                "text": key_passage,
                "cosine_similarity": 1.0,
                "entry_id": f"{example_id}_key_passage",
                "is_gold": True,
            })
            gold_rank = 1
            stats["gold_in_top1"] += 1
            stats["gold_in_top3"] += 1
            
            # Add distractors from memory bank
            if memory_bank and config.distractor_count > 0:
                candidates = memory_bank.retrieve_top_k(question_text, config.distractor_count + 5)
                
                added = 0
                for candidate in candidates:
                    if added >= config.distractor_count:
                        break
                    # Skip if same as key_passage
                    if key_passage and candidate.strip() == key_passage.strip():
                        continue
                    
                    retrieved_entries.append({
                        "rank": len(retrieved_entries) + 1,
                        "text": candidate,
                        "cosine_similarity": 0.5,
                        "entry_id": f"{example_id}_distractor_{added}",
                        "is_gold": False,
                    })
                    added += 1
        
        else:
            # NATURAL MODE: Pure retrieval from corpus, no gold injection
            if memory_bank:
                candidates = memory_bank.retrieve_top_k(question_text, config.top_k)
                
                # Compute actual similarity scores
                query_emb = memory_bank._embed_query(question_text)
                
                for rank, candidate in enumerate(candidates, start=1):
                    # Compute cosine similarity
                    entry_idx = memory_bank.text_to_idx.get(candidate)
                    if entry_idx is not None:
                        entry_emb = memory_bank.embeddings[entry_idx]
                        cos_sim = float(np.dot(query_emb, entry_emb) / (
                            np.linalg.norm(query_emb) * np.linalg.norm(entry_emb) + 1e-8
                        ))
                    else:
                        cos_sim = 0.0
                    
                    # Check if this is the gold passage
                    is_gold = key_passage and candidate.strip() == key_passage.strip()
                    if is_gold:
                        gold_rank = rank
                    
                    retrieved_entries.append({
                        "rank": rank,
                        "text": candidate,
                        "cosine_similarity": round(cos_sim, 4),
                        "entry_id": f"{example_id}_retrieved_{rank}",
                        "is_gold": is_gold,
                    })
                
                # Track gold passage retrieval stats
                if gold_rank == 1:
                    stats["gold_in_top1"] += 1
                    stats["gold_in_top3"] += 1
                elif gold_rank is not None and gold_rank <= 3:
                    stats["gold_in_top3"] += 1
                elif gold_rank is None:
                    stats["gold_not_retrieved"] += 1
        
        # Check cache
        if config.use_cache and cache_key in cache:
            stats["cache_hits"] += 1
            teacher_response = cache[cache_key]["teacher_response"]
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
                print(f"Key passage: {key_passage[:100]}..." if key_passage else "No key passage")
                print(f"\nUser prompt (truncated):\n{user_prompt[:500]}...")
            
            teacher_response = call_teacher_model(
                system_prompt, user_prompt, config.teacher_model, config.temperature,
                backend=config.backend
            )
            
            # Save to cache
            if config.save_cache:
                cache[cache_key] = {
                    "example_id": example_id,
                    "teacher_response": teacher_response,
                    "backend": config.backend,
                    "model": config.teacher_model,
                }
        
        # Save cache periodically
        if config.save_cache and stats["total"] % 10 == 0:
            save_cache(cache, config.cache_path)
        
        if config.verbose or config.dry_run:
            print(f"\nTeacher response:\n{teacher_response[:800]}...")
        
        # Parse response
        parsed = parse_teacher_output_structured(
            teacher_response, len(retrieved_entries), config.include_rationale
        )
        
        if parsed.success:
            stats["parse_success"] += 1
            if parsed.entries_used:
                stats["entries_used_count"] += len(parsed.entries_used)
        else:
            stats["parse_failures"].append({
                "example_id": example_id,
                "error": parsed.error_message,
            })
            if config.verbose or config.dry_run:
                print(f"\n*** PARSE FAILURE: {parsed.error_message} ***")
        
        # Check correctness
        is_correct = parsed.final_answer.strip().upper() == gold_answer.strip().upper()
        if not is_correct:
            # Try matching first letter
            if parsed.final_answer and gold_answer:
                fa = parsed.final_answer.strip().upper()
                ga = gold_answer.strip().upper()
                # Find which choice letter corresponds to gold answer
                for letter, choice in answer_choices.items():
                    if choice.strip().upper() == ga or ga in choice.upper():
                        if fa.startswith(letter) or fa == letter:
                            is_correct = True
                            break
        
        if is_correct:
            stats["correct"] += 1
        
        if config.verbose or config.dry_run:
            print(f"\nParsed result:")
            print(f"  Final answer: {parsed.final_answer}")
            print(f"  Entries used: {parsed.entries_used}")
            print(f"  Is correct: {is_correct}")
            if config.mode == "natural":
                print(f"  Gold passage rank: {gold_rank if gold_rank else 'NOT RETRIEVED'}")
        
        # Build record
        record = {
            "example_id": example_id,
            "domain": "LitQA2",
            "question_text": question_text,
            "answer_choices": answer_choices,
            "gold_answer": gold_answer,
            "key_passage": key_passage,
            "retrieved_entries": retrieved_entries,
            "mode": config.mode,
            "gold_passage_rank": gold_rank,  # None if not in top-k
            "teacher_output": {
                "entries_used": parsed.entries_used,
                "entries_ignored": parsed.entries_ignored,
                "reasoning": parsed.reasoning,
                "final_answer": parsed.final_answer,
                "is_correct": is_correct,
            },
        }
        
        if config.include_rationale and parsed.retrieval_rationale:
            record["teacher_output"]["retrieval_rationale"] = parsed.retrieval_rationale
        
        all_records.append(record)
    
    # Final cache save
    if config.save_cache:
        save_cache(cache, config.cache_path)
    
    # Print stats
    print(f"\n{'='*60}")
    print(f"GENERATION STATS ({config.mode.upper()} MODE)")
    print(f"{'='*60}")
    print(f"Total examples: {stats['total']}")
    print(f"Parse success: {stats['parse_success']} ({100*stats['parse_success']/stats['total']:.1f}%)")
    print(f"Correct answers: {stats['correct']} ({100*stats['correct']/stats['total']:.1f}%)")
    print(f"Cache hits: {stats['cache_hits']}")
    print(f"Cache misses: {stats['cache_misses']}")
    if stats['parse_success'] > 0:
        avg_entries_used = stats['entries_used_count'] / stats['parse_success']
        print(f"Avg entries used: {avg_entries_used:.2f}")
    
    # Natural mode: print gold passage retrieval stats
    if config.mode == "natural" and stats['total'] > 0:
        print(f"\n--- Gold Passage Retrieval ---")
        print(f"Gold in top-1: {stats['gold_in_top1']} ({100*stats['gold_in_top1']/stats['total']:.1f}%)")
        print(f"Gold in top-3: {stats['gold_in_top3']} ({100*stats['gold_in_top3']/stats['total']:.1f}%)")
        print(f"Gold NOT retrieved: {stats['gold_not_retrieved']} ({100*stats['gold_not_retrieved']/stats['total']:.1f}%)")
        if stats['gold_in_top3'] / stats['total'] < 0.6:
            print("\n⚠ WARNING: Gold passage retrieval rate is low (<60%)")
            print("  Consider using a better embedding model (SPECTER2, text-embedding-3-large)")
    
    return all_records, stats


def split_and_save(
    records: List[Dict],
    train_path: str,
    eval_path: str,
    train_ratio: float = 0.85,
) -> None:
    """Split records into train/eval and save."""
    n_train = int(len(records) * train_ratio)
    
    # Shuffle for randomness (with fixed seed for reproducibility)
    import random
    random.seed(42)
    shuffled = records.copy()
    random.shuffle(shuffled)
    
    train_records = shuffled[:n_train]
    eval_records = shuffled[n_train:]
    
    # Add split labels
    for r in train_records:
        r["split"] = "train"
    for r in eval_records:
        r["split"] = "eval"
    
    # Save
    os.makedirs(os.path.dirname(train_path) or ".", exist_ok=True)
    
    with open(train_path, "w") as f:
        json.dump(train_records, f, indent=2)
    print(f"Saved {len(train_records)} train examples to {train_path}")
    
    with open(eval_path, "w") as f:
        json.dump(eval_records, f, indent=2)
    print(f"Saved {len(eval_records)} eval examples to {eval_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate SFT training data (oracle or natural mode)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --natural (default): Pure retrieval from rich corpus. Use for SFT-Base, 
                       SFT-Rationale, SFT-Shuffle. No gold injection.
  
  --oracle: Injects gold key_passage at rank-1. Use ONLY for SFT-Oracle 
            ablation (upper bound condition).

Examples:
  # Natural retrieval (for SFT-Base, SFT-Rationale, SFT-Shuffle)
  python generate_sft_data_oracle.py --natural --output ../data/sft_train_natural.json
  
  # Oracle injection (ONLY for SFT-Oracle upper bound)
  python generate_sft_data_oracle.py --oracle --output ../data/sft_train_oracle.json
"""
    )
    
    # Mode selection (mutually exclusive)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--natural",
        action="store_true",
        help="Natural retrieval mode (for Base/Rationale/Shuffle variants)"
    )
    mode_group.add_argument(
        "--oracle",
        action="store_true",
        help="Oracle mode: inject gold key_passage at rank-1 (ONLY for SFT-Oracle)"
    )
    
    parser.add_argument(
        "--litqa2-json",
        default="../data/litqa2_full.json",
        help="Path to litqa2_full.json with key_passages"
    )
    parser.add_argument(
        "--embeddings-csv",
        default="../embeddings/LABBench_LitQA2_rich.csv",
        help="Path to embeddings CSV for retrieval"
    )
    parser.add_argument(
        "--output",
        default=None,  # Will be set based on mode
        help="Output train JSON path (default: sft_train_{mode}.json)"
    )
    parser.add_argument(
        "--eval-output",
        default=None,  # Will be set based on mode
        help="Output eval JSON path (default: sft_eval_{mode}.json)"
    )
    parser.add_argument(
        "--teacher-model",
        default="Qwen/Qwen2.5-32B-Instruct",
        help="Teacher model name"
    )
    parser.add_argument(
        "--backend",
        default="modal",
        choices=["api", "local", "mock", "modal"],
        help="Model backend"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of entries to retrieve (natural mode)"
    )
    parser.add_argument(
        "--distractor-count",
        type=int,
        default=2,
        help="Number of distractors after key_passage (oracle mode)"
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.85,
        help="Train/eval split ratio"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run on small subset"
    )
    parser.add_argument(
        "--dry-run-count",
        type=int,
        default=5,
        help="Number of examples for dry run"
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Max examples to process"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed output"
    )
    parser.add_argument(
        "--cache-path",
        default=None,  # Will be set based on mode
        help="Cache file path (default: teacher_cache_{mode}.json)"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching"
    )
    args = parser.parse_args()
    
    # Determine mode
    mode = "oracle" if args.oracle else "natural"
    
    # Set defaults based on mode
    output = args.output or f"../data/sft_train_{mode}.json"
    eval_output = args.eval_output or f"../data/sft_eval_{mode}.json"
    cache_path = args.cache_path or f"../data/teacher_cache_{mode}.json"
    
    config = OracleConfig(
        litqa2_json=args.litqa2_json,
        embeddings_csv=args.embeddings_csv,
        output_path=output,
        eval_output_path=eval_output,
        teacher_model=args.teacher_model,
        backend=args.backend,
        mode=mode,
        top_k=args.top_k,
        distractor_count=args.distractor_count,
        train_split_ratio=args.train_split,
        include_rationale=True,
        dry_run=args.dry_run,
        dry_run_count=args.dry_run_count,
        max_examples=args.max_examples,
        verbose=args.verbose,
        cache_path=cache_path,
        use_cache=not args.no_cache,
        save_cache=not args.no_cache,
    )
    
    print("=" * 60)
    print(f"SFT DATA GENERATION ({mode.upper()} MODE)")
    print("=" * 60)
    print(f"Mode: {mode.upper()}")
    if mode == "oracle":
        print("  ⚠ ORACLE MODE - Use ONLY for SFT-Oracle ablation!")
        print(f"  Gold key_passage injected at rank-1 + {config.distractor_count} distractors")
    else:
        print(f"  Natural retrieval from rich corpus (top-{config.top_k})")
        print("  Use for SFT-Base, SFT-Rationale, SFT-Shuffle")
    print()
    print(f"Questions: {config.litqa2_json}")
    print(f"Embeddings: {config.embeddings_csv}")
    print(f"Teacher model: {config.teacher_model}")
    print(f"Backend: {config.backend}")
    print(f"Output: {output}")
    print(f"Cache: {cache_path}")
    print(f"Dry run: {config.dry_run}")
    print()
    
    records, stats = generate_oracle_dataset(config)
    
    if records:
        split_and_save(
            records,
            config.output_path,
            config.eval_output_path,
            config.train_split_ratio,
        )


if __name__ == "__main__":
    main()
