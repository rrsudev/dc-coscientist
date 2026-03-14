"""
SFT pipeline for MCQ-format LAB-Bench.

Uses:
  - Answer choices in prompts (when available)
  - Gold answer / ideal as training target
  - Exact-match evaluation (no semantic similarity)

Architecture unchanged from labbench_sft; only prompting and evaluation differ.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

# Add parent lab_models for imports
_parent = Path(__file__).resolve().parent.parent
if str(_parent) not in sys.path:
    sys.path.insert(0, str(_parent))

from labbench_sft import (
    SFTConfig,
    SFTDataset,
    SFTExample,
    SFTVariant,
    RetrievedEntry,
    TeacherOutput,
    call_model_api,
    call_model_local,
    format_as_chat,
    validate_no_leakage,
    ModelBackend,
    SFTDataCollator,
    compute_avg_k,
    compute_selectivity_correlation,
    SelectivityResult,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)

# MCQ evaluator (exact match)
from evaluator import (
    extract_answer_for_exact_match,
    is_correct_exact,
)


# ============================================================
# MCQ Format
# ============================================================

SYSTEM_PROMPT_MCQ = """You are a biology research assistant. Given a question, answer choices (when provided), and retrieved memory entries, use only relevant entries to answer. Output your final answer in <ANSWER>...</ANSWER>. Use the letter (A/B/C/D) or exact answer text as appropriate."""

# Letter-only inference prompt (matches non-instruct MCQ baseline)
BASE_SYSTEM_LETTER_ONLY = (
    "You are answering a multiple-choice biology question. "
    "Return ONLY the single letter of the correct option (A, B, C, D …). "
    "No explanation. No punctuation. Just one letter."
)
MEMORY_SYSTEM_LETTER_ONLY = (
    "You are answering a multiple-choice biology question. "
    "A memory cheatsheet with potentially relevant facts is provided — use it if helpful. "
    "Return ONLY the single letter of the correct option (A, B, C, D …). "
    "No explanation. No punctuation. Just one letter."
)


def format_inference_prompt_letter_only(example: SFTExample) -> Tuple[str, str]:
    """Build (system, user) for inference matching MCQ baseline (letter-only output)."""
    question = (example.question_text or "").strip()
    choices = example.answer_choices or {}
    entries = example.retrieved_entries or []

    choice_list = [v for _, v in sorted(choices.items())] if choices else []
    letters = [chr(ord("A") + i) for i in range(len(choice_list))]
    choice_block = "\n".join(f"{L}. {c}" for L, c in zip(letters, choice_list))
    user_content = f"{question}\n\n{choice_block}\n\nAnswer:" if choice_block else f"{question}\n\nAnswer:"

    if entries:
        mem_block = "\n".join(
            f"- {e.text}" for e in sorted(entries, key=lambda x: x.rank)
        )
        user_content = f"[MEMORY CHEATSHEET]\n{mem_block}\n\n[QUESTION]\n{user_content}"
        system = MEMORY_SYSTEM_LETTER_ONLY
    else:
        system = BASE_SYSTEM_LETTER_ONLY
    return system, user_content


def format_student_input_mcq(
    example: SFTExample,
    variant: SFTVariant,
    shuffle_seed: Optional[int] = None,
) -> Tuple[str, str, str]:
    """
    Format example for MCQ training: question + choices (when available) + memory entries.

    Target: gold_answer letter when available, else ideal.
    """
    question = example.question_text
    entries = example.retrieved_entries
    teacher = example.teacher_output

    # Variant-specific entry handling (same as labbench_sft)
    if variant == SFTVariant.ORACLE:
        used_entries = [e for e in entries if e.rank in teacher.entries_used]
        entries = []
        for new_rank, entry in enumerate(sorted(used_entries, key=lambda x: x.rank), start=1):
            entries.append(RetrievedEntry(
                rank=new_rank,
                text=entry.text,
                cosine_similarity=entry.cosine_similarity,
                entry_id=entry.entry_id,
            ))
    elif variant == SFTVariant.SHUFFLE:
        entries_copy = list(entries)
        rng = random.Random(shuffle_seed if shuffle_seed is not None else hash(example.example_id))
        rng.shuffle(entries_copy)
        entries = []
        for new_rank, entry in enumerate(entries_copy, start=1):
            entries.append(RetrievedEntry(
                rank=new_rank,
                text=entry.text,
                cosine_similarity=entry.cosine_similarity,
                entry_id=entry.entry_id,
            ))

    entries_str = "\n".join(
        f"[{e.rank}] {e.text}" for e in sorted(entries, key=lambda x: x.rank)
    )

    system = SYSTEM_PROMPT_MCQ

    # Include answer choices when available
    choices_block = ""
    if example.answer_choices:
        choices_lines = [f"{k}: {v}" for k, v in sorted(example.answer_choices.items())]
        choices_block = "\nAnswer choices:\n" + "\n".join(choices_lines) + "\n\n"

    user = f"""Question: {question}
{choices_block}Memory entries:
{entries_str}

Answer using the letter (A/B/C/D) or the exact answer text. Wrap your final answer in <ANSWER>...</ANSWER>."""

    # Target: gold_answer letter or ideal
    answer_target = example.gold_answer if (example.gold_answer and len(example.gold_answer.strip()) == 1) else (example.ideal or example.gold_answer or "")

    assistant_suffix = f"""
<ANSWER>
{answer_target}
</ANSWER>"""
    if variant == SFTVariant.RATIONALE and teacher.retrieval_rationale:
        rationale_lines = [
            f"Entry [{r.entry_rank}]: {'relevant' if r.used else 'not relevant'} — {r.reason}"
            for r in sorted(teacher.retrieval_rationale, key=lambda x: x.entry_rank)
        ]
        assistant = "\n".join(rationale_lines) + "\n\n" + teacher.reasoning + assistant_suffix
    else:
        assistant = teacher.reasoning + assistant_suffix

    return system, user, assistant


# ============================================================
# MCQ Dataset
# ============================================================


class SFTDatasetMcq(SFTDataset):
    """SFTDataset using MCQ format."""

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        shuffle_seed = idx if self.config.variant == SFTVariant.SHUFFLE else None
        system, user, assistant = format_student_input_mcq(
            example, self.config.variant, shuffle_seed
        )
        full_text = format_as_chat(system, user, assistant)

        tokens = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].squeeze(0)
        attention_mask = tokens["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        assistant_marker = "<|assistant|>"
        assistant_tokens = self.tokenizer.encode(assistant_marker, add_special_tokens=False)
        input_ids_list = input_ids.tolist()
        assistant_start = None
        for i in range(len(input_ids_list) - len(assistant_tokens) + 1):
            if input_ids_list[i : i + len(assistant_tokens)] == assistant_tokens:
                assistant_start = i + len(assistant_tokens)
                break

        if assistant_start is not None:
            labels[:assistant_start] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ============================================================
# MCQ Evaluation (exact match)
# ============================================================


def evaluate_model_mcq(
    model: Optional[PreTrainedModel],
    tokenizer: Optional[PreTrainedTokenizer],
    examples: List[SFTExample],
    config: SFTConfig,
    variant: SFTVariant,
    use_letter_only_prompt: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate model using exact-match scoring (no semantic similarity).
    When use_letter_only_prompt=True, uses MCQ baseline style (letter-only output, max 8 tokens).
    """
    backend = getattr(config, "inference_backend", "local")
    if backend == ModelBackend.LOCAL and (model is None or tokenizer is None):
        raise ValueError("Local backend requires model and tokenizer")
    if model is not None:
        model.eval()

    max_tokens = 8 if use_letter_only_prompt else config.max_new_tokens

    by_domain: Dict[str, List[Tuple[SFTExample, str]]] = {}

    for example in examples:
        if use_letter_only_prompt:
            system, user = format_inference_prompt_letter_only(example)
        else:
            shuffle_seed = None
            system, user, _ = format_student_input_mcq(example, variant, shuffle_seed)
        prompt = f"""<|system|>
{system}

<|user|>
{user}

<|assistant|>
"""

        if backend == ModelBackend.API:
            generated = call_model_api(
                prompt=prompt,
                model_name=config.model_name,
                temperature=config.temperature,
                max_tokens=max_tokens,
            )
        elif backend == ModelBackend.MOCK:
            target = example.ideal or example.gold_answer
            generated = (target or "A")[:1] if use_letter_only_prompt else f"<ANSWER>\n{target}\n</ANSWER>"
        else:
            generated = call_model_local(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                temperature=config.temperature,
                max_new_tokens=max_tokens,
            )

        if example.domain not in by_domain:
            by_domain[example.domain] = []
        by_domain[example.domain].append((example, generated))

    results = {}
    for domain, pairs in by_domain.items():
        domain_examples = [p[0] for p in pairs]
        domain_outputs = [p[1] for p in pairs]

        correct_list = []
        for ex, out in pairs:
            pred = extract_answer_for_exact_match(out, ex.answer_choices)
            correct_list.append(
                is_correct_exact(pred, ex.gold_answer, ex.ideal, ex.answer_choices)
            )

        accuracy = np.mean(correct_list) * 100.0
        avg_k = compute_avg_k(
            domain_outputs, domain_examples, getattr(config, "avg_k_min_overlap_tokens", 10)
        )
        selectivity = compute_selectivity_correlation(
            domain_examples, domain_outputs, correct_list,
            getattr(config, "avg_k_min_overlap_tokens", 10),
        )

        results[domain] = {
            "accuracy": accuracy,
            "avg_k": avg_k,
            "selectivity": selectivity,
            "n_examples": len(pairs),
        }

    return results


# ============================================================
# MCQ Training
# ============================================================


def train_sft_mcq(config: SFTConfig) -> Dict[str, Any]:
    """
    Run SFT training with MCQ format and exact-match evaluation.
    """
    print(f"Starting MCQ SFT: variant={config.variant.value}")

    print("Step 1: Validating no data leakage...")
    validate_no_leakage(config.train_data_path, config.eval_data_path)

    print("Step 2: Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if torch.cuda.is_available():
        model.gradient_checkpointing_enable()

    print("Step 3: Preparing MCQ datasets...")
    train_dataset = SFTDatasetMcq(
        config.train_data_path, tokenizer, config,
        filter_correct_only=config.filter_correct_only,
    )
    eval_dataset = SFTDatasetMcq(
        config.eval_data_path, tokenizer, config,
        filter_correct_only=False,
    )

    print("Step 4: Training...")
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="no",
        load_best_model_at_end=False,
        bf16=torch.cuda.is_available(),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SFTDataCollator(tokenizer),
    )
    trainer.train()

    print("Step 5: Evaluating (exact match)...")
    with open(config.eval_data_path, "r") as f:
        eval_raw = json.load(f)
    eval_examples = [SFTExample.from_dict(r) for r in eval_raw]
    if len(eval_examples) > config.max_eval_per_subtask:
        rng = random.Random(config.eval_seed)
        eval_examples = rng.sample(eval_examples, config.max_eval_per_subtask)
        print(f"  Subsampled eval to {config.max_eval_per_subtask} (seed={config.eval_seed})")

    metrics_by_domain = evaluate_model_mcq(
        model, tokenizer, eval_examples, config, config.variant
    )

    print("\n" + "=" * 60)
    print(f"MCQ EVALUATION (exact match): {config.variant.value}")
    print("=" * 60)

    for domain, m in metrics_by_domain.items():
        sel = m["selectivity"]
        sel_str = f"{sel.correlation:.3f}" if isinstance(sel, SelectivityResult) else str(sel)
        print(f"\n{domain}:")
        print(f"  Accuracy:     {m['accuracy']:.1f}%")
        print(f"  avg-k:        {m['avg_k']:.2f}")
        print(f"  Selectivity:  {sel_str}")
        print(f"  N examples:   {m['n_examples']}")

    results = {
        "variant": config.variant.value,
        "eval_mode": "exact_match",
        "config": {
            "model_name": config.model_name,
            "batch_size": config.batch_size,
            "num_epochs": config.num_epochs,
            "learning_rate": config.learning_rate,
        },
        "metrics": {
            d: {
                "accuracy": m["accuracy"],
                "avg_k": m["avg_k"],
                "selectivity": (
                    {"correlation": m["selectivity"].correlation, "p_value": m["selectivity"].p_value}
                    if isinstance(m["selectivity"], SelectivityResult)
                    else str(m["selectivity"])
                ),
                "n_examples": m["n_examples"],
            }
            for d, m in metrics_by_domain.items()
        },
    }

    os.makedirs(os.path.dirname(config.results_path) or ".", exist_ok=True)
    with open(config.results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {config.results_path}")

    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    print(f"Model saved to {config.output_dir}")

    return results
