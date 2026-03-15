#!/usr/bin/env python
"""
Run zero-shot MCQ baseline for LAB-Bench with task curriculum appended to the question prompt.
Uses 7B model only; logic is identical to run_baseline_mcq.py except the prompt includes
the task curriculum (from embeddings/curriculum_{Task}.csv) before the question.

Usage (local):
  python run_baseline_mcq_curriculum.py \\
    --inputs data/sft_eval_LitQA2.json data/sft_eval_DbQA.json \\
    --output-dir results/baseline_mcq_curriculum_7b

Usage (Modal):
  python run_baseline_mcq_curriculum.py --modal \\
    --inputs data/sft_eval_LitQA2.json data/sft_eval_DbQA.json ... \\
    --output-dir results/baseline_mcq_curriculum_7b
"""

import argparse
import json
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent.parent / ".env")
except ImportError:
    pass

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_mcq = Path(__file__).resolve().parent.parent
if str(_mcq) not in sys.path:
    sys.path.insert(0, str(_mcq))

from evaluator import AgentInput, score_agent_from_outputs

# Reuse prompt builders from run_baseline_mcq (curriculum-aware wrappers here)
from run_baseline_mcq import (
    BASE_SYSTEM_MCQ,
    MEMORY_SYSTEM_MCQ,
    build_mcq_messages,
    build_mcq_plain_prompt,
    _load_combined_subtask,
    _dicts_to_agent_inputs,
)

# Default 7B for curriculum variant
DEFAULT_MODEL = "Qwen/Qwen2.5-7B"
DEFAULT_MAX_CURRICULUM_CHARS = 14_000  # leave room for question + choices + generation


def _task_from_stem(stem: str) -> str:
    """Infer LAB-Bench task name from eval file stem (e.g. sft_eval_LitQA2 -> LitQA2)."""
    s = stem.replace("sft_eval_", "").replace("_dc_rs", "").replace("_vmg_global", "")
    return s.strip("_") or stem


def load_curriculum_for_task(repo_root: Path, task: str, max_chars: int = DEFAULT_MAX_CURRICULUM_CHARS) -> str:
    """Load curriculum text for a task from embeddings/curriculum_{task}.csv (concat 'text' column)."""
    csv_path = repo_root / "embeddings" / f"curriculum_{task}.csv"
    if not csv_path.exists():
        return ""
    try:
        df = pd.read_csv(csv_path)
        if "text" not in df.columns:
            return ""
        full = "\n\n".join(df["text"].astype(str).dropna().tolist())
        if max_chars and len(full) > max_chars:
            full = full[:max_chars] + "\n\n[... curriculum truncated ...]"
        return full.strip()
    except Exception:
        return ""


def build_mcq_messages_with_curriculum(
    question: str,
    choices: dict,
    entries: list,
    curriculum_text: str,
) -> tuple[str, str]:
    """Same as build_mcq_messages but prepends [TASK CURRICULUM] block to user content when curriculum_text is non-empty."""
    system, user_content = build_mcq_messages(question, choices, entries)
    if curriculum_text:
        user_content = f"[TASK CURRICULUM]\n{curriculum_text}\n\n[QUESTION]\n{user_content}"
    return system, user_content


def build_mcq_plain_prompt_with_curriculum(
    question: str,
    choices: dict,
    entries: list,
    curriculum_text: str,
) -> str:
    """Plain prompt with curriculum prepended (for base models)."""
    system, user = build_mcq_messages_with_curriculum(question, choices, entries, curriculum_text)
    return f"{system}\n\n{user}"


def _run_modal(args):
    """Invoke Modal MCQ curriculum baseline."""
    try:
        import modal
    except ImportError:
        raise SystemExit("Install modal: pip install modal")
    run_fn = modal.Function.from_name("sft-qwen-pipeline", "run_baseline_mcq_curriculum_modal")
    run_fn.local(
        inputs=" ".join(str(Path(p).resolve()) for p in args.inputs),
        output_dir=str(Path(args.output_dir).resolve()),
        model_name=args.model_name,
        max_per_subtask=100,
        seed=42,
        max_new_tokens=args.max_new_tokens,
        batch_size=16,
        temperature=args.temperature,
        max_curriculum_chars=args.max_curriculum_chars,
    )


@torch.no_grad()
def run_baseline_curriculum(
    model,
    tokenizer,
    eval_path: str,
    output_path: Path,
    curriculum_text: str,
    max_new_tokens: int = 2,
    max_per_subtask: int = 100,
    seed: int = 42,
    model_name: str = "",
    temperature: float = 0.3,
) -> dict:
    """Same as run_baseline but uses curriculum in the prompt (output_path naming: baseline_mcq_curriculum_*)."""
    in_path = Path(eval_path)
    raw = _load_combined_subtask(in_path, max_per_subtask, seed)
    examples = _dicts_to_agent_inputs(raw)

    use_chat_template = "Instruct" in (model_name or "")

    def agent_fn(inp: AgentInput) -> str:
        if use_chat_template:
            system, user = build_mcq_messages_with_curriculum(
                inp.question,
                inp.choices,
                inp.retrieved_entries,
                curriculum_text,
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = build_mcq_plain_prompt_with_curriculum(
                inp.question,
                inp.choices,
                inp.retrieved_entries,
                curriculum_text,
            )
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048 - max_new_tokens,
        ).to(model.device)
        input_length = inputs["input_ids"].shape[1]
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        generated_ids = output_ids[0][input_length:]
        return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    outputs = [agent_fn(ex) for ex in examples]
    responses = [
        {
            "example_id": ex.example_id,
            "model_output": out,
            "gold_answer": ex.gold_answer,
            "ideal": ex.ideal,
        }
        for ex, out in zip(examples, outputs)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    responses_path = output_path.parent / output_path.name.replace("baseline_mcq_curriculum", "responses_mcq_curriculum")
    with responses_path.open("w") as f:
        json.dump({"model": model_name, "file_stem": in_path.stem, "responses": responses}, f, indent=2)

    metrics = score_agent_from_outputs(examples, outputs)
    with output_path.open("w") as f:
        json.dump({"metrics": metrics, "outputs": responses}, f, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run zero-shot MCQ baseline with task curriculum in prompt (7B, LAB-Bench)"
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
        help="HuggingFace model (default 7B for curriculum variant)",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Eval JSON files (e.g. data/sft_eval_LitQA2.json)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for baseline outputs",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=2,
        help="Letter-only output",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--max-curriculum-chars",
        type=int,
        default=DEFAULT_MAX_CURRICULUM_CHARS,
        help="Max characters of curriculum to include (truncate to fit context)",
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Run on Modal",
    )
    args = parser.parse_args()

    if args.modal:
        _run_modal(args)
        return

    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    out_dir = Path(args.output_dir)
    model_tag = "32b" if "32" in args.model_name else "7b"
    all_metrics = []

    for in_path in args.inputs:
        in_path = Path(in_path)
        if not in_path.exists():
            print(f"  SKIP (not found): {in_path}")
            continue
        stem = in_path.stem
        task = _task_from_stem(stem)
        curriculum_text = load_curriculum_for_task(repo_root, task, args.max_curriculum_chars)
        if curriculum_text:
            print(f"  Curriculum for {task}: {len(curriculum_text)} chars")
        else:
            print(f"  No curriculum for task '{task}' (missing or empty embeddings/curriculum_{task}.csv)")
        out_path = out_dir / f"baseline_mcq_curriculum_qwen{model_tag}_{stem}.json"
        print(f"  Running: {in_path.name} -> {out_path.name}")
        m = run_baseline_curriculum(
            model,
            tokenizer,
            str(in_path),
            out_path,
            curriculum_text=curriculum_text,
            max_new_tokens=args.max_new_tokens,
            max_per_subtask=100,
            seed=42,
            model_name=args.model_name,
            temperature=args.temperature,
        )
        all_metrics.append((stem, m))
        print(f"    Accuracy: {m['accuracy']:.1f}% ({m['correct']}/{m['total']})")

    print("\n" + "=" * 60)
    print("Baseline MCQ + curriculum (exact match) summary")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    for stem, m in all_metrics:
        print(f"  {stem}: {m['accuracy']:.1f}%")
    total_correct = sum(m["correct"] for _, m in all_metrics)
    total_examples = sum(m["total"] for _, m in all_metrics)
    overall = (total_correct / total_examples * 100) if total_examples else 0
    print(f"  Overall: {overall:.1f}% ({total_correct}/{total_examples})")


if __name__ == "__main__":
    main()
