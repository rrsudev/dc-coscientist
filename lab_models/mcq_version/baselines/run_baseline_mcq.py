#!/usr/bin/env python
"""
Run zero-shot baselines with MCQ format and evaluation harness (exact match).

Usage (local):
  python run_baseline_mcq.py --model-name Qwen/Qwen2.5-7B \\
    --inputs data/sft_eval_LitQA2.json data/sft_eval_DbQA.json \\
    --output-dir results/baseline_mcq_7b

Usage (Modal - parallel, fast):
  python run_baseline_mcq.py --modal --model-name Qwen/Qwen2.5-7B \\
    --inputs data/sft_eval_LitQA2.json data/sft_eval_DbQA.json ... \\
    --output-dir results/baseline_mcq_7b
"""

import argparse
import json
import sys
from pathlib import Path

# Load HF_TOKEN from .env before any HuggingFace calls
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent.parent / ".env")
except ImportError:
    pass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add mcq_version for evaluator
_mcq = Path(__file__).resolve().parent.parent
if str(_mcq) not in sys.path:
    sys.path.insert(0, str(_mcq))

from evaluator import AgentInput, score_agent, load_eval_examples


def _run_modal(args):
    """Invoke Modal MCQ baseline (runs on Modal, parallel across subtasks)."""
    try:
        import modal
    except ImportError:
        raise SystemExit("Install modal: pip install modal")
    run_fn = modal.Function.from_name("sft-qwen-pipeline", "run_baseline_mcq_modal")
    run_fn.local(
        inputs=" ".join(str(Path(p).resolve()) for p in args.inputs),
        output_dir=str(Path(args.output_dir).resolve()),
        model_name=args.model_name,
        max_per_subtask=100,
        seed=42,
        max_new_tokens=args.max_new_tokens,
        batch_size=16,
    )


def build_mcq_prompt(question: str, choices: dict, entries: list) -> str:
    """Build prompt with question, choices (when available), and memory entries."""
    parts = [
        "You are a biology research assistant. Use the memory entries to answer the question.",
        "",
        f"Question: {question}",
    ]
    if choices:
        parts.append("")
        parts.append("Answer choices:")
        for k, v in sorted(choices.items()):
            parts.append(f"  {k}: {v}")
    parts.append("")
    parts.append("Memory entries:")
    for e in sorted(entries, key=lambda x: x.get("rank", 0)):
        parts.append(f"  [{e.get('rank', '?')}] {e.get('text', '')}")
    parts.append("")
    parts.append("Answer with the letter (A/B/C/D) or exact answer text. Wrap in <ANSWER>...</ANSWER>.")
    return "\n".join(parts)


@torch.no_grad()
def run_baseline(
    model,
    tokenizer,
    eval_path: str,
    output_path: Path,
    max_new_tokens: int = 512,
) -> dict:
    """Run baseline on eval file and save outputs; return metrics from harness."""
    examples = load_eval_examples(eval_path)

    def agent_fn(inp: AgentInput) -> str:
        prompt = build_mcq_prompt(
            inp.question,
            inp.choices,
            inp.retrieved_entries,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        full = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return full[len(prompt):].strip()

    metrics = score_agent(agent_fn, eval_path)

    # Also run and save per-example outputs for inspection
    outputs = []
    for ex in examples:
        out = agent_fn(ex)
        outputs.append({
            "example_id": ex.example_id,
            "question": ex.question[:200] + "..." if len(ex.question) > 200 else ex.question,
            "model_output": out,
            "gold_answer": ex.gold_answer,
            "ideal": ex.ideal,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump({"metrics": metrics, "outputs": outputs}, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run zero-shot baseline with MCQ harness (exact match)"
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model ID",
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
        default=512,
    )
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Run on Modal (parallel across subtasks, fast)",
    )
    args = parser.parse_args()

    if args.modal:
        _run_modal(args)
        return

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
        out_path = out_dir / f"baseline_mcq_qwen{model_tag}_{stem}.json"
        print(f"  Running: {in_path.name} -> {out_path.name}")
        m = run_baseline(
            model, tokenizer,
            str(in_path),
            out_path,
            max_new_tokens=args.max_new_tokens,
        )
        all_metrics.append((stem, m))
        print(f"    Accuracy: {m['accuracy']:.1f}% ({m['correct']}/{m['total']})")

    print("\n" + "=" * 60)
    print("Baseline MCQ (exact match) summary")
    print("=" * 60)
    for stem, m in all_metrics:
        print(f"  {stem}: {m['accuracy']:.1f}%")
    total_correct = sum(m["correct"] for _, m in all_metrics)
    total_examples = sum(m["total"] for _, m in all_metrics)
    overall = (total_correct / total_examples * 100) if total_examples else 0
    print(f"  Overall: {overall:.1f}% ({total_correct}/{total_examples})")


if __name__ == "__main__":
    main()
