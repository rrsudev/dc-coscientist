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

from evaluator import AgentInput, score_agent_from_outputs, load_eval_examples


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
        temperature=args.temperature,
    )


# Same prompt style as memory_policy_benchmark.ipynb
BASE_SYSTEM_MCQ = (
    "You are answering a multiple-choice biology question. "
    "Return ONLY the single letter of the correct option (A, B, C, D …). "
    "No explanation. No punctuation. Just one letter."
)
MEMORY_SYSTEM_MCQ = (
    "You are answering a multiple-choice biology question. "
    "A memory cheatsheet with potentially relevant facts is provided — use it if helpful. "
    "Return ONLY the single letter of the correct option (A, B, C, D …). "
    "No explanation. No punctuation. Just one letter."
)


def build_mcq_messages(question: str, choices: dict, entries: list) -> tuple[str, str]:
    """Build (system, user) in memory_policy_benchmark style."""
    choice_list = [v for _, v in sorted(choices.items())] if choices else []
    letters = [chr(ord("A") + i) for i in range(len(choice_list))]
    choice_block = "\n".join(f"{L}. {c}" for L, c in zip(letters, choice_list))
    user_content = f"{question.strip()}\n\n{choice_block}\n\nAnswer:" if choice_block else f"{question.strip()}\n\nAnswer:"

    if entries:
        mem_block = "\n".join(
            f"- {e.get('text', '')}" for e in sorted(entries, key=lambda x: x.get("rank", 0))
        )
        user_content = f"[MEMORY CHEATSHEET]\n{mem_block}\n\n[QUESTION]\n{user_content}"
        system = MEMORY_SYSTEM_MCQ
    else:
        system = BASE_SYSTEM_MCQ
    return system, user_content


def build_mcq_plain_prompt(question: str, choices: dict, entries: list) -> str:
    """Plain-text prompt for base models (no chat template). Avoids echo/repetition."""
    system, user = build_mcq_messages(question, choices, entries)
    return f"{system}\n\n{user}"


def _load_combined_subtask(in_path: Path, max_per_subtask: int = 100, seed: int = 42) -> list:
    """Zero-shot: combine train+eval, ignore split. if <100 use all, if >100 sample 100 with seed."""
    import random
    data, seen = [], set()
    stem = in_path.stem
    train_stem = stem.replace("sft_eval", "sft_train") if "sft_eval" in stem else stem
    for name in [train_stem, stem]:
        p = in_path.parent / f"{name}.json" if name != stem else in_path
        if not p.exists():
            continue
        with p.open("r") as f:
            part = json.load(f)
        if not isinstance(part, list):
            continue
        for ex in part:
            eid = ex.get("example_id") or ex.get("id", id(ex))
            if eid not in seen:
                seen.add(eid)
                data.append(ex)
    if len(data) <= max_per_subtask:
        return data
    rng = random.Random(seed)
    return rng.sample(data, max_per_subtask)


def _dicts_to_agent_inputs(data: list) -> list:
    """Convert list of dicts to AgentInput list."""
    out = []
    for ex in data:
        entries = ex.get("retrieved_entries", [])
        choices = ex.get("answer_choices") or {}
        out.append(AgentInput(
            example_id=ex.get("example_id", ""),
            question=ex.get("question_text") or ex.get("question", ""),
            choices=choices,
            retrieved_entries=entries,
            gold_answer=ex.get("gold_answer", "") or "",
            ideal=ex.get("ideal"),
            domain=ex.get("domain", ""),
        ))
    return out


@torch.no_grad()
def run_baseline(
    model,
    tokenizer,
    eval_path: str,
    output_path: Path,
    max_new_tokens: int = 2,
    max_per_subtask: int = 100,
    seed: int = 42,
    model_name: str = "",
    temperature: float = 0.3,
) -> dict:
    """Run baseline: zero-shot, combine train+eval. Save responses before evaluator."""
    in_path = Path(eval_path)
    raw = _load_combined_subtask(in_path, max_per_subtask, seed)
    examples = _dicts_to_agent_inputs(raw)

    use_chat_template = "Instruct" in (model_name or "")

    def agent_fn(inp: AgentInput) -> str:
        if use_chat_template:
            system, user = build_mcq_messages(
                inp.question,
                inp.choices,
                inp.retrieved_entries,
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
            prompt = build_mcq_plain_prompt(
                inp.question,
                inp.choices,
                inp.retrieved_entries,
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

    # 1. Generate all responses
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

    # 2. Store responses JSON for traceability (before evaluator)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    responses_path = output_path.parent / output_path.name.replace("baseline_mcq", "responses_mcq")
    with responses_path.open("w") as f:
        json.dump({"model": model_name, "file_stem": in_path.stem, "responses": responses}, f, indent=2)

    # 3. Run evaluator (extracts <ANSWER>, exact match)
    metrics = score_agent_from_outputs(examples, outputs)

    with output_path.open("w") as f:
        json.dump({"metrics": metrics, "outputs": responses}, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run zero-shot baseline with MCQ harness (exact match)"
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen2.5-7B",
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
        default=2,
        help="Letter-only output (benchmark uses 2)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature (0=greedy, 0.3=light sampling)",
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
            max_per_subtask=100,
            seed=42,
            model_name=args.model_name,
            temperature=args.temperature,
        )
        all_metrics.append((stem, m))
        print(f"    Accuracy: {m['accuracy']:.1f}% ({m['correct']}/{m['total']})")

    print("\n" + "=" * 60)
    print("Baseline MCQ (exact match) summary")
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
