#!/usr/bin/env python
import argparse
import json
import random
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


def build_prompt(example: dict) -> str:
    """Turn one example into a prompt for zero-shot Qwen. Supports sft_eval schema."""
    question = (example.get("question") or example.get("question_text", "")).strip()
    context = example.get("context")
    if context is None and "retrieved_entries" in example:
        entries = example["retrieved_entries"]
        context = "\n\n".join(e["text"] for e in sorted(entries, key=lambda x: x["rank"]))

    if context:
        prompt = (
            "You are a helpful scientific assistant.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )
    else:
        prompt = (
            "You are a helpful scientific assistant.\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )
    return prompt


@torch.no_grad()
def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,   # greedy: deterministic baseline
        temperature=1.0,
    )
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    # strip prompt prefix
    return full_text[len(prompt):].strip()


def sample_examples(examples, max_n: int, seed: int):
    random.seed(seed)
    if len(examples) <= max_n:
        return examples
    return random.sample(examples, max_n)


def run_baseline_for_file(
    model,
    tokenizer,
    input_path: Path,
    output_path: Path,
    max_n: int,
    seed: int,
):
    print(f"Loading {input_path} ...")
    with input_path.open("r") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of examples in {input_path}, got {type(data)}")

    eval_examples = sample_examples(data, max_n=max_n, seed=seed)
    print(f"  {len(data)} examples in file; using {len(eval_examples)} for baseline (max {max_n}, seed {seed}).")

    results = []
    for idx, ex in enumerate(eval_examples):
        prompt = build_prompt(ex)
        answer = generate_answer(model, tokenizer, prompt)
        results.append(
            {
                "id": ex.get("example_id", ex.get("id", idx)),
                "question": ex.get("question"),
                "question_text": ex.get("question_text"),
                "context": ex.get("context"),
                "model_answer": answer,
                "gold_answer": ex.get("gold_answer") or ex.get("answer"),
                "ideal": ex.get("ideal"),
            }
        )
        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1}/{len(eval_examples)} done")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote baseline outputs to {output_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Run zero-shot Qwen2.5-7B baselines on JSON subtasks.")
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Hugging Face model ID (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="List of JSON files; each is one subtask (e.g. data/sft_eval_DbQA.json).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write baseline JSON outputs into.",
    )
    parser.add_argument(
        "--max-per-subtask",
        type=int,
        default=100,
        help="Maximum number of questions per subtask (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling questions (default: 42).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum new tokens per generation (default: 512).",
    )
    args = parser.parse_args()

    print(f"Loading model {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    output_dir = Path(args.output_dir)
    input_paths = [Path(p) for p in args.inputs]
    model_tag = "32b" if "32" in args.model_name else "7b"

    for in_path in input_paths:
        task_name = in_path.stem  # e.g. sft_eval_DbQA
        out_path = output_dir / f"baseline_qwen2.5-{model_tag}_{task_name}.json"
        run_baseline_for_file(
            model=model,
            tokenizer=tokenizer,
            input_path=in_path,
            output_path=out_path,
            max_n=args.max_per_subtask,
            seed=args.seed,
        )

    print("All baselines completed.")


if __name__ == "__main__":
    main()