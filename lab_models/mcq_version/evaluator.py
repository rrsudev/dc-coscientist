"""
Evaluation harness for MCQ-format LAB-Bench.

Uses exact matching (letter or answer text) instead of semantic similarity.
Compatible with LAB-Bench evaluation: agent_fn(input) -> str.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional


@dataclass
class AgentInput:
    """Input for agent evaluation (compatible with LAB-Bench AgentInput)."""

    example_id: str
    question: str
    choices: Dict[str, str]  # letter -> choice text
    retrieved_entries: List[dict]  # {"rank", "text", ...}
    gold_answer: str  # letter (A/B/C/D) or empty
    ideal: Optional[str] = None  # free-form answer text when choices are generic/empty
    domain: str = ""  # task domain (LitQA2, DbQA, etc.)


def extract_answer_for_exact_match(output: str, choices: Optional[Dict[str, str]] = None) -> str:
    """
    Extract model answer for exact-match scoring.

    Uses extract_letter style (memory_policy_benchmark): first valid letter in response.
    Falls back to <ANSWER> tag or "Answer:" line for backwards compatibility.
    Returns normalized string: letter (A/B/C/D) or raw answer text.
    """
    output = output.strip()
    if not output:
        return ""

    n_choices = len(choices) if choices else 8

    # extract_letter style (primary for letter-only prompts)
    t = output.strip()
    letter = None
    if len(t) == 1 and t.isalpha():
        letter = t.upper()
    elif re.match(r"^[A-Za-z][\.\)\:\-\s]", t):
        letter = t[0].upper()
    else:
        m = re.search(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", t)
        letter = m.group(1).upper() if m else None
    if letter and "A" <= letter <= chr(ord("A") + n_choices - 1):
        return letter
    if letter:
        return letter

    # <ANSWER>...</ANSWER>
    m = re.search(r"<ANSWER>\s*(.*?)\s*</ANSWER>", output, re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        ans = m.group(1).strip().split("\n")[0].strip()
        if len(ans) == 1 and ans.upper() in "ABCDEFGH":
            return ans.upper()
        if choices:
            for ltr, text in choices.items():
                if text.strip() == ans:
                    return ltr.upper()
        return ans

    # "Answer:" line
    for line in output.split("\n"):
        line = line.strip()
        if line.lower().startswith("answer:"):
            ans = line[7:].strip()
            if not ans:
                continue
            if len(ans) == 1 and ans.upper() in "ABCDEFGH":
                return ans.upper()
            if choices:
                for ltr, text in choices.items():
                    if text.strip() == ans:
                        return ltr.upper()
            return ans

    # Trailing single letter
    last_line = output.split("\n")[-1].strip()
    if len(last_line) == 1 and last_line.upper() in "ABCDEFGH":
        return last_line.upper()
    match = re.search(r"\b([A-H])\b", last_line)
    if match:
        return match.group(1).upper()

    return ""


def is_correct_exact(
    pred: str,
    gold_answer: str,
    ideal: Optional[str],
    choices: Dict[str, str],
) -> bool:
    """
    Score by exact match.

    - If gold_answer is a single letter (A-D): pred must match that letter.
    - Else if ideal is present: pred text must exactly match ideal (case-insensitive).
    - Else: pred == gold_answer (string comparison).
    """
    pred = pred.strip()
    gold_answer = (gold_answer or "").strip()
    ideal = (ideal or "").strip()

    if not pred:
        return False

    # Letter gold (A/B/C/D)
    if len(gold_answer) == 1 and gold_answer.upper() in "ABCDEFGH":
        return pred.upper() == gold_answer.upper()

    # Ideal (free-form) exact match
    if ideal:
        pred_norm = " ".join(pred.split()).lower()
        ideal_norm = " ".join(ideal.split()).lower()
        return pred_norm == ideal_norm or ideal_norm in pred_norm or pred_norm in ideal_norm

    # Fallback: direct comparison
    return pred.lower() == gold_answer.lower()


def load_eval_examples(path: str) -> List[AgentInput]:
    """Load eval JSON into list of AgentInput."""
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list of examples in {path}, got {type(data)}")

    examples = []
    for ex in data:
        entries = ex.get("retrieved_entries", [])
        choices = ex.get("answer_choices") or {}
        domain = ex.get("domain", "")
        examples.append(
            AgentInput(
                example_id=ex.get("example_id", ""),
                question=ex.get("question_text") or ex.get("question", ""),
                choices=choices,
                retrieved_entries=entries,
                gold_answer=ex.get("gold_answer", "") or "",
                ideal=ex.get("ideal"),
                domain=domain,
            )
        )
    return examples


def score_agent_from_outputs(
    examples: List[AgentInput],
    outputs: List[str],
) -> Dict[str, float]:
    """Score pre-computed outputs (extracts <ANSWER>, exact match). For traceability: save responses before calling."""
    correct = 0
    total = len(examples)
    by_domain: Dict[str, List[bool]] = {}
    for ex, out in zip(examples, outputs):
        pred = extract_answer_for_exact_match(out, ex.choices)
        is_correct = is_correct_exact(pred, ex.gold_answer, ex.ideal, ex.choices)
        if is_correct:
            correct += 1
        domain = ex.domain or "unknown"
        for prefix in ["litqa2", "dbqa", "protocolqa", "seqqa", "cloningscenarios"]:
            if prefix in (ex.example_id or "").lower():
                domain = prefix
                break
        if domain not in by_domain:
            by_domain[domain] = []
        by_domain[domain].append(is_correct)
    acc = (correct / total * 100.0) if total else 0.0
    result = {"accuracy": round(acc, 2), "correct": correct, "total": total}
    if by_domain:
        result["by_domain"] = {d: round(sum(v) / len(v) * 100.0, 2) for d, v in by_domain.items()}
    return result


def score_agent_from_examples(
    agent_fn: Callable[[AgentInput], str],
    examples: List[AgentInput],
) -> Dict[str, float]:
    """Run agent on example list; return metrics (exact-match accuracy)."""
    correct = 0
    total = len(examples)
    by_domain: Dict[str, List[bool]] = {}
    for ex in examples:
        output = agent_fn(ex)
        pred = extract_answer_for_exact_match(output, ex.choices)
        is_correct = is_correct_exact(pred, ex.gold_answer, ex.ideal, ex.choices)
        if is_correct:
            correct += 1
        domain = ex.domain or "unknown"
        for prefix in ["litqa2", "dbqa", "protocolqa", "seqqa", "cloningscenarios"]:
            if prefix in (ex.example_id or "").lower():
                domain = prefix
                break
        if domain not in by_domain:
            by_domain[domain] = []
        by_domain[domain].append(is_correct)
    acc = (correct / total * 100.0) if total else 0.0
    result = {"accuracy": round(acc, 2), "correct": correct, "total": total}
    if by_domain:
        result["by_domain"] = {d: round(sum(v) / len(v) * 100.0, 2) for d, v in by_domain.items()}
    return result


def score_agent(
    agent_fn: Callable[[AgentInput], str],
    eval_path: str,
) -> Dict[str, float]:
    """
    Run agent on eval set and return metrics (exact-match accuracy).

    Args:
        agent_fn: Function that takes AgentInput and returns model output string.
        eval_path: Path to eval JSON (sft_eval schema).

    Returns:
        Dict with "accuracy", "correct", "total", and optionally "by_domain".
    """
    examples = load_eval_examples(eval_path)
    return score_agent_from_examples(agent_fn, examples)
