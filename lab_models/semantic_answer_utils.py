"""
Semantic answer matching for LAB-Bench when answer choices are generic or empty.

ProtocolQA and CloningScenarios often lack real (A), (B), (C) options in the input;
the actual expected answer is in the HuggingFace "ideal" field. When answer_choices
are empty or generic (e.g. "Option A", "Option B"), we use embedding-based cosine
similarity between the model's answer text and the ideal reference, following
common QA evaluation practices (BERT-style semantic matching).
"""

from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np


def is_generic_answer_choices(answer_choices: Dict[str, str]) -> bool:
    """
    Return True if answer choices are empty or all generic placeholders.

    Generic placeholders: "Option A", "Option B", etc. These indicate that
    parse_labbench_input failed to extract real choice text (e.g. when the
    input has no (A), (B) options or uses a different format).
    """
    if not answer_choices:
        return True
    pattern = re.compile(r"^Option\s+[A-H]$", re.IGNORECASE)
    for v in answer_choices.values():
        if not isinstance(v, str):
            return False
        if not pattern.match(v.strip()):
            return False
    return True


def extract_answer_text_for_similarity(output: str) -> str:
    """
    Extract the answer portion of model output for semantic comparison.

    Prefer <ANSWER>...</ANSWER> tag; fall back to legacy formats.
    """
    output = output.strip()
    if not output:
        return ""

    # <ANSWER>...</ANSWER> block (canonical format; prefer first occurrence at start)
    if "<ANSWER>" in output and "</ANSWER>" in output:
        try:
            m = re.search(r"<ANSWER>\s*(.*?)\s*</ANSWER>", output, re.DOTALL | re.IGNORECASE)
            if m and m.group(1).strip():
                return m.group(1).strip()
        except Exception:
            pass

    # Legacy: <answer>...</answer>
    if "<answer>" in output and "</answer>" in output:
        try:
            txt = output.split("<answer>")[-1].split("</answer>")[0].strip()
            if txt:
                return txt
        except Exception:
            pass

    # Legacy: "Answer: ..." line
    for line in output.split("\n"):
        line = line.strip()
        if line.lower().startswith("answer:"):
            ans = line[7:].strip()
            if ans:
                return ans

    # Legacy: FINAL ANSWER: ...
    if "FINAL ANSWER" in output.upper():
        try:
            idx = output.upper().rfind("FINAL ANSWER")
            rest_raw = output[idx + len("FINAL ANSWER"):].strip()
            rest_raw = re.sub(r"^[:.]\s*", "", rest_raw)
            first_line = rest_raw.split("\n")[0].strip()
            if first_line and not first_line.startswith("```"):
                return first_line
        except Exception:
            pass

    # Fallback: skip curriculum-like boilerplate, take first answer-like line
    _skip = ("figure", "page", "http", "doi:", ".org", ".com", " pm ", "0 pm ")
    for line in output.split("\n"):
        line = line.strip()
        if not line or len(line) > 300:
            continue
        lower = line.lower()
        if any(s in lower for s in _skip):
            continue
        return line
    # Last resort: first short line
    for line in output.split("\n"):
        line = line.strip()
        if line and len(line) < 500:
            return line
    return output[:500].strip()


# Lazy-loaded embedder
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def compute_semantic_similarity(pred: str, ideal: str) -> float:
    """
    Cosine similarity between embeddings of pred and ideal.

    Uses all-MiniLM-L6-v2 (same as LAB-Bench embeddings) for consistency.
    """
    pred = pred.strip() or " "
    ideal = ideal.strip() or " "
    model = _get_embedder()
    embs = model.encode([pred, ideal])
    a, b = embs[0], embs[1]
    sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    return max(-1.0, min(1.0, sim))


def is_correct_semantic(
    pred_text: str,
    ideal: str,
    threshold: float = 0.7,
) -> bool:
    """
    Return True if pred_text is semantically similar to ideal.

    Uses exact containment first (ideal in pred or pred in ideal), then
    embedding cosine similarity with threshold 0.7.
    """
    if not ideal or not pred_text:
        return False
    pred_norm = " ".join(pred_text.strip().split()).lower()
    ideal_norm = ideal.strip()
    ideal_lower = ideal_norm.lower()
    # Exact substring match (ideal appears in pred, or pred equals ideal)
    if ideal_lower in pred_norm or pred_norm.strip() == ideal_lower:
        return True
    # Numbers/fragments (e.g. "406, 538, 1164"): normalize and compare
    pred_digits = "".join(c for c in pred_norm if c.isdigit() or c in ", ")
    ideal_digits = "".join(c for c in ideal_norm if c.isdigit() or c in ", ")
    if ideal_digits and pred_digits and ideal_digits in pred_digits:
        return True
    sim = compute_semantic_similarity(pred_text, ideal)
    return sim >= threshold


TEXT_TASKS = ["LitQA2", "DbQA", "ProtocolQA", "SeqQA", "SuppQA", "CloningScenarios"]


def load_ideal_by_question(dataset_path: str) -> Optional[Dict[str, str]]:
    """
    Load ideal answer text from HuggingFace LAB-Bench, keyed by question stem.

    Returns question_stem -> ideal, or None if HF load fails.
    Supports all text tasks: LitQA2, DbQA, ProtocolQA, SeqQA, SuppQA, CloningScenarios.
    """
    task = None
    path_lower = dataset_path.lower().replace("\\", "/")
    for name in TEXT_TASKS:
        if name.lower() in path_lower:
            task = name
            break
    if not task:
        return None

    try:
        from datasets import load_dataset
        ds = load_dataset("futurehouse/lab-bench", task)
        if isinstance(ds, dict):
            split = list(ds.keys())[0]
            data = ds[split]
        else:
            data = ds
    except Exception:
        return None

    mapping: Dict[str, str] = {}
    for ex in data:
        q = ex.get("question", "")
        ideal = ex.get("ideal", "")
        if q and ideal:
            # Normalize question stem for lookup
            stem = q.strip()
            mapping[stem] = ideal if isinstance(ideal, str) else str(ideal)
    return mapping if mapping else None
