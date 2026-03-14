"""
Supervised Fine-Tuning (SFT) pipeline for memory-augmented LAB-Bench QA.

This module implements the full SFT pipeline following the technical specification:
  - JSON dataset schema with teacher-generated training data
  - Four ablation variants: SFT-Base, SFT-Rationale, SFT-Oracle, SFT-Shuffle
  - Causal language modeling with loss masking (only assistant turn in loss)
  - avg-k measurement at inference time
  - Leakage prevention validation
  - Evaluation with accuracy, avg-k, and selectivity correlation

LAB-Bench Tasks:
  Supported (text-only): LitQA2, DbQA, ProtocolQA, SeqQA, SuppQA, CloningScenarios
  NOT supported (visual): FigQA, TableQA - these require image handling
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from semantic_answer_utils import (
        extract_answer_text_for_similarity,
        is_correct_semantic,
        load_ideal_by_question,
    )
except ImportError:
    extract_answer_text_for_similarity = None
    is_correct_semantic = None
    load_ideal_by_question = None


# ============================================================
# Model Backend Configuration
# ============================================================


class ModelBackend:
    """Model backend selection for inference."""
    API = "api"           # Use API (Kimi Moonshot, OpenAI, etc.)
    LOCAL = "local"       # Use local model via transformers
    MOCK = "mock"         # Use mock responses for testing


def call_model_api(
    prompt: str,
    model_name: str = "moonshot-v1-8k",
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    """
    Call model via API for inference.
    
    Args:
        prompt: Full formatted prompt (system + user + assistant prefix)
        model_name: API model name (moonshot-v1-8k/32k/128k)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
    
    Returns:
        Generated response string
    """
    api_key = os.environ.get("MOONSHOT_API_KEY")
    if not api_key:
        raise ValueError(
            "MOONSHOT_API_KEY environment variable not set.\n"
            "Get your API key from: https://platform.moonshot.cn/\n"
            "Set it with: export MOONSHOT_API_KEY='your-key-here'"
        )
    
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "openai package required for API inference. Install with:\n"
            "  pip install openai"
        )
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.moonshot.cn/v1",
    )
    
    # Parse prompt into system/user/assistant parts
    system_content = ""
    user_content = ""
    
    if "<|system|>" in prompt:
        parts = prompt.split("<|user|>")
        system_content = parts[0].replace("<|system|>", "").strip()
        if len(parts) > 1:
            user_parts = parts[1].split("<|assistant|>")
            user_content = user_parts[0].strip()
    else:
        # Fallback: treat entire prompt as user message
        if "<|assistant|>" in prompt:
            user_content = prompt.split("<|assistant|>")[0].strip()
        else:
            user_content = prompt
    
    messages = []
    if system_content:
        messages.append({"role": "system", "content": system_content})
    messages.append({"role": "user", "content": user_content})
    
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    
    return response.choices[0].message.content


def call_model_local(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
) -> str:
    """
    Call local model for inference.
    """
    device = next(model.parameters()).device
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048 - max_new_tokens,
    ).to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    
    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return generated


# ============================================================
# 1. Data Schema and Types
# ============================================================


class SFTVariant(Enum):
    """Four training variants as specified."""
    BASE = "SFT-Base"
    RATIONALE = "SFT-Rationale"
    ORACLE = "SFT-Oracle"
    SHUFFLE = "SFT-Shuffle"


@dataclass
class RetrievedEntry:
    """A single retrieved memory entry."""
    rank: int
    text: str
    cosine_similarity: float
    entry_id: str


@dataclass
class RetrievalRationale:
    """Per-entry rationale for rationale-augmented variant."""
    entry_rank: int
    used: bool
    reason: str


@dataclass
class TeacherOutput:
    """Teacher model's output for a training example."""
    entries_used: List[int]
    entries_ignored: List[int]
    reasoning: str
    final_answer: str
    is_correct: bool
    retrieval_rationale: Optional[List[RetrievalRationale]] = None


@dataclass
class SFTExample:
    """Complete training example following the JSON schema."""
    example_id: str
    domain: str
    question_text: str
    answer_choices: Dict[str, str]  # Always empty—we use ideal + semantic comparison
    gold_answer: str  # Deprecated; use ideal
    retrieved_entries: List[RetrievedEntry]
    teacher_output: TeacherOutput
    split: str
    ideal: Optional[str] = None  # Required for semantic matching

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SFTExample":
        """Parse a JSON record into an SFTExample."""
        retrieved = [
            RetrievedEntry(
                rank=e["rank"],
                text=e["text"],
                cosine_similarity=e["cosine_similarity"],
                entry_id=e["entry_id"],
            )
            for e in data["retrieved_entries"]
        ]

        teacher_data = data["teacher_output"]
        rationale = None
        if "retrieval_rationale" in teacher_data:
            rationale = [
                RetrievalRationale(
                    entry_rank=r["entry_rank"],
                    used=r["used"],
                    reason=r["reason"],
                )
                for r in teacher_data["retrieval_rationale"]
            ]

        teacher = TeacherOutput(
            entries_used=teacher_data["entries_used"],
            entries_ignored=teacher_data["entries_ignored"],
            reasoning=teacher_data["reasoning"],
            final_answer=teacher_data["final_answer"],
            is_correct=teacher_data["is_correct"],
            retrieval_rationale=rationale,
        )

        return cls(
            example_id=data["example_id"],
            domain=data["domain"],
            question_text=data["question_text"],
            answer_choices=data.get("answer_choices", {}),
            gold_answer=data.get("gold_answer", ""),
            retrieved_entries=retrieved,
            teacher_output=teacher,
            split=data["split"],
            ideal=data.get("ideal"),
        )


# ============================================================
# 2. Configuration
# ============================================================


@dataclass
class SFTConfig:
    """Configuration for SFT training."""

    # Data paths
    train_data_path: str = "data/sft_train.json"
    eval_data_path: str = "data/sft_eval.json"

    # Model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    
    # Backend for inference: "api", "local", or "mock"
    # Note: Training always uses local (requires gradient access)
    #       API backend is used for evaluation/inference only
    inference_backend: str = "local"

    # Training variant
    variant: SFTVariant = SFTVariant.BASE

    # Training hyperparameters
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_seq_length: int = 2048

    # Inference
    temperature: float = 0.0
    max_new_tokens: int = 512

    # Output paths
    output_dir: str = "checkpoints/sft"
    results_path: str = "results/sft_results.json"

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # avg-k measurement
    avg_k_min_overlap_tokens: int = 10

    # Data filtering: if True, only train on examples where teacher was correct
    filter_correct_only: bool = False

    # Eval sampling: if eval has > max_eval_per_subtask examples, subsample with eval_seed
    max_eval_per_subtask: int = 100
    eval_seed: int = 42


# ============================================================
# 3. Leakage Prevention
# ============================================================


def validate_no_leakage(
    train_path: str,
    eval_path: str,
) -> None:
    """
    Validate that training and evaluation sets have no overlapping example_ids.
    
    This MUST be run before any training. Raises an error if overlap is found.
    """
    with open(train_path, "r") as f:
        train_data = json.load(f)
    with open(eval_path, "r") as f:
        eval_data = json.load(f)

    train_ids: Set[str] = {ex["example_id"] for ex in train_data}
    eval_ids: Set[str] = {ex["example_id"] for ex in eval_data}
    
    overlap = train_ids & eval_ids
    
    if overlap:
        raise ValueError(
            f"LEAKAGE DETECTED: {len(overlap)} example_ids appear in both "
            f"train and eval sets. Overlapping IDs: {sorted(overlap)[:10]}..."
        )
    
    print(f"Leakage check passed: {len(train_ids)} train, {len(eval_ids)} eval, 0 overlap")


# ============================================================
# 4. Teacher Prompts
# ============================================================


def build_teacher_prompt_baseline(
    question_text: str,
    answer_choices: Dict[str, str],
    retrieved_entries: List[RetrievedEntry],
) -> Tuple[str, str]:
    """
    Build teacher prompt for baseline SFT variant.
    
    Returns:
        (system_prompt, user_prompt)
    """
    system = (
        "You are an expert biology research assistant helping to answer "
        "multiple choice questions. You have access to a set of memory entries "
        "retrieved from prior experimental knowledge. Use only the entries that "
        "are directly relevant to the question. Ignore entries that introduce "
        "unrelated information."
    )
    
    choices_str = "\n".join(
        f"{k}: {v}" for k, v in sorted(answer_choices.items())
    )
    
    entries_str = "\n".join(
        f"[{e.rank}] {e.text}" for e in sorted(retrieved_entries, key=lambda x: x.rank)
    )
    
    user = f"""Question: {question_text}

Answer choices:
{choices_str}

Retrieved memory entries:
{entries_str}

Reason step by step, then output your final answer wrapped in <ANSWER>...</ANSWER>."""
    
    return system, user


def build_teacher_prompt_rationale(
    question_text: str,
    answer_choices: Dict[str, str],
    retrieved_entries: List[RetrievedEntry],
) -> Tuple[str, str]:
    """
    Build teacher prompt for rationale-augmented SFT variant.
    
    Returns:
        (system_prompt, user_prompt)
    """
    system, base_user = build_teacher_prompt_baseline(
        question_text, answer_choices, retrieved_entries
    )
    
    rationale_instruction = """
Before reasoning, for each memory entry write one sentence explaining whether it is relevant to this question and why. Format as:
Entry [1]: <relevant/not relevant> — <one sentence reason>
Entry [2]: <relevant/not relevant> — <one sentence reason>
Entry [3]: <relevant/not relevant> — <one sentence reason>

Then reason step by step and output your final answer wrapped in <ANSWER>...</ANSWER>."""
    
    user = base_user.rsplit("\n", 1)[0] + rationale_instruction
    
    return system, user


# ============================================================
# 5. Student Training Format
# ============================================================


SYSTEM_PROMPT = """You are a biology research assistant. Given a question and retrieved memory entries, use only relevant entries to answer."""


def format_student_input(
    example: SFTExample,
    variant: SFTVariant,
    shuffle_seed: Optional[int] = None,
) -> Tuple[str, str, str]:
    """
    Format example into (system, user, assistant) turns for student training.
    
    Returns:
        (system_turn, user_turn, assistant_turn)
    """
    question = example.question_text
    entries = example.retrieved_entries
    teacher = example.teacher_output
    
    # Handle variant-specific entry selection/shuffling
    if variant == SFTVariant.ORACLE:
        # Filter to only teacher-selected entries, then RENUMBER sequentially.
        # Design decision: At training time, the student sees entries numbered [1], [2], etc.
        # (consecutively), even though at inference time it will see [1], [2], [3].
        # This creates a known inconsistency but allows cleaner training signal.
        # The alternative (keeping original [1], [3] with gap) was rejected because
        # it introduces confusing formatting during training.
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
        # Shuffle entry order and renumber sequentially.
        # This controls for the possibility that avg-k reduction is an artifact
        # of the model learning to ignore lower-ranked entries rather than
        # genuinely selecting for relevance.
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
    
    # No answer choices—we use ideal + semantic comparison
    entries_str = "\n".join(
        f"[{e.rank}] {e.text}" for e in sorted(entries, key=lambda x: x.rank)
    )

    system = SYSTEM_PROMPT

    user = f"""Question: {question}

Memory entries:
{entries_str}"""

    answer_target = example.ideal or example.gold_answer

    # Build assistant turn based on variant (use <ANSWER> tag)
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


def format_as_chat(
    system: str,
    user: str,
    assistant: str,
) -> str:
    """
    Format turns into a chat-style training string.
    """
    return f"""<|system|>
{system}

<|user|>
{user}

<|assistant|>
{assistant}"""


# ============================================================
# 6. Dataset Classes
# ============================================================


class SFTDataset(Dataset):
    """Dataset for SFT training with proper loss masking."""
    
    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        config: SFTConfig,
        filter_correct_only: bool = True,
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.max_length = config.max_seq_length
        
        with open(data_path, "r") as f:
            raw_data = json.load(f)
        
        self.examples: List[SFTExample] = []
        for record in raw_data:
            ex = SFTExample.from_dict(record)
            if filter_correct_only and not ex.teacher_output.is_correct:
                continue
            self.examples.append(ex)
        
        print(f"Loaded {len(self.examples)} examples from {data_path}")
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        
        shuffle_seed = idx if self.config.variant == SFTVariant.SHUFFLE else None
        system, user, assistant = format_student_input(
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
            if input_ids_list[i:i + len(assistant_tokens)] == assistant_tokens:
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


class SFTDataCollator:
    """Data collator for SFT that preserves labels."""
    
    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        batch = {
            key: torch.stack([f[key] for f in features])
            for key in features[0].keys()
        }
        return batch


# ============================================================
# 7. avg-k Measurement
# ============================================================


def tokenize_simple(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer for substring matching."""
    return re.findall(r'\w+', text.lower())


def compute_k_used(
    model_output: str,
    retrieved_entries: List[RetrievedEntry],
    min_overlap_tokens: int = 10,
) -> int:
    """
    Count how many distinct entries are referenced in the model output.
    
    Uses:
      1. Regex matching for [1], [2], [3] references
      2. Fallback: verbatim substring overlap (>min_overlap_tokens)
    """
    referenced: Set[int] = set()
    
    bracket_pattern = re.compile(r'\[(\d+)\]')
    matches = bracket_pattern.findall(model_output)
    for m in matches:
        rank = int(m)
        if 1 <= rank <= len(retrieved_entries):
            referenced.add(rank)
    
    output_tokens = set(tokenize_simple(model_output))
    
    for entry in retrieved_entries:
        if entry.rank in referenced:
            continue
        
        entry_tokens = tokenize_simple(entry.text)
        overlap_count = 0
        for tok in entry_tokens:
            if tok in output_tokens:
                overlap_count += 1
        
        if overlap_count >= min_overlap_tokens:
            referenced.add(entry.rank)
    
    return len(referenced)


def compute_avg_k(
    model_outputs: List[str],
    examples: List[SFTExample],
    min_overlap_tokens: int = 10,
) -> float:
    """Compute avg-k across all examples."""
    if not model_outputs:
        return 0.0
    
    k_used_values = []
    for output, example in zip(model_outputs, examples):
        k = compute_k_used(output, example.retrieved_entries, min_overlap_tokens)
        k_used_values.append(k)
    
    return float(np.mean(k_used_values))


def compute_per_example_k_used(
    model_outputs: List[str],
    examples: List[SFTExample],
    min_overlap_tokens: int = 10,
) -> List[int]:
    """Return k_used for each example."""
    return [
        compute_k_used(output, ex.retrieved_entries, min_overlap_tokens)
        for output, ex in zip(model_outputs, examples)
    ]


# ============================================================
# 8. Evaluation
# ============================================================


def extract_answer(
    output: str,
    answer_choices: Optional[Dict[str, str]] = None,
) -> str:
    """
    Extract final answer from model output.

    Prefers <ANSWER>...</ANSWER> tag; falls back to "Answer:" line.
    If answer_choices is provided and model outputs full text, maps to letter.
    """
    output_stripped = output.strip()
    # <ANSWER>...</ANSWER> (canonical)
    m = re.search(r"<ANSWER>\s*(.*?)\s*</ANSWER>", output_stripped, re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        ans = m.group(1).strip()
        if len(ans) == 1 and ans.upper() in "ABCDEFGH":
            return ans.upper()
        if answer_choices:
            for letter, text in answer_choices.items():
                if text.strip() == ans.strip():
                    return letter.upper()
        return ans
    # Legacy: "Answer:" line
    lines = output_stripped.split("\n")
    for line in reversed(lines):
        line = line.strip()
        if line.lower().startswith("answer:"):
            ans = line[7:].strip()
            if not ans:
                continue
            if len(ans) == 1 and ans.upper() in "ABCDEFGH":
                return ans.upper()
            if answer_choices:
                for letter, text in answer_choices.items():
                    if text.strip() == ans.strip():
                        return letter.upper()
            if len(ans) <= 2 and ans[0].upper() in "ABCDEFGH":
                return ans[0].upper()
        if len(line) == 1 and line.upper() in "ABCDEFGH":
            return line.upper()
        match = re.search(r"\b([A-H])\b", line)
        if match:
            return match.group(1).upper()
    return ""


@dataclass
class SelectivityResult:
    """Result of selectivity correlation analysis with validity checks."""
    correlation: float
    p_value: float
    n_samples: int
    is_valid: bool
    validity_note: str


MIN_SELECTIVITY_SAMPLES = 20


def compute_selectivity_correlation(
    examples: List[SFTExample],
    model_outputs: List[str],
    correct: List[bool],
    min_overlap_tokens: int = 10,
) -> SelectivityResult:
    """
    Compute Spearman correlation between cosine similarity of dropped entries
    and whether the model got the question right.
    
    A positive correlation suggests the model drops genuinely irrelevant entries.
    
    Returns:
        SelectivityResult with correlation, p-value, sample size, and validity info.
        
    Validity checks:
        - Minimum 20 samples required for interpretable correlation
        - p-value must be < 0.05 for statistical significance
    """
    dropped_similarities: List[float] = []
    correctness: List[int] = []
    
    for ex, output, is_correct in zip(examples, model_outputs, correct):
        k_used_indices = set()
        
        bracket_pattern = re.compile(r'\[(\d+)\]')
        matches = bracket_pattern.findall(output)
        for m in matches:
            rank = int(m)
            if 1 <= rank <= len(ex.retrieved_entries):
                k_used_indices.add(rank)
        
        output_tokens = set(tokenize_simple(output))
        for entry in ex.retrieved_entries:
            if entry.rank in k_used_indices:
                continue
            entry_tokens = tokenize_simple(entry.text)
            overlap = sum(1 for t in entry_tokens if t in output_tokens)
            if overlap >= min_overlap_tokens:
                k_used_indices.add(entry.rank)
        
        dropped_entries = [e for e in ex.retrieved_entries if e.rank not in k_used_indices]
        
        if dropped_entries:
            avg_dropped_sim = np.mean([e.cosine_similarity for e in dropped_entries])
            dropped_similarities.append(avg_dropped_sim)
            correctness.append(1 if is_correct else 0)
    
    n = len(dropped_similarities)
    
    if n < 3:
        return SelectivityResult(
            correlation=0.0,
            p_value=1.0,
            n_samples=n,
            is_valid=False,
            validity_note=f"Insufficient samples (n={n}, need >=3 for computation)",
        )
    
    corr, p_value = spearmanr(dropped_similarities, correctness)
    corr = float(corr) if not np.isnan(corr) else 0.0
    p_value = float(p_value) if not np.isnan(p_value) else 1.0
    
    if n < MIN_SELECTIVITY_SAMPLES:
        return SelectivityResult(
            correlation=corr,
            p_value=p_value,
            n_samples=n,
            is_valid=False,
            validity_note=f"Sample size too small for stable estimate (n={n}, recommend >={MIN_SELECTIVITY_SAMPLES})",
        )
    
    if p_value >= 0.05:
        return SelectivityResult(
            correlation=corr,
            p_value=p_value,
            n_samples=n,
            is_valid=False,
            validity_note=f"Not statistically significant (p={p_value:.3f}, need <0.05)",
        )
    
    return SelectivityResult(
        correlation=corr,
        p_value=p_value,
        n_samples=n,
        is_valid=True,
        validity_note="Valid",
    )


@dataclass
class EvalMetrics:
    """Evaluation metrics per domain."""
    domain: str
    variant: str
    accuracy: float
    avg_k: float
    selectivity: SelectivityResult
    n_examples: int


def evaluate_model(
    model: Optional[PreTrainedModel],
    tokenizer: Optional[PreTrainedTokenizer],
    examples: List[SFTExample],
    config: SFTConfig,
    variant: SFTVariant,
) -> Dict[str, EvalMetrics]:
    """
    Evaluate model on examples, returning metrics per domain.
    
    Supports both local and API backends based on config.inference_backend:
    - "local": Uses provided model and tokenizer
    - "api": Uses Kimi Moonshot API (model/tokenizer can be None)
    - "mock": Returns mock responses for testing
    """
    backend = getattr(config, 'inference_backend', 'local')
    
    if backend == ModelBackend.LOCAL:
        if model is None or tokenizer is None:
            raise ValueError("Local backend requires model and tokenizer")
        model.eval()

    by_domain: Dict[str, List[Tuple[SFTExample, str]]] = {}

    for example in examples:
        shuffle_seed = None
        system, user, _ = format_student_input(example, variant, shuffle_seed)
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
                max_tokens=config.max_new_tokens,
            )
        elif backend == ModelBackend.MOCK:
            generated = _mock_inference_response(example.ideal or example.gold_answer)
        else:
            generated = call_model_local(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                temperature=config.temperature,
                max_new_tokens=config.max_new_tokens,
            )

        if example.domain not in by_domain:
            by_domain[example.domain] = []
        by_domain[example.domain].append((example, generated))


    results: Dict[str, EvalMetrics] = {}

    for domain, pairs in by_domain.items():
        domain_examples = [p[0] for p in pairs]
        domain_outputs = [p[1] for p in pairs]

        correct_list = []
        for ex, out in pairs:
            # Always use ideal + semantic comparison
            if ex.ideal and is_correct_semantic and extract_answer_text_for_similarity:
                pred_text = extract_answer_text_for_similarity(out)
                correct_list.append(is_correct_semantic(pred_text, ex.ideal))
            else:
                # Fallback for legacy data without ideal
                pred = extract_answer(out, ex.answer_choices)
                ga = ex.gold_answer.strip()
                gold_letter = ""
                if len(ga) == 1 and ga.upper() in "ABCDEFGH" and ga.upper() in ex.answer_choices:
                    gold_letter = ga.upper()
                else:
                    for letter, text in ex.answer_choices.items():
                        if text.strip() == ga:
                            gold_letter = letter.upper()
                            break
                correct_list.append(pred == gold_letter)

        accuracy = np.mean(correct_list) * 100.0
        avg_k = compute_avg_k(
            domain_outputs, domain_examples, config.avg_k_min_overlap_tokens
        )
        selectivity = compute_selectivity_correlation(
            domain_examples, domain_outputs, correct_list, config.avg_k_min_overlap_tokens
        )

        results[domain] = EvalMetrics(
            domain=domain,
            variant=variant.value,
            accuracy=accuracy,
            avg_k=avg_k,
            selectivity=selectivity,
            n_examples=len(pairs),
        )

    return results


def _mock_inference_response(answer_target: str) -> str:
    """Generate mock inference response for testing."""
    return f"""Based on the memory entries provided, I can determine the answer.

Entry [1] is relevant and provides key information.
Entry [2] is not directly applicable.
Entry [3] supports the conclusion.

<ANSWER>
{answer_target}
</ANSWER>"""


# ============================================================
# 9. Training
# ============================================================


def train_sft(config: SFTConfig) -> Dict[str, Any]:
    """
    Run full SFT training pipeline.
    
    Steps:
      1. Validate no leakage
      2. Load tokenizer and model
      3. Prepare datasets
      4. Train
      5. Evaluate
      6. Save results
    """
    print(f"Starting SFT training: variant={config.variant.value}")
    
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
    # Gradient checkpointing trades compute for memory (~30-50% VRAM savings)
    if torch.cuda.is_available():
        model.gradient_checkpointing_enable()

    print("Step 3: Preparing datasets...")
    train_dataset = SFTDataset(config.train_data_path, tokenizer, config, filter_correct_only=config.filter_correct_only)
    eval_dataset = SFTDataset(config.eval_data_path, tokenizer, config, filter_correct_only=False)
    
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
        eval_strategy="no",  # Skip eval during training to avoid OOM (eval runs at end via evaluate_model)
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
    
    print("Step 5: Evaluating...")
    with open(config.eval_data_path, "r") as f:
        eval_raw = json.load(f)
    eval_examples = [SFTExample.from_dict(r) for r in eval_raw]
    if len(eval_examples) > config.max_eval_per_subtask:
        rng = random.Random(config.eval_seed)
        eval_examples = rng.sample(eval_examples, config.max_eval_per_subtask)
        print(f"  Subsampled eval to {config.max_eval_per_subtask} (seed={config.eval_seed})")
    
    metrics_by_domain = evaluate_model(
        model, tokenizer, eval_examples, config, config.variant
    )
    
    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS: {config.variant.value}")
    print("=" * 60)
    
    for domain, metrics in metrics_by_domain.items():
        print(f"\n{domain}:")
        print(f"  Accuracy:     {metrics.accuracy:.1f}%")
        print(f"  avg-k:        {metrics.avg_k:.2f}")
        sel = metrics.selectivity
        if sel.is_valid:
            print(f"  Selectivity:  {sel.correlation:.3f} (p={sel.p_value:.3f}, n={sel.n_samples})")
        else:
            print(f"  Selectivity:  {sel.correlation:.3f}* ({sel.validity_note})")
        print(f"  N examples:   {metrics.n_examples}")
    
    results = {
        "variant": config.variant.value,
        "config": {
            "model_name": config.model_name,
            "batch_size": config.batch_size,
            "num_epochs": config.num_epochs,
            "learning_rate": config.learning_rate,
        },
        "metrics": {
            domain: {
                "accuracy": m.accuracy,
                "avg_k": m.avg_k,
                "selectivity": {
                    "correlation": m.selectivity.correlation,
                    "p_value": m.selectivity.p_value,
                    "n_samples": m.selectivity.n_samples,
                    "is_valid": m.selectivity.is_valid,
                    "note": m.selectivity.validity_note,
                },
                "n_examples": m.n_examples,
            }
            for domain, m in metrics_by_domain.items()
        },
    }
    
    os.makedirs(os.path.dirname(config.results_path), exist_ok=True)
    with open(config.results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {config.results_path}")
    
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    print(f"Model saved to {config.output_dir}")
    
    return results


def train_sft_modal(config: SFTConfig) -> Dict[str, Any]:
    """
    Run SFT training on Modal GPU (remote).

    Use this when local machine lacks GPU/RAM. Training runs on Modal A10G.
    Checkpoint is saved to Modal volume. Download with:
      cd lab_models && modal volume get sft-training-output /output/checkpoints_<variant> ./local_checkpoints

    Args:
        config: SFTConfig for training

    Returns:
        Results dict with metrics
    """
    try:
        import modal
    except ImportError:
        raise ImportError("Modal not installed. Install with: pip install modal") from None

    # Resolve paths and read file contents
    train_path = Path(config.train_data_path).resolve()
    eval_path = Path(config.eval_data_path).resolve()
    if not train_path.exists():
        raise FileNotFoundError(f"Train data not found: {train_path}")
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval data not found: {eval_path}")

    with open(train_path) as f:
        train_data = f.read()
    with open(eval_path) as f:
        eval_data = f.read()

    # Use output_dir basename + model slug so each run gets its own checkpoint/results (e.g. sft_vmg_SeqQA_qwen2.5-7b)
    base_name = Path(config.output_dir).name or f"checkpoints_{config.variant.value.lower().replace('-', '_').replace('sft_', '')}"
    model_slug = config.model_name.split("/")[-1].lower().replace(" ", "-")
    output_subdir = f"{base_name}_{model_slug}"

    config_dict = {
        "model_name": config.model_name,
        "variant": config.variant.value,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "num_epochs": config.num_epochs,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_ratio": config.warmup_ratio,
        "max_seq_length": config.max_seq_length,
        "filter_correct_only": config.filter_correct_only,
    }

    print(f"Running SFT training on Modal (variant={config.variant.value})")
    print(f"  Train: {train_path}")
    print(f"  Eval:  {eval_path}")
    print(f"  Checkpoint will be in Modal volume: /output/{output_subdir}")
    print()

    run_fn = modal.Function.from_name("sft-qwen-pipeline", "run_sft_training")
    results = run_fn.remote(
        config_dict=config_dict,
        train_data=train_data,
        eval_data=eval_data,
        output_subdir=output_subdir,
    )

    print("\nTraining complete. To download checkpoint:")
    print(f"  modal volume get sft-training-output /{output_subdir} ./checkpoints/{output_subdir}")

    return results


# ============================================================
# 10. Run All Ablations
# ============================================================


def _oracle_paths_from_natural(train_natural: str, eval_natural: str) -> Tuple[str, str]:
    """Derive oracle data paths from natural paths (replace natural -> oracle)."""
    train_oracle = train_natural.replace("_natural.", "_oracle.").replace("natural.json", "oracle.json")
    eval_oracle = eval_natural.replace("_natural.", "_oracle.").replace("natural.json", "oracle.json")
    return train_oracle, eval_oracle


def run_all_ablations(
    base_config: SFTConfig,
    train_fn: str = "local",
    train_data_oracle: Optional[str] = None,
    eval_data_oracle: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Run all four ablation variants and compare results.

    Args:
        base_config: Config with train/eval paths (natural track for non-oracle).
        train_fn: "local" (train_sft) or "modal" (train_sft_modal).
        train_data_oracle: Oracle track train path. If None, derived from base_config.
        eval_data_oracle: Oracle track eval path. If None, derived from base_config.
    """
    derived_train, derived_eval = _oracle_paths_from_natural(
        base_config.train_data_path, base_config.eval_data_path
    )
    train_oracle = train_data_oracle or derived_train
    eval_oracle = eval_data_oracle or derived_eval

    use_modal = train_fn == "modal"
    _train = train_sft_modal if use_modal else train_sft
    if use_modal:
        try:
            import modal
        except ImportError:
            raise ImportError("Modal not installed. Install with: pip install modal")

    all_results = {}

    for variant in SFTVariant:
        print(f"\n{'=' * 70}")
        print(f"RUNNING ABLATION: {variant.value} {'(Modal)' if use_modal else '(local)'}")
        print(f"{'=' * 70}\n")

        train_path = base_config.train_data_path
        eval_path = base_config.eval_data_path
        if variant == SFTVariant.ORACLE:
            train_path = train_oracle
            eval_path = eval_oracle
            print(f"  Using oracle track: {train_path}")

        variant_config = SFTConfig(
            train_data_path=train_path,
            eval_data_path=eval_path,
            model_name=base_config.model_name,
            variant=variant,
            batch_size=base_config.batch_size,
            gradient_accumulation_steps=base_config.gradient_accumulation_steps,
            num_epochs=base_config.num_epochs,
            learning_rate=base_config.learning_rate,
            weight_decay=base_config.weight_decay,
            warmup_ratio=base_config.warmup_ratio,
            max_seq_length=base_config.max_seq_length,
            temperature=base_config.temperature,
            max_new_tokens=base_config.max_new_tokens,
            output_dir=f"{base_config.output_dir}_{variant.value.lower().replace('-', '_')}",
            results_path=f"results/sft_{variant.value.lower().replace('-', '_')}.json",
            device=base_config.device,
            avg_k_min_overlap_tokens=base_config.avg_k_min_overlap_tokens,
            filter_correct_only=base_config.filter_correct_only,
        )

        results = _train(variant_config)
        all_results[variant.value] = results

    print_ablation_comparison(all_results)
    return all_results


def print_ablation_comparison(all_results: Dict[str, Dict[str, Any]]) -> None:
    """Print comparison table across all ablations."""
    print("\n" + "=" * 80)
    print("ABLATION COMPARISON SUMMARY")
    print("=" * 80)
    
    domains = set()
    for results in all_results.values():
        domains.update(results.get("metrics", {}).keys())
    
    for domain in sorted(domains):
        print(f"\n{domain}:")
        print(f"{'Variant':<15} {'Accuracy':>10} {'avg-k':>8} {'Selectivity':>15} {'Valid?':>8}")
        print("-" * 60)
        
        for variant_name, results in sorted(all_results.items()):
            metrics = results.get("metrics", {}).get(domain, {})
            acc = metrics.get("accuracy", 0.0)
            avg_k = metrics.get("avg_k", 0.0)
            sel_data = metrics.get("selectivity", {})
            if isinstance(sel_data, dict):
                sel_corr = sel_data.get("correlation", 0.0)
                sel_valid = "Yes" if sel_data.get("is_valid", False) else "No*"
            else:
                sel_corr = sel_data if isinstance(sel_data, (int, float)) else 0.0
                sel_valid = "?"
            print(f"{variant_name:<15} {acc:>9.1f}% {avg_k:>8.2f} {sel_corr:>15.3f} {sel_valid:>8}")


# ============================================================
# 11. API-Only Evaluation
# ============================================================


def evaluate_with_api(
    eval_data_path: str,
    model_name: str = "moonshot-v1-8k",
    variant: SFTVariant = SFTVariant.BASE,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
) -> Dict[str, EvalMetrics]:
    """
    Evaluate using API only (no local model loading required).
    
    This is useful when teacher and student are the same API model.
    
    Args:
        eval_data_path: Path to evaluation JSON data
        model_name: API model name (moonshot-v1-8k/32k/128k)
        variant: SFT variant for formatting
        temperature: Sampling temperature
        max_new_tokens: Maximum tokens to generate
    
    Returns:
        Metrics per domain
    """
    print(f"Evaluating with API: {model_name}")
    
    with open(eval_data_path, "r") as f:
        eval_raw = json.load(f)
    eval_examples = [SFTExample.from_dict(r) for r in eval_raw]
    
    config = SFTConfig(
        model_name=model_name,
        inference_backend=ModelBackend.API,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    
    metrics = evaluate_model(
        model=None,
        tokenizer=None,
        examples=eval_examples,
        config=config,
        variant=variant,
    )
    
    print("\n" + "=" * 60)
    print(f"API EVALUATION RESULTS: {model_name}")
    print("=" * 60)
    
    for domain, m in metrics.items():
        print(f"\n{domain}:")
        print(f"  Accuracy:     {m.accuracy:.1f}%")
        print(f"  avg-k:        {m.avg_k:.2f}")
        sel = m.selectivity
        if sel.is_valid:
            print(f"  Selectivity:  {sel.correlation:.3f} (p={sel.p_value:.3f}, n={sel.n_samples})")
        else:
            print(f"  Selectivity:  {sel.correlation:.3f}* ({sel.validity_note})")
        print(f"  N examples:   {m.n_examples}")
    
    return metrics


# ============================================================
# 12. DC-Bank + SFT-Policy Inference
# ============================================================


def run_dc_bank_sft_policy_inference(
    sft_model_path: str,
    dc_memory_bank_path: str,
    eval_data_path: str,
    config: SFTConfig,
) -> Dict[str, EvalMetrics]:
    """
    Run inference using DC-constructed memory bank with SFT-trained policy.
    
    This is the most theoretically interesting condition:
    - Memory bank is constructed by Dynamic Cheatsheet (DC)
    - Retrieval/answer policy is the SFT-trained model
    
    This requires no additional training - just swapping in the DC memory bank
    at inference time while using the SFT model.
    
    Args:
        sft_model_path: Path to trained SFT model checkpoint
        dc_memory_bank_path: Path to DC-constructed memory bank (CSV or JSON)
        eval_data_path: Path to evaluation data JSON
        config: SFT configuration (for inference settings)
    
    Returns:
        Metrics per domain
    """
    print(f"Loading SFT model from {sft_model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        sft_model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    print(f"Loading DC memory bank from {dc_memory_bank_path}...")
    from labbench_litqa2_components import LitQA2EmbeddingMemory
    dc_memory_bank = LitQA2EmbeddingMemory.from_csv(dc_memory_bank_path)
    
    print(f"Loading eval data from {eval_data_path}...")
    with open(eval_data_path, "r") as f:
        eval_raw = json.load(f)
    
    eval_examples: List[SFTExample] = []
    for record in eval_raw:
        ex = SFTExample.from_dict(record)
        
        original_input = ex.question_text
        dc_retrieved_texts = dc_memory_bank.retrieve_top_k(original_input, k=3)
        
        query_emb = dc_memory_bank.get_embedding(original_input)
        new_entries = []
        for rank, text in enumerate(dc_retrieved_texts, start=1):
            entry_idx = dc_memory_bank.text_to_idx.get(text)
            if entry_idx is not None:
                entry_emb = dc_memory_bank.embeddings[entry_idx]
                cos_sim = float(np.dot(query_emb, entry_emb) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(entry_emb) + 1e-8
                ))
                entry_id = f"dc_mem_{entry_idx:04d}"
            else:
                cos_sim = 0.0
                entry_id = f"dc_mem_unk_{rank}"
            
            new_entries.append(RetrievedEntry(
                rank=rank,
                text=text,
                cosine_similarity=cos_sim,
                entry_id=entry_id,
            ))
        
        ex.retrieved_entries = new_entries
        eval_examples.append(ex)
    
    print(f"Running inference on {len(eval_examples)} examples with DC-Bank + SFT-Policy...")
    
    metrics = evaluate_model(
        model, tokenizer, eval_examples, config, SFTVariant.BASE
    )
    
    print("\n" + "=" * 60)
    print("DC-BANK + SFT-POLICY INFERENCE RESULTS")
    print("=" * 60)
    
    for domain, m in metrics.items():
        print(f"\n{domain}:")
        print(f"  Accuracy:     {m.accuracy:.1f}%")
        print(f"  avg-k:        {m.avg_k:.2f}")
        sel = m.selectivity
        if sel.is_valid:
            print(f"  Selectivity:  {sel.correlation:.3f} (p={sel.p_value:.3f}, n={sel.n_samples})")
        else:
            print(f"  Selectivity:  {sel.correlation:.3f}* ({sel.validity_note})")
        print(f"  N examples:   {m.n_examples}")
    
    return metrics


# ============================================================
# CLI Entry Point
# ============================================================


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="SFT training for memory-augmented LAB-Bench QA"
    )
    parser.add_argument(
        "--train_data", type=str, default="data/sft_train.json",
        help="Path to training JSON data"
    )
    parser.add_argument(
        "--eval_data", type=str, default="data/sft_eval.json",
        help="Path to evaluation JSON data"
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name (local: HF path, API: moonshot-v1-8k/32k/128k)"
    )
    parser.add_argument(
        "--inference_backend", type=str, default="local",
        choices=["api", "local", "mock"],
        help="Backend for inference: 'api' (Kimi Moonshot), 'local' (transformers), 'mock' (testing)"
    )
    parser.add_argument(
        "--variant", type=str, default="base",
        choices=["base", "rationale", "oracle", "shuffle", "all"],
        help="Training variant to run"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Per-device batch size"
    )
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--output_dir", type=str, default="checkpoints/sft",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--modal", action="store_true",
        help="Run training on Modal GPU (requires: modal deploy modal_inference.py)"
    )
    parser.add_argument(
        "--validate_only", action="store_true",
        help="Only run leakage validation, no training"
    )
    parser.add_argument(
        "--dc_bank_inference", action="store_true",
        help="Run DC-Bank + SFT-Policy inference (no training)"
    )
    parser.add_argument(
        "--api_eval", action="store_true",
        help="Run evaluation using API only (no local model)"
    )
    parser.add_argument(
        "--sft_checkpoint", type=str, default=None,
        help="Path to trained SFT checkpoint (for --dc_bank_inference)"
    )
    parser.add_argument(
        "--dc_memory_bank", type=str, default="embeddings/dc_memory_bank.csv",
        help="Path to DC-constructed memory bank CSV (for --dc_bank_inference)"
    )
    parser.add_argument(
        "--filter_correct_only", action="store_true",
        help="Only train on examples where teacher was correct (default: train on all)"
    )
    
    args = parser.parse_args()
    
    if args.validate_only:
        validate_no_leakage(args.train_data, args.eval_data)
        print("Validation passed.")
        sys.exit(0)
    
    if args.api_eval:
        variant_map = {
            "base": SFTVariant.BASE,
            "rationale": SFTVariant.RATIONALE,
            "oracle": SFTVariant.ORACLE,
            "shuffle": SFTVariant.SHUFFLE,
        }
        evaluate_with_api(
            eval_data_path=args.eval_data,
            model_name=args.model,
            variant=variant_map.get(args.variant, SFTVariant.BASE),
            temperature=0.0,
            max_new_tokens=512,
        )
        sys.exit(0)
    
    if args.dc_bank_inference:
        if not args.sft_checkpoint:
            parser.error("--dc_bank_inference requires --sft_checkpoint")

        inference_config = SFTConfig(
            eval_data_path=args.eval_data,
            inference_backend=args.inference_backend,
            temperature=0.0,
            max_new_tokens=512,
        )
        run_dc_bank_sft_policy_inference(
            sft_model_path=args.sft_checkpoint,
            dc_memory_bank_path=args.dc_memory_bank,
            eval_data_path=args.eval_data,
            config=inference_config,
        )
        sys.exit(0)
    
    base_config = SFTConfig(
        train_data_path=args.train_data,
        eval_data_path=args.eval_data,
        model_name=args.model,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        output_dir=args.output_dir,
        filter_correct_only=args.filter_correct_only,
    )

    train_fn = "modal" if args.modal else "local"
    if args.modal:
        print("Training will run on Modal GPU. Ensure: modal deploy modal_inference.py")
        print()

    if args.variant == "all":
        run_all_ablations(base_config, train_fn=train_fn)
    else:
        variant_map = {
            "base": SFTVariant.BASE,
            "rationale": SFTVariant.RATIONALE,
            "oracle": SFTVariant.ORACLE,
            "shuffle": SFTVariant.SHUFFLE,
        }
        base_config.variant = variant_map[args.variant]
        if args.modal:
            train_sft_modal(base_config)
        else:
            train_sft(base_config)
