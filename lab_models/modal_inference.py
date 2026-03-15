"""
Modal integration for SFT pipeline with Qwen models.

Models:
    - Teacher: Qwen/Qwen2.5-32B-Instruct (for data generation)
    - Student: Qwen/Qwen2.5-7B-Instruct (for training/inference)

LAB-Bench Tasks:
    Supported (text-only): LitQA2, DbQA, ProtocolQA, SeqQA, SuppQA, CloningScenarios
    NOT supported (visual): FigQA, TableQA

Setup:
    1. pip install modal
    2. modal setup (authenticate)
    3. (Optional) Set HF_TOKEN in .env for faster downloads

Usage:
    # Test setup
    modal run modal_inference.py::main

    # Generate teacher data
    modal run modal_inference.py::generate_teacher_data --num-examples 10

    # Run student inference
    modal run modal_inference.py::run_student_inference

    # Zero-shot baseline (Qwen2.5-7B base, A10G GPU)
    modal run lab_models/modal_inference.py::run_baseline_modal
"""

import modal
from pathlib import Path

# =============================================================================
# Modal App Configuration
# =============================================================================

app = modal.App("sft-qwen-pipeline")

# Container image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.40.0",
        "accelerate",
        "scipy",
        "numpy",
        "tqdm",
        "datasets",
        "huggingface_hub",
        "sentencepiece",
        "protobuf",
        "sentence-transformers",
    )
    # Flash attention for faster inference (optional)
    .run_commands("pip install flash-attn --no-build-isolation || true")
)

# Volume for caching model weights (persists between runs)
model_cache = modal.Volume.from_name("qwen-model-cache", create_if_missing=True)
# Volume for SFT training checkpoints (persists between runs)
training_output = modal.Volume.from_name("sft-training-output", create_if_missing=True)


# =============================================================================
# Model Configurations
# =============================================================================

TEACHER_MODEL = "Qwen/Qwen2.5-32B-Instruct"  # Fits fully on A100-80GB
STUDENT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# GPU configurations
TEACHER_GPU = "A100-80GB"  # 32B fits fully, no CPU offload
STUDENT_GPU = "A10G"       # 7B for inference
BASELINE_GPU = "A100-80GB"  # Zero-shot baseline (Qwen2.5-7B base)
TRAINING_GPU = "A100-80GB"  # Use A100 for SFT training (avoids OOM vs A10G 24GB)

BASELINE_MODEL = "Qwen/Qwen2.5-7B"  # Raw base model (no SFT/instruct)


# =============================================================================
# Teacher Model (70B) - For Data Generation
# =============================================================================

@app.cls(
    image=image,
    gpu=TEACHER_GPU,
    timeout=1800,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_dotenv()],
)
class TeacherModel:
    """Qwen2.5-32B-Instruct for generating training data."""
    
    @modal.enter()
    def load_model(self):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        os.environ["HF_HOME"] = "/cache/huggingface"
        os.environ["TRANSFORMERS_CACHE"] = "/cache/huggingface"
        
        # HF token for gated models
        hf_token = os.environ.get("HF_TOKEN")
        
        print(f"Loading teacher model: {TEACHER_MODEL}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            TEACHER_MODEL,
            cache_dir="/cache/huggingface",
            token=hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            TEACHER_MODEL,
            cache_dir="/cache/huggingface",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        self.model.eval()
        print("Teacher model loaded!")
    
    def _generate_impl(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Internal generation logic (not a Modal method)."""
        import torch
        
        # Format as chat template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096 - max_new_tokens,
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return response
    
    @modal.method()
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Generate response from teacher model. 2048 tokens to allow answer+reasoning (answer-first format)."""
        return self._generate_impl(system_prompt, user_prompt, max_new_tokens, temperature)
    
    @modal.method()
    def generate_training_example(self, example_data: dict) -> dict:
        """
        Generate a single training example.
        
        Args:
            example_data: Dict with question_text, answer_choices, retrieved_entries, gold_answer
        
        Returns:
            Dict with teacher output (entries_used, reasoning, final_answer, etc.)
        """
        import json
        import re
        
        system_prompt = (
            "You are an expert biology research assistant helping to answer "
            "multiple choice questions. You have access to a set of memory entries "
            "retrieved from prior experimental knowledge. Use only the entries that "
            "are directly relevant to the question. Ignore entries that introduce "
            "unrelated information.\n\n"
            "IMPORTANT: Output your response as a JSON block."
        )
        
        choices_str = "\n".join(
            f"{k}: {v}" for k, v in sorted(example_data["answer_choices"].items())
        )
        entries_str = "\n".join(
            f"[{e['rank']}] {e['text']}" for e in example_data["retrieved_entries"]
        )
        
        user_prompt = f"""Question: {example_data["question_text"]}

Answer choices:
{choices_str}

Retrieved memory entries:
{entries_str}

Instructions:
1. Assess each memory entry for relevance.
2. Reason step by step using only relevant entries.
3. Output a JSON block:

{{
  "entry_assessments": [
    {{"rank": 1, "relevant": true, "reason": "<one sentence>"}},
    {{"rank": 2, "relevant": false, "reason": "<one sentence>"}},
    {{"rank": 3, "relevant": true, "reason": "<one sentence>"}}
  ],
  "entries_used": [1, 3],
  "entries_ignored": [2],
  "reasoning": "<your step-by-step reasoning>",
  "final_answer": "B"
}}"""

        response = self._generate_impl(system_prompt, user_prompt)
        
        # Parse JSON from response
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                parsed = json.loads(json_match.group(0))
                parsed["raw_response"] = response
                parsed["is_correct"] = parsed.get("final_answer", "").upper() == example_data["gold_answer"].upper()
                return parsed
        except (json.JSONDecodeError, KeyError):
            pass
        
        # Fallback
        return {
            "raw_response": response,
            "parse_error": True,
            "entries_used": [],
            "entries_ignored": [1, 2, 3],
            "reasoning": response,
            "final_answer": "",
            "is_correct": False,
        }


# =============================================================================
# Student Model (8B) - For Inference
# =============================================================================

@app.cls(
    image=image,
    gpu=STUDENT_GPU,
    timeout=600,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_dotenv()],
)
class StudentModel:
    """Qwen2.5-7B-Instruct for student inference."""
    
    @modal.enter()
    def load_model(self):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        os.environ["HF_HOME"] = "/cache/huggingface"
        os.environ["TRANSFORMERS_CACHE"] = "/cache/huggingface"
        
        hf_token = os.environ.get("HF_TOKEN")
        
        print(f"Loading student model: {STUDENT_MODEL}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            STUDENT_MODEL,
            cache_dir="/cache/huggingface",
            token=hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            STUDENT_MODEL,
            cache_dir="/cache/huggingface",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        self.model.eval()
        print("Student model loaded!")
    
    def _generate_impl(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Internal generation logic (not a Modal method)."""
        import torch
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048 - max_new_tokens,
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return response
    
    @modal.method()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Generate response from student model."""
        return self._generate_impl(prompt, max_new_tokens, temperature)
    
    @modal.method()
    def evaluate_example(self, example_data: dict) -> dict:
        """Evaluate a single example."""
        import re
        
        system = "You are a biology research assistant. Given a question and retrieved memory entries, use only relevant entries to answer."
        
        choices_str = "\n".join(
            f"{k}: {v}" for k, v in sorted(example_data["answer_choices"].items())
        )
        entries_str = "\n".join(
            f"[{e['rank']}] {e['text']}" for e in example_data["retrieved_entries"]
        )
        
        prompt = f"""<|system|>
{system}

<|user|>
Question: {example_data["question_text"]}

Answer choices:
{choices_str}

Memory entries:
{entries_str}

<|assistant|>
"""
        
        response = self._generate_impl(prompt)
        
        # Extract answer (prefer <ANSWER>...</ANSWER>; fall back to "Answer:" line)
        answer_choices = example_data.get("answer_choices", {})
        final_answer = ""
        m = re.search(r"<ANSWER>\s*(.*?)\s*</ANSWER>", response, re.DOTALL | re.IGNORECASE)
        if m and m.group(1).strip():
            ans = m.group(1).strip()
            if len(ans) == 1 and ans.upper() in "ABCDEFGH":
                final_answer = ans.upper()
            elif answer_choices:
                for letter, text in answer_choices.items():
                    if text.strip() == ans.strip():
                        final_answer = letter.upper()
                        break
            if not final_answer:
                final_answer = ans
        if not final_answer:
            for line in reversed(response.strip().split("\n")):
                line = line.strip()
                if line.lower().startswith("answer:"):
                    ans = line[7:].strip()
                    if ans and len(ans) == 1 and ans.upper() in "ABCDEFGH":
                        final_answer = ans.upper()
                        break
                    if ans and answer_choices:
                        for letter, text in answer_choices.items():
                            if text.strip() == ans.strip():
                                final_answer = letter.upper()
                                break
                        if final_answer:
                            break
                match = re.search(r"\b([A-H])\b", line)
                if match:
                    final_answer = match.group(1).upper()
                    break
        
        # gold_answer is full text; map to letter for comparison
        ga = example_data.get("gold_answer", "").strip()
        gold_letter = ""
        if len(ga) == 1 and ga.upper() in "ABCDEFGH" and ga.upper() in answer_choices:
            gold_letter = ga.upper()
        else:
            for letter, text in answer_choices.items():
                if text.strip() == ga:
                    gold_letter = letter.upper()
                    break
        
        return {
            "response": response,
            "predicted_answer": final_answer,
            "gold_answer": ga,
            "is_correct": final_answer == gold_letter,
        }


# =============================================================================
# Baseline Model (7B Base) - Zero-shot, no SFT
# =============================================================================

def _build_baseline_prompt(example: dict) -> str:
    """Build plain completion prompt for base model (no chat template)."""
    question = (example.get("question") or example.get("question_text", "")).strip()
    context = example.get("context")
    if context is None and "retrieved_entries" in example:
        entries = example["retrieved_entries"]
        context = "\n\n".join(e["text"] for e in sorted(entries, key=lambda x: x["rank"]))
    if context:
        return (
            "You are a helpful scientific assistant.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )
    return (
        "You are a helpful scientific assistant.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


@app.cls(
    image=image,
    gpu=BASELINE_GPU,
    timeout=3600,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_dotenv()],
)
class BaselineModel:
    """Qwen2.5 base (7B or 32B) for zero-shot baseline."""

    def __init__(self, model_name: str = BASELINE_MODEL):
        self.model_name = model_name

    @modal.enter()
    def load_model(self):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ["HF_HOME"] = "/cache/huggingface"
        os.environ["TRANSFORMERS_CACHE"] = "/cache/huggingface"
        hf_token = os.environ.get("HF_TOKEN")

        print(f"Loading baseline model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir="/cache/huggingface",
            token=hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            cache_dir="/cache/huggingface",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        self.model.eval()
        print("Baseline model loaded!")

    @modal.method()
    def generate_for_example(
        self,
        example: dict,
        max_new_tokens: int = 512,
    ) -> str:
        """Generate answer for one example (zero-shot, greedy)."""
        import torch

        prompt = _build_baseline_prompt(example)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048 - max_new_tokens,
        ).to(self.model.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return full_text[len(prompt) :].strip()


# =============================================================================
# MCQ Baseline - Same prompt style as memory_policy_benchmark.ipynb
# (letter-only output, max_tokens=8, extract_letter parsing)
# =============================================================================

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


def _build_mcq_messages(example: dict) -> tuple[str, str]:
    """Build (system, user) messages in memory_policy_benchmark style."""
    question = (example.get("question_text") or example.get("question", "")).strip()
    choices = example.get("answer_choices") or {}
    entries = example.get("retrieved_entries", [])

    # Choices as A. text, B. text, ...
    choice_list = [v for _, v in sorted(choices.items())] if choices else []
    letters = [chr(ord("A") + i) for i in range(len(choice_list))]
    choice_block = "\n".join(f"{L}. {c}" for L, c in zip(letters, choice_list))

    user_content = f"{question}\n\n{choice_block}\n\nAnswer:" if choice_block else f"{question}\n\nAnswer:"

    if entries:
        mem_block = "\n".join(f"- {e.get('text', '')}" for e in sorted(entries, key=lambda x: x.get("rank", 0)))
        user_content = f"[MEMORY CHEATSHEET]\n{mem_block}\n\n[QUESTION]\n{user_content}"
        system = MEMORY_SYSTEM_MCQ
    else:
        system = BASE_SYSTEM_MCQ

    return system, user_content


def _build_mcq_plain_prompt(example: dict) -> str:
    """Plain-text prompt for base models (no chat template). Avoids echo/repetition."""
    system, user = _build_mcq_messages(example)
    return f"{system}\n\n{user}"


def _build_mcq_messages_curriculum(example: dict, curriculum_text: str) -> tuple[str, str]:
    """Same as _build_mcq_messages but prepends [TASK CURRICULUM] block when curriculum_text is non-empty."""
    system, user_content = _build_mcq_messages(example)
    if curriculum_text:
        user_content = f"[TASK CURRICULUM]\n{curriculum_text}\n\n[QUESTION]\n{user_content}"
    return system, user_content


def _build_mcq_plain_prompt_curriculum(example: dict, curriculum_text: str) -> str:
    """Plain prompt with curriculum (for base models)."""
    system, user = _build_mcq_messages_curriculum(example, curriculum_text)
    return f"{system}\n\n{user}"


@app.cls(
    image=image,
    gpu=BASELINE_GPU,
    timeout=3600,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_dotenv()],
)
class MCQBaselineModel:
    """Qwen2.5 base (7B or 32B) for MCQ-format baseline with exact-match eval."""

    def __init__(self, model_name: str = BASELINE_MODEL):
        self.model_name = model_name

    @modal.enter()
    def load_model(self):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ["HF_HOME"] = "/cache/huggingface"
        os.environ["TRANSFORMERS_CACHE"] = "/cache/huggingface"
        hf_token = os.environ.get("HF_TOKEN")

        print(f"Loading MCQ baseline model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir="/cache/huggingface",
            token=hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            cache_dir="/cache/huggingface",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            token=hf_token,
        )
        self.model.eval()
        print("MCQ baseline model loaded!")

    @modal.method()
    def generate_batch(
        self,
        examples: list[dict],
        max_new_tokens: int = 2,
        temperature: float = 0.3,
        curriculum_text: str = "",
    ) -> list[str]:
        """Generate answers (letter-only, benchmark style). If curriculum_text is set, prepend to prompt."""
        import torch

        use_chat_template = "Instruct" in (self.model_name or "")
        do_sample = temperature > 0
        outputs = []
        for ex in examples:
            if use_chat_template:
                system, user = (
                    _build_mcq_messages_curriculum(ex, curriculum_text)
                    if curriculum_text
                    else _build_mcq_messages(ex)
                )
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ]
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt = (
                    _build_mcq_plain_prompt_curriculum(ex, curriculum_text)
                    if curriculum_text
                    else _build_mcq_plain_prompt(ex)
                )
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048 - max_new_tokens,
            ).to(self.model.device)
            input_length = inputs["input_ids"].shape[1]
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            generated_ids = output_ids[0][input_length:]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            outputs.append(generated_text.strip())
        return outputs


def _extract_answer_mcq(output: str, choices: dict | None) -> str:
    """Extract answer letter (memory_policy_benchmark extract_letter style)."""
    import re
    output = (output or "").strip()
    if not output:
        return ""
    n_choices = len(choices) if choices else 8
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
    # Fallback: <ANSWER> tag or Answer: line
    m = re.search(r"<ANSWER>\s*(.*?)\s*</ANSWER>", output, re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        ans = m.group(1).strip().split("\n")[0].strip()
        if len(ans) == 1 and ans.upper() in "ABCDEFGH":
            return ans.upper()
    for line in output.split("\n"):
        if line.strip().lower().startswith("answer:"):
            ans = line.strip()[7:].strip()
            if len(ans) == 1 and ans.upper() in "ABCDEFGH":
                return ans.upper()
    return ""


def _is_correct_mcq(pred: str, gold: str, ideal: str | None, _choices: dict) -> bool:
    """Exact-match correctness (inlined)."""
    pred, gold, ideal = (pred or "").strip(), (gold or "").strip(), (ideal or "").strip()
    if not pred:
        return False
    if len(gold) == 1 and gold.upper() in "ABCDEFGH":
        return pred.upper() == gold.upper()
    if ideal:
        pn = " ".join(pred.split()).lower()
        in_ = " ".join(ideal.split()).lower()
        return pn == in_ or in_ in pn or pn in in_
    return pred.lower() == gold.lower()


@app.function(
    image=image,
    gpu=BASELINE_GPU,
    timeout=3600,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_dotenv()],
)
def run_mcq_baseline_one_file(
    eval_data: list[dict],
    model_name: str,
    file_stem: str,
    max_new_tokens: int = 2,
    batch_size: int = 16,
    temperature: float = 0.3,
) -> dict:
    """Process one eval file on Modal GPU; returns raw responses only (eval done locally for traceability)."""
    baseline = MCQBaselineModel(model_name=model_name)
    all_outputs = []
    for i in range(0, len(eval_data), batch_size):
        batch = eval_data[i : i + batch_size]
        outs = baseline.generate_batch.remote(
            batch, max_new_tokens=max_new_tokens, temperature=temperature
        )
        all_outputs.extend(outs)
    results = []
    for ex, out in zip(eval_data, all_outputs):
        results.append({
            "example_id": ex.get("example_id"),
            "model_output": out,
            "gold_answer": (ex.get("gold_answer") or "").strip(),
            "ideal": ex.get("ideal"),
            "answer_choices": ex.get("answer_choices") or {},
        })
    return {"file_stem": file_stem, "results": results}


@app.function(
    image=image,
    gpu=BASELINE_GPU,
    timeout=3600,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_dotenv()],
)
def run_mcq_baseline_curriculum_one_file(
    eval_data: list[dict],
    model_name: str,
    file_stem: str,
    curriculum_text: str,
    max_new_tokens: int = 2,
    batch_size: int = 16,
    temperature: float = 0.3,
) -> dict:
    """Process one eval file with task curriculum in prompt (7B MCQ baseline variant)."""
    baseline = MCQBaselineModel(model_name=model_name)
    all_outputs = []
    for i in range(0, len(eval_data), batch_size):
        batch = eval_data[i : i + batch_size]
        outs = baseline.generate_batch.remote(
            batch,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            curriculum_text=curriculum_text or "",
        )
        all_outputs.extend(outs)
    results = []
    for ex, out in zip(eval_data, all_outputs):
        results.append({
            "example_id": ex.get("example_id"),
            "model_output": out,
            "gold_answer": (ex.get("gold_answer") or "").strip(),
            "ideal": ex.get("ideal"),
            "answer_choices": ex.get("answer_choices") or {},
        })
    return {"file_stem": file_stem, "results": results}


# =============================================================================
# SFT Checkpoint Evaluation - Load from Modal volume (no download)
# =============================================================================

@app.cls(
    image=image,
    gpu=STUDENT_GPU,
    timeout=3600,
    volumes={"/output": training_output},
    secrets=[modal.Secret.from_dotenv()],
)
class SFTCheckpointModel:
    """Load SFT checkpoint from Modal volume and run MCQ inference (letter-only)."""

    def __init__(self, checkpoint_name: str):
        """checkpoint_name: e.g. sft_default_LitQA2_qwen2.5-7b (path under /output in volume)."""
        self.checkpoint_name = checkpoint_name
        self.model_path = f"/output/{checkpoint_name}"

    @modal.enter()
    def load_model(self):
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading SFT checkpoint from {self.model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        )
        self.model.eval()
        print("SFT checkpoint loaded!")

    @modal.method()
    def generate_batch(
        self,
        examples: list[dict],
        max_new_tokens: int = 8,
        temperature: float = 0.3,
    ) -> list[str]:
        """Generate letter-only answers using chat template (Instruct-style)."""
        import torch

        do_sample = temperature > 0
        outputs = []
        for ex in examples:
            system, user = _build_mcq_messages(ex)
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048 - max_new_tokens,
            ).to(self.model.device)
            input_length = inputs["input_ids"].shape[1]
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            generated_ids = output_ids[0][input_length:]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            outputs.append(generated_text.strip())
        return outputs


@app.function(
    image=image,
    gpu=STUDENT_GPU,
    timeout=3600,
    volumes={"/output": training_output},
    secrets=[modal.Secret.from_dotenv()],
)
def run_sft_checkpoint_mcq_one_file(
    eval_data: list[dict],
    checkpoint_name: str,
    file_stem: str,
    max_new_tokens: int = 8,
    batch_size: int = 16,
    temperature: float = 0.3,
) -> dict:
    """Evaluate SFT checkpoint on one eval file. Checkpoint loaded from Modal volume."""
    model = SFTCheckpointModel(checkpoint_name=checkpoint_name)
    all_outputs = []
    for i in range(0, len(eval_data), batch_size):
        batch = eval_data[i : i + batch_size]
        outs = model.generate_batch.remote(
            batch, max_new_tokens=max_new_tokens, temperature=temperature
        )
        all_outputs.extend(outs)
    results = []
    for ex, out in zip(eval_data, all_outputs):
        results.append({
            "example_id": ex.get("example_id"),
            "model_output": out,
            "gold_answer": (ex.get("gold_answer") or "").strip(),
            "ideal": ex.get("ideal"),
            "answer_choices": ex.get("answer_choices") or {},
        })
    return {"file_stem": file_stem, "checkpoint_name": checkpoint_name, "results": results}


# =============================================================================
# SFT Training - Runs on Modal GPU
# =============================================================================

# Training image includes lab_models source
_training_image = image.add_local_dir(
    str(Path(__file__).parent),
    remote_path="/lab_models",
)

@app.function(
    image=_training_image,
    gpu=TRAINING_GPU,
    timeout=7200,  # 2 hours
    volumes={"/cache": model_cache, "/output": training_output},
    secrets=[modal.Secret.from_dotenv()],
)
def run_sft_training(
    config_dict: dict,
    train_data: str,
    eval_data: str,
    output_subdir: str,
) -> dict:
    """
    Run SFT training on Modal GPU.

    Args:
        config_dict: SFTConfig fields as dict (model_name, variant, batch_size, etc.)
        train_data: Train JSON file content as string
        eval_data: Eval JSON file content as string
        output_subdir: Subdir in /output for checkpoint (e.g. checkpoints_sft_base)

    Returns:
        Results dict with metrics. Checkpoint saved to Modal volume.
        Download with: modal volume get sft-training-output /output/<output_subdir> ./local_checkpoints
    """
    import json
    import os
    import sys

    sys.path.insert(0, "/lab_models")

    # Write data to /tmp
    train_path = "/tmp/sft_train.json"
    eval_path = "/tmp/sft_eval.json"
    with open(train_path, "w") as f:
        f.write(train_data)
    with open(eval_path, "w") as f:
        f.write(eval_data)

    from labbench_sft import SFTConfig, SFTVariant, train_sft

    # Reconstruct SFTConfig
    variant_name = config_dict.get("variant", "SFT-Base")
    if isinstance(variant_name, str):
        v = variant_name.lower().replace("sft-", "").replace("sft_", "")
        variant_map = {"base": SFTVariant.BASE, "rationale": SFTVariant.RATIONALE, "oracle": SFTVariant.ORACLE, "shuffle": SFTVariant.SHUFFLE}
        variant = variant_map.get(v, SFTVariant.BASE)
    else:
        variant = variant_name

    output_dir = f"/output/{output_subdir}"
    os.makedirs(output_dir, exist_ok=True)
    results_dir = "/output/results"
    os.makedirs(results_dir, exist_ok=True)
    results_path = f"{results_dir}/{output_subdir}.json"

    config = SFTConfig(
        train_data_path=train_path,
        eval_data_path=eval_path,
        model_name=config_dict.get("model_name", STUDENT_MODEL),
        variant=variant,
        batch_size=config_dict.get("batch_size", 4),
        gradient_accumulation_steps=config_dict.get("gradient_accumulation_steps", 8),
        num_epochs=config_dict.get("num_epochs", 3),
        learning_rate=config_dict.get("learning_rate", 2e-5),
        weight_decay=config_dict.get("weight_decay", 0.01),
        warmup_ratio=config_dict.get("warmup_ratio", 0.1),
        max_seq_length=config_dict.get("max_seq_length", 2048),
        output_dir=output_dir,
        results_path=results_path,
        filter_correct_only=config_dict.get("filter_correct_only", False),
    )

    os.environ["HF_HOME"] = "/cache/huggingface"
    os.environ["TRANSFORMERS_CACHE"] = "/cache/huggingface"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    results = train_sft(config)
    return results


# =============================================================================
# Data Generation Pipeline
# =============================================================================

@app.function(
    image=image,
    timeout=7200,
    secrets=[modal.Secret.from_dotenv()],
)
def generate_teacher_data(
    num_examples: int = 10,
    output_path: str = "modal_teacher_output.json",
) -> dict:
    """
    Generate training data using teacher model.
    
    This is a simplified version - in practice you'd load your actual dataset.
    """
    import json
    
    # Example data structure
    examples = [
        {
            "example_id": f"example_{i}",
            "question_text": "What buffer is commonly used for DNA extraction?",
            "answer_choices": {
                "A": "PBS buffer",
                "B": "Tris-EDTA buffer",
                "C": "Saline solution",
                "D": "Distilled water",
            },
            "gold_answer": "B",
            "retrieved_entries": [
                {"rank": 1, "text": "TE buffer (Tris-EDTA) is standard for DNA storage.", "cosine_similarity": 0.85},
                {"rank": 2, "text": "Cell lysis requires detergent treatment.", "cosine_similarity": 0.72},
                {"rank": 3, "text": "DNA precipitates in ethanol.", "cosine_similarity": 0.68},
            ],
        }
        for i in range(num_examples)
    ]
    
    teacher = TeacherModel()
    results = []
    
    for i, example in enumerate(examples):
        print(f"Processing example {i+1}/{len(examples)}...")
        result = teacher.generate_training_example.remote(example)
        results.append({
            **example,
            "teacher_output": result,
        })
    
    # Save results locally
    print(f"Generated {len(results)} examples")
    
    # Print sample result
    if results:
        sample = results[0]
        print("\n" + "=" * 60)
        print("SAMPLE RESULT:")
        print("=" * 60)
        print(f"Question: {sample['question_text'][:100]}...")
        print(f"Gold answer: {sample['gold_answer']}")
        teacher_out = sample.get('teacher_output', {})
        print(f"Teacher answer: {teacher_out.get('final_answer', 'N/A')}")
        print(f"Entries used: {teacher_out.get('entries_used', [])}")
        print(f"Correct: {teacher_out.get('is_correct', 'N/A')}")
        print(f"Reasoning: {teacher_out.get('reasoning', 'N/A')[:200]}...")
        print("=" * 60)
    
    return {
        "num_examples": len(results),
        "results": results,
    }


# =============================================================================
# Evaluation Pipeline  
# =============================================================================

@app.function(
    image=image,
    timeout=3600,
    secrets=[modal.Secret.from_dotenv()],
)
def run_student_evaluation(eval_data: list[dict]) -> dict:
    """
    Run student model evaluation on provided data.
    
    Args:
        eval_data: List of example dicts
    
    Returns:
        Evaluation metrics
    """
    student = StudentModel()
    
    results = []
    correct = 0
    
    for i, example in enumerate(eval_data):
        print(f"Evaluating {i+1}/{len(eval_data)}...")
        result = student.evaluate_example.remote(example)
        results.append(result)
        if result["is_correct"]:
            correct += 1
    
    accuracy = correct / len(eval_data) * 100 if eval_data else 0
    
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": len(eval_data),
        "results": results,
    }


# =============================================================================
# Entry Points
# =============================================================================

@app.local_entrypoint()
def main():
    """Test both models."""
    print("=" * 60)
    print("Testing Modal Qwen Pipeline")
    print("=" * 60)
    
    # Test teacher
    print("\n1. Testing Teacher Model (Qwen2.5-32B-Instruct)...")
    teacher = TeacherModel()
    teacher_response = teacher.generate.remote(
        system_prompt="You are a helpful assistant.",
        user_prompt="What is the capital of France? Answer in one word.",
    )
    print(f"   Teacher response: {teacher_response}")
    
    # Test student
    print("\n2. Testing Student Model (Qwen2.5-7B-Instruct)...")
    student = StudentModel()
    student_response = student.generate.remote(
        prompt="<|system|>\nYou are a helpful assistant.\n\n<|user|>\nWhat is 2+2?\n\n<|assistant|>\n",
    )
    print(f"   Student response: {student_response}")
    
    print("\n" + "=" * 60)
    print("Tests complete!")


@app.local_entrypoint()
def test_teacher():
    """Test just the teacher model."""
    print("Testing Teacher Model...")
    teacher = TeacherModel()
    
    example = {
        "question_text": "What enzyme is used for DNA amplification in PCR?",
        "answer_choices": {
            "A": "DNA ligase",
            "B": "Taq polymerase",
            "C": "Restriction endonuclease",
            "D": "RNA polymerase",
        },
        "gold_answer": "B",
        "retrieved_entries": [
            {"rank": 1, "text": "PCR uses thermostable DNA polymerase from Thermus aquaticus.", "cosine_similarity": 0.90},
            {"rank": 2, "text": "DNA ligase joins Okazaki fragments.", "cosine_similarity": 0.65},
            {"rank": 3, "text": "Taq polymerase has 5' to 3' exonuclease activity.", "cosine_similarity": 0.82},
        ],
    }
    
    result = teacher.generate_training_example.remote(example)
    print(f"Result: {result}")


@app.local_entrypoint()
def test_student():
    """Test just the student model."""
    print("Testing Student Model...")
    student = StudentModel()
    
    example = {
        "question_text": "What enzyme is used for DNA amplification in PCR?",
        "answer_choices": {
            "A": "DNA ligase",
            "B": "Taq polymerase",
            "C": "Restriction endonuclease",
            "D": "RNA polymerase",
        },
        "gold_answer": "B",
        "retrieved_entries": [
            {"rank": 1, "text": "PCR uses thermostable DNA polymerase from Thermus aquaticus."},
            {"rank": 2, "text": "DNA ligase joins Okazaki fragments."},
            {"rank": 3, "text": "Taq polymerase has 5' to 3' exonuclease activity."},
        ],
    }
    
    result = student.evaluate_example.remote(example)
    print(f"Result: {result}")


@app.local_entrypoint()
def run_baseline_modal(
    inputs: str = "data/sft_eval_LitQA2.json data/sft_eval_DbQA.json data/sft_eval_CloningScenarios.json data/sft_eval_SeqQA_dc_rs.json data/sft_eval_ProtocolQA.json",
    output_dir: str = "baseline_qwen2.5_7b",
    model_name: str = "Qwen/Qwen2.5-7B",
    max_per_subtask: int = 100,
    seed: int = 42,
):
    """
    Run zero-shot Qwen2.5 base baseline on Modal (A100-80GB).

    Usage (from repo root):
        modal run lab_models/modal_inference.py::run_baseline_modal

    32B variant:
        modal run lab_models/modal_inference.py::run_baseline_modal --model-name Qwen/Qwen2.5-32B --output-dir baseline_qwen2.5_32b
    """
    import json
    import random
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    input_paths = [repo_root / p.strip() for p in inputs.split()]
    output_path = (repo_root / output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    def sample_examples(exs, max_n, rng_seed):
        rng = random.Random(rng_seed)
        if len(exs) <= max_n:
            return exs
        return rng.sample(exs, max_n)

    baseline = BaselineModel(model_name=model_name)
    model_tag = "32b" if "32" in model_name else "7b"

    for in_path in input_paths:
        if not in_path.exists():
            print(f"SKIP (not found): {in_path}")
            continue
        with in_path.open("r") as f:
            data = json.load(f)
        if not isinstance(data, list):
            print(f"SKIP (not a list): {in_path}")
            continue
        eval_examples = sample_examples(data, max_per_subtask, seed)
        print(f"Processing {in_path.name}: {len(eval_examples)} examples...")
        results = []
        for idx, ex in enumerate(eval_examples):
            ans = baseline.generate_for_example.remote(ex)
            results.append({
                "id": ex.get("example_id", ex.get("id", idx)),
                "question": ex.get("question"),
                "question_text": ex.get("question_text"),
                "context": ex.get("context"),
                "model_answer": ans,
                "gold_answer": ex.get("gold_answer") or ex.get("answer"),
                "ideal": ex.get("ideal"),
            })
            if (idx + 1) % 10 == 0:
                print(f"  {idx + 1}/{len(eval_examples)} done")
        task_name = in_path.stem
        out_file = output_path / f"baseline_qwen2.5-{model_tag}_{task_name}.json"
        with out_file.open("w") as f:
            json.dump(results, f, indent=2)
        print(f"Wrote {out_file}\n")
    print("Baseline completed.")


@app.local_entrypoint()
def run_baseline_mcq_modal(
    inputs: str = "data/sft_eval_LitQA2.json data/sft_eval_DbQA.json data/sft_eval_ProtocolQA.json data/sft_eval_SeqQA.json data/sft_eval_CloningScenarios.json",
    output_dir: str = "results/baseline_mcq_7b",
    model_name: str = "Qwen/Qwen2.5-7B",
    max_per_subtask: int = 100,
    seed: int = 42,
    max_new_tokens: int = 2,
    batch_size: int = 16,
    temperature: float = 0.3,
):
    """
    Run MCQ baseline on Modal (A100-80GB). Processes all subtasks in parallel for speed.
    If subtask has > max_per_subtask examples, subsamples with seed for reproducibility.

    Usage (from repo root):
        modal run lab_models/modal_inference.py::run_baseline_mcq_modal

    32B:
        modal run lab_models/modal_inference.py::run_baseline_mcq_modal --model-name Qwen/Qwen2.5-32B --output-dir results/baseline_mcq_32b
    """
    import json
    import random
    from pathlib import Path

    def sample_examples(exs, max_n, rng_seed):
        rng = random.Random(rng_seed)
        if len(exs) <= max_n:
            return exs
        return rng.sample(exs, max_n)

    def load_subtask_all(in_path: Path) -> list:
        """Zero-shot: combine train+eval for subtask, ignore split. Dedupe by example_id."""
        data = []
        seen = set()
        stem = in_path.stem
        train_stem = stem.replace("sft_eval", "sft_train") if "sft_eval" in stem else stem
        for name in [train_stem, stem]:
            if name == stem:
                p = in_path
            else:
                p = in_path.parent / f"{name}.json"
            if not p.exists():
                continue
            with p.open("r") as f:
                part_data = json.load(f)
            if not isinstance(part_data, list):
                continue
            for ex in part_data:
                eid = ex.get("example_id") or ex.get("id", id(ex))
                if eid not in seen:
                    seen.add(eid)
                    data.append(ex)
        return data

    repo_root = Path(__file__).resolve().parent.parent
    input_paths = [repo_root / p.strip() for p in inputs.split()]
    output_path = (repo_root / output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    tasks = []
    for in_path in input_paths:
        if not in_path.exists():
            print(f"SKIP (not found): {in_path}")
            continue
        # Zero-shot: use all questions (train+eval combined), not split
        data = load_subtask_all(in_path)
        if not data:
            print(f"SKIP (no data): {in_path}")
            continue
        # if <100 use all, if >100 sample 100 with seed 42
        eval_data = sample_examples(data, max_per_subtask, seed)
        tasks.append((eval_data, model_name, in_path.stem, max_new_tokens, batch_size, temperature))

    if not tasks:
        print("No valid input files.")
        return

    print(f"Running MCQ baseline on Modal: {len(tasks)} files in parallel...")
    results = list(run_mcq_baseline_one_file.starmap(tasks))

    model_tag = "32b" if "32" in model_name else "7b"
    total_correct, total_examples = 0, 0

    print(f"Model: {model_name}")
    for r in results:
        stem = r["file_stem"]
        # 1. Store responses JSON for traceability (before evaluator)
        responses_file = output_path / f"responses_mcq_qwen{model_tag}_{stem}.json"
        with responses_file.open("w") as f:
            json.dump({"model": model_name, "file_stem": stem, "responses": r["results"]}, f, indent=2)
        # 2. Run evaluator (extracts <ANSWER>, exact match)
        correct = 0
        for row in r["results"]:
            pred = _extract_answer_mcq(row["model_output"], row.get("answer_choices"))
            if _is_correct_mcq(pred, row["gold_answer"], row.get("ideal"), row.get("answer_choices") or {}):
                correct += 1
        total = len(r["results"])
        acc = (correct / total * 100.0) if total else 0.0
        total_correct += correct
        total_examples += total
        # 3. Save metrics + outputs
        out_file = output_path / f"baseline_mcq_qwen{model_tag}_{stem}.json"
        with out_file.open("w") as f:
            json.dump({
                "metrics": {"accuracy": round(acc, 2), "correct": correct, "total": total},
                "outputs": r["results"],
            }, f, indent=2)
        print(f"  {stem}: {acc:.1f}% ({correct}/{total})")

    overall = (total_correct / total_examples * 100) if total_examples else 0
    print(f"\nOverall: {overall:.1f}% ({total_correct}/{total_examples})")
    print(f"Outputs: {output_path}")


def _task_from_stem(stem: str) -> str:
    """Infer LAB-Bench task name from eval file stem (e.g. sft_eval_LitQA2 -> LitQA2)."""
    s = stem.replace("sft_eval_", "").replace("_dc_rs", "").replace("_vmg_global", "")
    return s.strip("_") or stem


def _load_curriculum_for_task(repo_root: Path, task: str, max_chars: int = 14_000) -> str:
    """Load curriculum text from embeddings/curriculum_{task}.csv (concat 'text' column)."""
    import pandas as pd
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


@app.local_entrypoint()
def run_baseline_mcq_curriculum_modal(
    inputs: str = "data/sft_eval_LitQA2.json data/sft_eval_DbQA.json data/sft_eval_ProtocolQA.json data/sft_eval_SeqQA.json data/sft_eval_CloningScenarios.json",
    output_dir: str = "results/baseline_mcq_curriculum_7b",
    model_name: str = "Qwen/Qwen2.5-7B",
    max_per_subtask: int = 100,
    seed: int = 42,
    max_new_tokens: int = 2,
    batch_size: int = 16,
    temperature: float = 0.3,
    max_curriculum_chars: int = 14_000,
):
    """
    Run MCQ baseline with task curriculum in prompt (7B, LAB-Bench). Same logic as run_baseline_mcq_modal
    but prepends task curriculum from embeddings/curriculum_{Task}.csv to each question.

    Usage (from repo root):
        modal run lab_models/modal_inference.py::run_baseline_mcq_curriculum_modal
    """
    import json
    import random
    from pathlib import Path

    def sample_examples(exs, max_n, rng_seed):
        rng = random.Random(rng_seed)
        if len(exs) <= max_n:
            return exs
        return rng.sample(exs, max_n)

    def load_subtask_all(in_path: Path) -> list:
        data = []
        seen = set()
        stem = in_path.stem
        train_stem = stem.replace("sft_eval", "sft_train") if "sft_eval" in stem else stem
        for name in [train_stem, stem]:
            if name == stem:
                p = in_path
            else:
                p = in_path.parent / f"{name}.json"
            if not p.exists():
                continue
            with p.open("r") as f:
                part_data = json.load(f)
            if not isinstance(part_data, list):
                continue
            for ex in part_data:
                eid = ex.get("example_id") or ex.get("id", id(ex))
                if eid not in seen:
                    seen.add(eid)
                    data.append(ex)
        return data

    repo_root = Path(__file__).resolve().parent.parent
    input_paths = [repo_root / p.strip() for p in inputs.split()]
    output_path = (repo_root / output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    tasks = []
    for in_path in input_paths:
        if not in_path.exists():
            print(f"SKIP (not found): {in_path}")
            continue
        data = load_subtask_all(in_path)
        if not data:
            print(f"SKIP (no data): {in_path}")
            continue
        eval_data = sample_examples(data, max_per_subtask, seed)
        task = _task_from_stem(in_path.stem)
        curriculum_text = _load_curriculum_for_task(repo_root, task, max_curriculum_chars)
        if curriculum_text:
            print(f"  Curriculum for {task}: {len(curriculum_text)} chars")
        tasks.append((eval_data, model_name, in_path.stem, curriculum_text, max_new_tokens, batch_size, temperature))

    if not tasks:
        print("No valid input files.")
        return

    print(f"Running MCQ baseline + curriculum on Modal: {len(tasks)} files in parallel...")
    results = list(run_mcq_baseline_curriculum_one_file.starmap(tasks))

    model_tag = "32b" if "32" in model_name else "7b"
    total_correct, total_examples = 0, 0

    print(f"Model: {model_name}")
    for r in results:
        stem = r["file_stem"]
        responses_file = output_path / f"responses_mcq_curriculum_qwen{model_tag}_{stem}.json"
        with responses_file.open("w") as f:
            json.dump({"model": model_name, "file_stem": stem, "responses": r["results"]}, f, indent=2)
        correct = 0
        for row in r["results"]:
            pred = _extract_answer_mcq(row["model_output"], row.get("answer_choices"))
            if _is_correct_mcq(pred, row["gold_answer"], row.get("ideal"), row.get("answer_choices") or {}):
                correct += 1
        total = len(r["results"])
        acc = (correct / total * 100.0) if total else 0.0
        total_correct += correct
        total_examples += total
        out_file = output_path / f"baseline_mcq_curriculum_qwen{model_tag}_{stem}.json"
        with out_file.open("w") as f:
            json.dump({
                "metrics": {"accuracy": round(acc, 2), "correct": correct, "total": total},
                "outputs": r["results"],
            }, f, indent=2)
        print(f"  {stem}: {acc:.1f}% ({correct}/{total})")

    overall = (total_correct / total_examples * 100) if total_examples else 0
    print(f"\nOverall: {overall:.1f}% ({total_correct}/{total_examples})")
    print(f"Outputs: {output_path}")


DEFAULT_CHECKPOINTS = [
    "sft_default_LitQA2_qwen2.5-7b",
    "sft_default_DbQA_qwen2.5-7b",
    "sft_default_ProtocolQA_qwen2.5-7b",
    "sft_default_SeqQA_qwen2.5-7b",
    "sft_default_CloningScenarios_qwen2.5-7b",
]


@app.local_entrypoint()
def run_sft_checkpoint_mcq_modal(
    checkpoint: str = "sft_default_LitQA2_qwen2.5-7b",
    inputs: str = "data/sft_eval_LitQA2.json data/sft_eval_DbQA.json data/sft_eval_ProtocolQA.json data/sft_eval_SeqQA.json data/sft_eval_CloningScenarios.json",
    output_dir: str = "results/checkpoint_mcq",
    max_per_subtask: int = 100,
    seed: int = 42,
    temperature: float = 0.3,
    batch_size: int = 16,
):
    """
    Evaluate an SFT checkpoint on Modal (no download). Checkpoint loaded from sft-training-output volume.

    Usage (from repo root):
        # Single checkpoint
        modal run lab_models/modal_inference.py::run_sft_checkpoint_mcq_modal --checkpoint sft_default_LitQA2_qwen2.5-7b

        # All 5 default checkpoints (LitQA2, DbQA, ProtocolQA, SeqQA, CloningScenarios)
        modal run lab_models/modal_inference.py::run_sft_checkpoint_mcq_modal --checkpoint all

        modal run lab_models/modal_inference.py::run_sft_checkpoint_mcq_modal \\
          --checkpoint sft_dc_rs_SeqQA_qwen2.5-7b \\
          --inputs "data/sft_eval_SeqQA_dc_rs.json data/sft_eval_DbQA_dc_rs.json"
    """
    import json
    import random
    from pathlib import Path

    def sample_examples(exs, max_n, rng_seed):
        rng = random.Random(rng_seed)
        if len(exs) <= max_n:
            return exs
        return rng.sample(exs, max_n)

    def load_subtask_all(in_path: Path) -> list:
        """Combine train+eval for subtask, dedupe. Full set if <100, else sample 100 with seed."""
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
        return data

    checkpoints_to_run = DEFAULT_CHECKPOINTS if checkpoint == "all" else [checkpoint]

    repo_root = Path(__file__).resolve().parent.parent
    input_paths = [repo_root / p.strip() for p in inputs.split()]
    output_path = (repo_root / output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    tasks = []
    for ckpt in checkpoints_to_run:
        for in_path in input_paths:
            if not in_path.exists():
                print(f"SKIP (not found): {in_path}")
                continue
            data = load_subtask_all(in_path)
            if not data:
                print(f"SKIP (no data): {in_path}")
                continue
            eval_data = sample_examples(data, max_per_subtask, seed)
            tasks.append((eval_data, ckpt, in_path.stem, 8, batch_size, temperature))

    if not tasks:
        print("No valid input files.")
        return

    n_ckpts = len(checkpoints_to_run)
    n_files = len([p for p in input_paths if p.exists()])
    print(f"Evaluating {n_ckpts} checkpoint(s) on Modal ({len(tasks)} tasks)...")
    results = list(run_sft_checkpoint_mcq_one_file.starmap(tasks))

    total_correct, total_examples = 0, 0
    for r in results:
        ckpt_name = r["checkpoint_name"]
        ckpt_slug = ckpt_name.replace("/", "_")
        stem = r["file_stem"]
        responses_file = output_path / f"responses_{ckpt_slug}_{stem}.json"
        with responses_file.open("w") as f:
            json.dump({"checkpoint": ckpt_name, "file_stem": stem, "responses": r["results"]}, f, indent=2)
        correct = 0
        for row in r["results"]:
            pred = _extract_answer_mcq(row["model_output"], row.get("answer_choices"))
            if _is_correct_mcq(pred, row["gold_answer"], row.get("ideal"), row.get("answer_choices") or {}):
                correct += 1
        total = len(r["results"])
        acc = (correct / total * 100.0) if total else 0.0
        total_correct += correct
        total_examples += total
        out_file = output_path / f"checkpoint_mcq_{ckpt_slug}_{stem}.json"
        with out_file.open("w") as f:
            json.dump({
                "checkpoint": ckpt_name,
                "metrics": {"accuracy": round(acc, 2), "correct": correct, "total": total},
                "outputs": r["results"],
            }, f, indent=2)
        print(f"  {ckpt_slug} / {stem}: {acc:.1f}% ({correct}/{total})")

    overall = (total_correct / total_examples * 100) if total_examples else 0
    print(f"\nOverall: {overall:.1f}% ({total_correct}/{total_examples})")
    print(f"Outputs: {output_path}")
