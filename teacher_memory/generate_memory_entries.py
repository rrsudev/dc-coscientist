# scripts/generate_teacher_memory.py
from datasets import load_from_disk
from litellm import completion
import json

TEACHER_PROMPT = """You are creating a reference memory bank for biology research questions.

Given this question and its correct answer, extract 1-3 **transferable insights** that would help answer SIMILAR future questions (not this exact one).

Rules:
- NO question-specific details ("in this question...", "the answer is B")
- NO answer letters or direct copying from options
- Keep each insight to 2-4 bullet points
- Focus on: domain knowledge, reasoning patterns, common pitfalls, useful formulas

Question: {question}
Correct Answer: {answer}

Output JSON array:
[
  {{"id": "mem_001", "category": "{category}", "insight": "...", "keywords": ["...", "..."]}}
]
"""

def generate_memory_bank(task_name: str, teacher_model: str = "openai/gpt-4o"):
    dataset = load_from_disk(f"data/LABBench/{task_name}")
    memory_bank = []
    
    for idx, example in enumerate(dataset):
        response = completion(
            model=teacher_model,
            messages=[{"role": "user", "content": TEACHER_PROMPT.format(
                question=example["input"],
                answer=example["target"],
                category=task_name
            )}],
            temperature=0.3
        )
        entries = json.loads(response.choices[0].message.content)
        for entry in entries:
            entry["source_question_idx"] = idx
            entry["task"] = task_name
        memory_bank.extend(entries)
    
    return memory_bank