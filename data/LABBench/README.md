# LAB-Bench Integration for Dynamic Cheatsheet

This directory contains scripts to fetch and prepare [LAB-Bench](https://github.com/Future-House/LAB-Bench) datasets for use with the Dynamic Cheatsheet framework.

## About LAB-Bench

LAB-Bench (Language Agent Biology Benchmark) is an evaluation dataset for AI systems that benchmarks capabilities foundational to scientific research in biology. It contains over 2,400 multiple-choice questions across 8 task categories.

- **Paper**: [arxiv.org/abs/2407.10362](https://arxiv.org/abs/2407.10362)
- **GitHub**: [github.com/Future-House/LAB-Bench](https://github.com/Future-House/LAB-Bench)
- **HuggingFace**: [huggingface.co/datasets/futurehouse/lab-bench](https://huggingface.co/datasets/futurehouse/lab-bench)

## Task Categories

| Task | Description | Type |
|------|-------------|------|
| **LitQA2** | Literature search and comprehension | Text |
| **DbQA** | Database queries and information retrieval | Text |
| **ProtocolQA** | Understanding experimental protocols | Text |
| **SeqQA** | DNA/protein sequence analysis | Text |
| **SuppQA** | Supplementary information extraction | Text |
| **CloningScenarios** | Molecular cloning planning | Text |
| **FigQA** | Scientific figure interpretation | Multimodal |
| **TableQA** | Table interpretation | Multimodal |

**Note**: Text-only tasks are recommended for Dynamic Cheatsheet. Multimodal tasks (FigQA, TableQA) require image handling capabilities.

## Quick Start

### 1. Install Dependencies

```bash
pip install datasets
```

### 2. Fetch All Tasks (Default)

By default, running the script fetches all LAB-Bench tasks and stores them in `data/LABBench/<task_name>/`:

```bash
cd data/LABBench
python fetch_labbench.py
```

This creates the following structure:
```
data/LABBench/
├── LitQA2/
├── DbQA/
├── ProtocolQA/
├── SeqQA/
├── SuppQA/
├── CloningScenarios/
├── FigQA/
├── TableQA/
├── fetch_labbench.py
└── README.md
```

### 3. Fetch a Single Task

```bash
python fetch_labbench.py --task LitQA2
```

### 4. List Available Tasks

```bash
python fetch_labbench.py --list_tasks
```

## Output Format

The fetched datasets are saved in the same format as other Dynamic Cheatsheet benchmarks:

```
LABBench_LitQA2/
├── data-00000-of-00001.arrow
├── dataset_info.json
└── state.json
```

Each dataset has two columns:
- `input`: The formatted question with multiple choice options (A, B, C, etc.)
- `target`: The correct answer letter

## Running Benchmarks

After fetching LAB-Bench tasks, you can run benchmarks using the standard Dynamic Cheatsheet runner. First, add the tasks to `run_benchmark.py`:

### Step 1: Update run_benchmark.py

Add LAB-Bench tasks to the task list (around line 104):

```python
elif args.task in ["GPQA_Diamond", "AIME_2020_2024", "AIME_2024", "AIME_2025", 
                   "MMLU_Pro_Physics", "MMLU_Pro_Engineering", "MathEquationBalancer"]:
    dataset = load_from_disk(f"data/{args.task}")
elif args.task.startswith("LABBench/"):
    dataset = load_from_disk(f"data/{args.task}")
```

Add evaluation handling (around line 272):

```python
elif args.task.startswith("LABBench/"):
    result = eval_for_multiple_choice(input, final_answer, original_target)
```

### Step 2: Run the Benchmark

```bash
python run_benchmark.py \
    --task "LABBench/LitQA2" \
    --approach "DynamicCheatsheet_Cumulative" \
    --model_name "openai/gpt-4o-2024-11-20" \
    --save_directory "results" \
    --generator_prompt_path "prompts/generator_prompt.txt" \
    --cheatsheet_prompt_path "prompts/curator_prompt_for_dc_cumulative.txt" \
    --max_n_samples 10
```

## Python API Usage

You can also use the fetcher programmatically:

```python
from fetch_labbench import fetch_labbench_task, fetch_all_tasks

# Fetch all tasks to data/LABBench/
fetch_all_tasks()

# Or fetch a single task
dataset = fetch_labbench_task("LitQA2", output_dir="./LitQA2")

# Inspect the data
print(f"Number of examples: {len(dataset)}")
print(f"Sample question:\n{dataset[0]['input']}")
print(f"Answer: {dataset[0]['target']}")
```

## Creating Embeddings (for Retrieval-based DC)

For `DynamicCheatsheet_RetrievalSynthesis`, you'll need embeddings. Create them using the same approach as other tasks:

```python
import pandas as pd
from openai import OpenAI
from datasets import load_from_disk

# Load the dataset
dataset = load_from_disk("data/LABBench/LitQA2")

# Generate embeddings
client = OpenAI()
embeddings = []

for example in dataset:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=example["input"]
    )
    embeddings.append(response.data[0].embedding)

# Save to CSV
df = pd.DataFrame({
    "input": [ex["input"] for ex in dataset],
    "embedding": embeddings
})
df.to_csv("embeddings/LABBench_LitQA2.csv", index=False)
```

## Citation

If you use LAB-Bench in your research, please cite:

```bibtex
@article{laurent2024labbench,
  title={LAB-Bench: Measuring Capabilities of Language Models for Biology Research},
  author={Laurent, Jon M and Nguyen, Tien and others},
  journal={arXiv preprint arXiv:2407.10362},
  year={2024}
}
```
