"""
LAB-Bench Data Fetcher

This script downloads and prepares LAB-Bench datasets in the format expected by
the Dynamic Cheatsheet benchmark runner.

LAB-Bench is a biology research benchmark with multiple task categories:
- LitQA2: Literature search and comprehension
- FigQA: Figure interpretation (requires images)
- TableQA: Table interpretation (requires images)
- DbQA: Database queries
- ProtocolQA: Understanding experimental protocols
- SeqQA: DNA/protein sequence analysis
- SuppQA: Supplementary information extraction
- CloningScenarios: Molecular cloning planning

Source: https://github.com/Future-House/LAB-Bench
Paper: https://arxiv.org/abs/2407.10362
HuggingFace: https://huggingface.co/datasets/futurehouse/lab-bench

Usage:
    python fetch_labbench.py                      # Fetch all tasks (default)
    python fetch_labbench.py --task LitQA2        # Fetch a specific task
    python fetch_labbench.py --list_tasks         # List available tasks
"""

import argparse
import os
import random
from datasets import load_dataset, Dataset, DatasetDict


# Available LAB-Bench tasks (text-only vs multimodal)
TEXT_TASKS = ["LitQA2", "DbQA", "ProtocolQA", "SeqQA", "SuppQA", "CloningScenarios"]
MULTIMODAL_TASKS = ["FigQA", "TableQA"]
ALL_TASKS = TEXT_TASKS + MULTIMODAL_TASKS


def format_question_with_choices(question: str, choices: list[str]) -> str:
    """
    Format a multiple-choice question with lettered options.
    
    Args:
        question: The question text
        choices: List of answer choices
        
    Returns:
        Formatted question string with choices labeled A, B, C, etc.
    """
    formatted = question + "\n\n"
    for i, choice in enumerate(choices):
        letter = chr(ord('A') + i)
        formatted += f"({letter}) {choice}\n"
    return formatted.strip()


def get_answer_letter(choices: list[str], ideal_answer: str) -> str:
    '''
    Convert the ideal answer (which may be a letter, index, or text)
    to its corresponding letter.
    '''
    # If ideal_answer is already a single letter like "A", "B", ...
    if isinstance(ideal_answer, str):
        s = ideal_answer.strip()
        if len(s) == 1 and s.upper() in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            return s.upper()
    
    # If ideal_answer is an integer index (0-based or 1-based)
    try:
        idx_int = int(ideal_answer)
        # Heuristic: if out of range, maybe it's 1-based
        if 0 <= idx_int < len(choices):
            return chr(ord("A") + idx_int)
        if 1 <= idx_int <= len(choices):
            return chr(ord("A") + idx_int - 1)
    except (ValueError, TypeError):
        pass
    
    # Original behavior: try exact/partial text match
    try:
        idx = choices.index(ideal_answer)
        return chr(ord("A") + idx)
    except ValueError:
        for i, choice in enumerate(choices):
            if isinstance(ideal_answer, str) and (
                ideal_answer in choice or choice in ideal_answer
            ):
                return chr(ord("A") + i)
        # If all else fails, still return "A" but this should be rare
        return "B"



def fetch_labbench_task(task_name: str, output_dir: str = None) -> Dataset:
    """
    Fetch a specific LAB-Bench task and convert to Dynamic Cheatsheet format.
    
    The output format has two columns:
    - input: The formatted question with multiple choice options
    - target: The correct answer letter (A, B, C, etc.)
    
    Args:
        task_name: Name of the LAB-Bench task (e.g., "LitQA2", "FigQA")
        output_dir: Directory to save the dataset (optional)
        
    Returns:
        Dataset in the expected format
    """
    print(f"Fetching LAB-Bench task: {task_name}")
    
    # Load from HuggingFace
    dataset = load_dataset("futurehouse/lab-bench", task_name, trust_remote_code=True)
    
    # LAB-Bench datasets typically have a single split
    if isinstance(dataset, DatasetDict):
        split_name = list(dataset.keys())[0]
        data = dataset[split_name]
    else:
        data = dataset
    
    print(f"  Loaded {len(data)} examples")
    
    # Convert to Dynamic Cheatsheet format
    #
    # NOTE: The raw LAB-Bench schema (for LitQA2, etc.) provides:
    #   - "question": question text
    #   - "ideal":    correct answer text
    #   - "distractors": list of incorrect answer texts
    #
    # We must construct the multiple-choice options ourselves and
    # *randomize* the position of the correct answer so that the
    # label distribution is not degenerate (all 'A').
    formatted_data = []
    rng = random.Random(0)  # deterministic shuffling for reproducibility

    for example in data:
        question = example.get("question", "")
        ideal = example.get("ideal", "")
        distractors = example.get("distractors", [])

        # Build list of all options (correct + distractors)
        raw_choices = [ideal] + list(distractors)
        if len(raw_choices) == 0:
            # Fallback: no choices; skip this example
            continue

        # Create a random permutation so the correct answer is not always first
        idxs = list(range(len(raw_choices)))
        rng.shuffle(idxs)
        shuffled_choices = [raw_choices[i] for i in idxs]

        # Find where the correct answer (original index 0) ended up
        correct_pos = idxs.index(0)
        target_letter = chr(ord("A") + correct_pos)

        # Format input as question with choices
        input_text = format_question_with_choices(question, shuffled_choices)

        formatted_data.append(
            {
                "input": input_text,
                "target": target_letter,
            }
        )
    
    # Create new dataset
    formatted_dataset = Dataset.from_list(formatted_data)
    
    # Save if output directory specified
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        formatted_dataset.save_to_disk(output_dir)
        print(f"  Saved to: {output_dir}")
    
    return formatted_dataset


def fetch_all_tasks(base_output_dir: str = None) -> dict:
    """
    Fetch all LAB-Bench tasks and save them as subdirectories.
    
    Args:
        base_output_dir: Base directory for saving datasets. 
                         Defaults to the directory containing this script.
        
    Returns:
        Dictionary mapping task names to datasets
    """
    if base_output_dir is None:
        base_output_dir = os.path.dirname(os.path.abspath(__file__))
    
    datasets = {}
    successful = 0
    failed = 0
    
    print(f"Fetching all LAB-Bench tasks to: {base_output_dir}")
    print("=" * 60)
    
    for task in ALL_TASKS:
        output_dir = os.path.join(base_output_dir, task)
        try:
            datasets[task] = fetch_labbench_task(task, output_dir)
            successful += 1
        except Exception as e:
            print(f"  Error fetching {task}: {e}")
            failed += 1
    
    print("=" * 60)
    print(f"Completed: {successful} successful, {failed} failed")
    print(f"\nDatasets saved to: {base_output_dir}/<task_name>/")
    
    return datasets


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    parser = argparse.ArgumentParser(
        description="Fetch LAB-Bench datasets for Dynamic Cheatsheet benchmarking"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        help=f"Task to fetch. Options: {', '.join(['all'] + ALL_TASKS)}. Default: all",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=f"Output directory. Defaults to {script_dir}",
    )
    parser.add_argument(
        "--list_tasks",
        action="store_true",
        help="List all available tasks and exit",
    )
    
    args = parser.parse_args()
    
    if args.list_tasks:
        print("Available LAB-Bench tasks:")
        print("\nText-only tasks (recommended for Dynamic Cheatsheet):")
        for task in TEXT_TASKS:
            print(f"  - {task}")
        print("\nMultimodal tasks (require image handling):")
        for task in MULTIMODAL_TASKS:
            print(f"  - {task}")
        return
    
    base_dir = args.output_dir or script_dir
    
    if args.task.lower() == "all":
        fetch_all_tasks(base_output_dir=base_dir)
    else:
        if args.task not in ALL_TASKS:
            print(f"Error: Unknown task '{args.task}'")
            print(f"Available tasks: {', '.join(ALL_TASKS)}")
            return
        
        output_dir = os.path.join(base_dir, args.task)
        fetch_labbench_task(args.task, output_dir)


if __name__ == "__main__":
    main()
