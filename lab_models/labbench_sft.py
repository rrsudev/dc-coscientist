"""
Supervised Fine-Tuning (SFT) stage for memory-augmented LAB-Bench QA.

Goal
----
Train a small classifier over frozen embeddings so that the model learns to
use retrieved memory entries M_k when answering LAB-Bench multiple-choice
questions. This serves as a supervised pretraining stage before GRPO.

High-level design
-----------------
* Inputs:
    - LAB-Bench question x (with choices) from load_from_disk("data/LABBench/...")
    - Top-k retrieved memory entries M_k from an external memory bank
      (implemented via `LitQA2EmbeddingMemory` using embedding similarity).

* Model:
    - A lightweight MLP classifier that operates on:
          state = f(x, M_k)  =  [q_emb, mean(mem_embs), |M_k| / scale]
      where embeddings come from a frozen embedding model (precomputed CSV).

* Objective:
    - Cross-entropy loss to predict the correct answer letter y.

* Baseline:
    - For comparison, evaluation can be run with k = 0 (no memory; only x),
      showing the effect of memory augmentation.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset, random_split

from labbench_litqa2_components import LitQA2EmbeddingMemory, make_litqa2_state_encoder


# ============================================================
# 1. Configuration and label utilities
# ============================================================


@dataclass
class SFTConfig:
    """
    Configuration for supervised fine-tuning on LAB-Bench.
    """

    dataset_path: str = "data/LABBench/LitQA2"
    embeddings_csv: str = "embeddings/LABBench_LitQA2.csv"
    top_k_memory: int = 3
    batch_size: int = 64
    num_epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 512
    val_split_ratio: float = 0.1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path: str = "checkpoints/labbench_sft_litqa2.pt"
    log_interval: int = 50


def answer_letter_to_index(letter: str) -> int:
    """
    Map answer letter (e.g., "A", "(B)", "b") to a zero-based index.
    """
    if not letter:
        raise ValueError("Empty answer letter.")
    # Strip parentheses and whitespace
    letter = letter.strip().upper()
    if letter.startswith("(") and letter.endswith(")"):
        letter = letter[1:-1].strip()
    # Take first character (A, B, C, ...)
    c = letter[0]
    if not ("A" <= c <= "Z"):
        raise ValueError(f"Unexpected answer format: {letter}")
    return ord(c) - ord("A")


def num_classes_from_targets(targets: List[str]) -> int:
    """
    Infer number of answer classes from the set of target letters.
    """
    indices = sorted({answer_letter_to_index(t) for t in targets})
    return indices[-1] + 1


# ============================================================
# 2. Dataset wrapping LAB-Bench + memory retrieval
# ============================================================


class LABBenchSFTDataset(Dataset):
    """
    Dataset that:
        - loads LAB-Bench inputs/targets from disk,
        - retrieves top-k memory entries for each question,
        - encodes (x, M_k) into a feature vector using a state encoder.
    """

    def __init__(
        self,
        dataset_path: str,
        memory_bank: LitQA2EmbeddingMemory,
        top_k_memory: int,
    ) -> None:
        super().__init__()
        self.raw_dataset = load_from_disk(dataset_path)
        self.inputs: List[str] = self.raw_dataset["input"]
        self.targets: List[str] = self.raw_dataset["target"]

        self.memory_bank = memory_bank
        self.top_k_memory = top_k_memory
        self.state_encoder = make_litqa2_state_encoder(memory_bank)

        self.num_classes = num_classes_from_targets(self.targets)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        question = self.inputs[idx]
        target_letter = self.targets[idx]

        # Retrieve top-k relevant memory entries
        memory_entries = self.memory_bank.retrieve_top_k(question, self.top_k_memory)

        # Encode state (x, M_k) -> feature vector
        state_vec = self.state_encoder(question, memory_entries)  # np.ndarray

        x = torch.from_numpy(state_vec.astype(np.float32))
        y = torch.tensor(answer_letter_to_index(target_letter), dtype=torch.long)
        return x, y


# ============================================================
# 3. Model: simple MLP classifier over frozen embeddings
# ============================================================


class SFTClassifier(nn.Module):
    """
    MLP classifier over state embeddings f(x, M_k).

    This is intentionally small; the heavy lifting is done by the frozen
    embedding model used to create `LitQA2EmbeddingMemory`.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# 4. Training + evaluation loop
# ============================================================


def train_sft(config: SFTConfig) -> dict:
    """
    Run supervised fine-tuning for LAB-Bench LitQA2.

    Returns:
        A dict containing training/validation metrics and paths.
    """
    device = torch.device(config.device)

    # 1. Build memory bank and dataset
    memory_bank = LitQA2EmbeddingMemory.from_csv(config.embeddings_csv)
    full_dataset = LABBenchSFTDataset(
        dataset_path=config.dataset_path,
        memory_bank=memory_bank,
        top_k_memory=config.top_k_memory,
    )

    # Derive input dimension from state encoder
    sample_x, _ = full_dataset[0]
    input_dim = sample_x.shape[0]
    num_classes = full_dataset.num_classes

    # Train/validation split
    val_size = max(1, int(len(full_dataset) * config.val_split_ratio))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False, drop_last=False
    )

    # 2. Model, optimizer, loss
    model = SFTClassifier(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        num_classes=num_classes,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    global_step = 0

    for epoch in range(config.num_epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=-1)
            running_correct += (preds == y).sum().item()
            running_total += x.size(0)
            global_step += 1

            if global_step % config.log_interval == 0:
                avg_loss = running_loss / max(1, running_total)
                avg_acc = running_correct / max(1, running_total)
                print(
                    f"[Epoch {epoch+1}/{config.num_epochs} | "
                    f"Step {global_step}] "
                    f"Train loss: {avg_loss:.4f}, acc: {avg_acc:.4f}"
                )

        # Validation
        val_loss, val_acc = evaluate_sft(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch+1} validation: loss={val_loss:.4f}, acc={val_acc:.4f}"
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt = {
                "model_state_dict": model.state_dict(),
                "config": config.__dict__,
                "input_dim": input_dim,
                "num_classes": num_classes,
            }
            os.makedirs(os.path.dirname(config.checkpoint_path), exist_ok=True)
            torch.save(ckpt, config.checkpoint_path)
            print(f"Saved best checkpoint to {config.checkpoint_path}")

    return {
        "best_val_acc": best_val_acc,
        "checkpoint_path": config.checkpoint_path,
        "input_dim": input_dim,
        "num_classes": num_classes,
    }


def evaluate_sft(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate SFT model on a dataset.

    Returns:
        (avg_loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=-1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

    avg_loss = total_loss / max(1, total_samples)
    acc = total_correct / max(1, total_samples)
    return avg_loss, acc


# ============================================================
# 5. Baseline comparison: with vs. without memory
# ============================================================


class LABBenchSFTDatasetNoMemory(LABBenchSFTDataset):
    """
    Variant of LABBenchSFTDataset that *does not* include memory entries.
    It encodes only the question x (M_k is empty), to serve as a baseline.
    """

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        question = self.inputs[idx]
        target_letter = self.targets[idx]

        memory_entries: List[str] = []  # no memory
        state_vec = self.state_encoder(question, memory_entries)

        x = torch.from_numpy(state_vec.astype(np.float32))
        y = torch.tensor(answer_letter_to_index(target_letter), dtype=torch.long)
        return x, y


def evaluate_with_and_without_memory(
    config: SFTConfig,
    checkpoint_path: str | None = None,
) -> dict:
    """
    Evaluate a trained SFT model on:
        (1) memory-augmented inputs (x, M_k)
        (2) question-only inputs (x, empty M_k)

    to quantify the benefit of memory.
    """
    device = torch.device(config.device)
    memory_bank = LitQA2EmbeddingMemory.from_csv(config.embeddings_csv)

    # Memory-augmented dataset
    ds_with_mem = LABBenchSFTDataset(
        dataset_path=config.dataset_path,
        memory_bank=memory_bank,
        top_k_memory=config.top_k_memory,
    )
    ds_no_mem = LABBenchSFTDatasetNoMemory(
        dataset_path=config.dataset_path,
        memory_bank=memory_bank,
        top_k_memory=0,
    )

    loader_with_mem = DataLoader(
        ds_with_mem, batch_size=config.batch_size, shuffle=False
    )
    loader_no_mem = DataLoader(
        ds_no_mem, batch_size=config.batch_size, shuffle=False
    )

    # Load model
    if checkpoint_path is None:
        checkpoint_path = config.checkpoint_path
    ckpt = torch.load(checkpoint_path, map_location=device)
    input_dim = ckpt["input_dim"]
    num_classes = ckpt["num_classes"]

    model = SFTClassifier(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.CrossEntropyLoss()

    loss_with_mem, acc_with_mem = evaluate_sft(
        model, loader_with_mem, criterion, device
    )
    loss_no_mem, acc_no_mem = evaluate_sft(
        model, loader_no_mem, criterion, device
    )

    print(
        f"SFT evaluation (with memory):   loss={loss_with_mem:.4f}, acc={acc_with_mem:.4f}"
    )
    print(
        f"SFT evaluation (no memory):     loss={loss_no_mem:.4f}, acc={acc_no_mem:.4f}"
    )

    return {
        "with_memory": {"loss": loss_with_mem, "accuracy": acc_with_mem},
        "no_memory": {"loss": loss_no_mem, "accuracy": acc_no_mem},
    }


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Supervised Fine-Tuning for LAB-Bench LitQA2 with memory."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="data/LABBench/LitQA2",
        help="Path to LAB-Bench dataset (load_from_disk format).",
    )
    parser.add_argument(
        "--embeddings_csv",
        type=str,
        default="embeddings/LABBench_LitQA2.csv",
        help="CSV file with precomputed embeddings (input, embedding).",
    )
    parser.add_argument(
        "--top_k_memory",
        type=int,
        default=3,
        help="Number of memory entries M_k to retrieve per question.",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/labbench_sft_litqa2.pt",
        help="Where to save the SFT checkpoint.",
    )
    parser.add_argument(
        "--evaluate_only",
        action="store_true",
        help="Skip training and only run evaluation with/without memory.",
    )

    args = parser.parse_args()

    cfg = SFTConfig(
        dataset_path=args.dataset_path,
        embeddings_csv=args.embeddings_csv,
        top_k_memory=args.top_k_memory,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint_path,
    )

    if not args.evaluate_only:
        train_stats = train_sft(cfg)
        print("Training finished:", train_stats)

    eval_stats = evaluate_with_and_without_memory(cfg, checkpoint_path=cfg.checkpoint_path)
    print("Evaluation summary:", eval_stats)

