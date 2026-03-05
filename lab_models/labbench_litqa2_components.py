"""
Concrete implementations of memory_retriever, state_encoder, and answer_fn
for LAB-Bench LitQA2, wired to the Dynamic Cheatsheet framework.

This module is meant to be used together with:
  * `labbench_grpo_adapter.py`  (environment + reward + collector)
  * `grpo_pipeline.py`          (policy/value networks + GRPOAgent)

It assumes you have already created an embeddings CSV for the LitQA2 task as
described in `data/LABBench/README.md`:

    embeddings/LABBench_LitQA2.csv
        columns:
            - "input":   LAB-Bench question text with choices (used as memory text)
            - "embedding": list/JSON-encoded vector from an embedding model

Design:
  * LitQA2EmbeddingMemory:
        - loads the CSV,
        - provides cosine-similarity retrieval over past questions,
        - exposes embeddings for both queries and memory entries.

  * make_litqa2_state_encoder:
        - returns a function that encodes (question x, memory entries M_k)
          into a single vector:
              [question_embedding, mean(memory_embeddings), |M_k| / scale]

  * make_litqa2_answer_fn:
        - returns a function that uses `LanguageModel.advanced_generate`
          with the Dynamic Cheatsheet "Cumulative" approach, where the
          retrieved memory entries are concatenated into the cheatsheet.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ast
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from dynamic_cheatsheet.language_model import LanguageModel


# ============================================================
# 1. Embedding-backed memory for LitQA2
# ============================================================


@dataclass
class LitQA2EmbeddingMemory:
    """
    Simple in-memory store over embeddings CSV.

    Supports two modes:
    1. Questions mode: Stored texts are questions, retrieval finds similar questions
    2. Passages mode: Stored texts are source literature passages, queries are embedded
       dynamically to find relevant passages
    
    We treat these as "memory entries" that the retriever can surface
    as prior examples or heuristics.
    """

    texts: List[str]
    embeddings: np.ndarray  # shape [N, D]
    text_to_idx: dict
    stem_to_idx: dict = None  # Maps question stem -> idx for fuzzy lookup
    _embed_model: object = None  # Lazy-loaded sentence-transformers model for query embedding

    @classmethod
    def from_csv(cls, csv_path: str) -> "LitQA2EmbeddingMemory":
        """
        Load embeddings CSV into memory.

        The CSV is expected to have:
            - column "input" or "text"  (str) - the passage content
            - column "embedding" (stringified list or JSON array)
        
        Supports both:
            - LABBench_LitQA2.csv (questions, column "input")
            - LABBench_LitQA2_passages.csv (key passages, column "text")
        """
        df = pd.read_csv(csv_path)
        
        # Accept either "input" (old format) or "text" (new passages format)
        text_col = None
        if "text" in df.columns:
            text_col = "text"
        elif "input" in df.columns:
            text_col = "input"
        
        if text_col is None or "embedding" not in df.columns:
            raise ValueError(
                f"Expected columns ('input' or 'text') and 'embedding' in {csv_path}, "
                f"got {list(df.columns)}"
            )

        texts: List[str] = df[text_col].tolist()

        emb_list: List[np.ndarray] = []
        for raw in df["embedding"]:
            # Each embedding is stored as a list-like string; parse with ast.literal_eval
            vec = np.array(ast.literal_eval(raw), dtype=np.float32)
            emb_list.append(vec)

        embeddings = np.stack(emb_list, axis=0)
        text_to_idx = {t: i for i, t in enumerate(texts)}
        
        # Also build a question-stem-to-idx mapping for fuzzy lookup
        # The stem is the part before choices (before "\n\n(" or just first line)
        stem_to_idx = {}
        for i, t in enumerate(texts):
            # Extract question stem (before the choices block)
            if "\n\n(" in t:
                stem = t.split("\n\n(")[0].strip()
            elif "\n(" in t:
                stem = t.split("\n(")[0].strip()
            else:
                stem = t.strip()
            # Only keep first occurrence to avoid collisions
            if stem not in stem_to_idx:
                stem_to_idx[stem] = i

        return cls(texts=texts, embeddings=embeddings, text_to_idx=text_to_idx, 
                   stem_to_idx=stem_to_idx)

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Return the embedding for a given LAB-Bench input text.

        Supports both exact match and fuzzy match by question stem.
        """
        # Try exact match first
        idx = self.text_to_idx.get(text)
        if idx is not None:
            return self.embeddings[idx]
        
        # Try fuzzy match by question stem (without choices)
        if self.stem_to_idx:
            # Clean the query text
            query_stem = text.strip()
            # Try direct stem match
            idx = self.stem_to_idx.get(query_stem)
            if idx is not None:
                return self.embeddings[idx]
            # Also try matching if query has choices appended
            if "\n\n(" in query_stem:
                query_stem = query_stem.split("\n\n(")[0].strip()
            elif "\n(" in query_stem:
                query_stem = query_stem.split("\n(")[0].strip()
            idx = self.stem_to_idx.get(query_stem)
            if idx is not None:
                return self.embeddings[idx]
        
        raise KeyError(
            "Text not found in LitQA2EmbeddingMemory. Make sure you are "
            "using the same formatted 'input' strings as in the CSV."
        )

    def _embed_query(self, query_text: str) -> np.ndarray:
        """
        Embed a query dynamically using sentence-transformers.
        Used when the query is not in the stored texts (e.g., passages mode).
        """
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            # Use same model as create_litqa2_memory_bank.py
            self._embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        embedding = self._embed_model.encode([query_text], show_progress_bar=False)[0]
        return np.array(embedding, dtype=np.float32)

    def retrieve_top_k(self, query_text: str, k: int) -> List[str]:
        """
        Retrieve top-k most similar memory entries to the query, based on
        cosine similarity in embedding space.
        
        If the query is not in stored texts, it will be embedded dynamically.
        """
        if k <= 0:
            return []

        # Try to get pre-computed embedding, otherwise embed dynamically
        try:
            query_emb = self.get_embedding(query_text)  # shape [D]
            q_idx = self.text_to_idx.get(query_text, None)
        except KeyError:
            # Query not in stored texts - embed dynamically (passages mode)
            query_emb = self._embed_query(query_text)
            q_idx = None

        # Cosine similarity
        emb = self.embeddings  # [N, D]
        # Avoid divide-by-zero
        emb_norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        q_norm = np.linalg.norm(query_emb) + 1e-8
        sims = (emb @ query_emb) / (emb_norm.squeeze(-1) * q_norm)  # [N]

        # Exclude the query itself if present (check both exact and stem match)
        if q_idx is None and self.stem_to_idx:
            query_stem = query_text.strip()
            if "\n\n(" in query_stem:
                query_stem = query_stem.split("\n\n(")[0].strip()
            elif "\n(" in query_stem:
                query_stem = query_stem.split("\n(")[0].strip()
            q_idx = self.stem_to_idx.get(query_stem, None)
        if q_idx is not None:
            sims[q_idx] = -1e9

        topk = int(min(k, sims.shape[0]))
        top_indices = np.argsort(sims)[-topk:][::-1]
        return [self.texts[i] for i in top_indices]


# ============================================================
# 2. State encoder for (x, M_k)
# ============================================================


def make_litqa2_state_encoder(
    memory_bank: LitQA2EmbeddingMemory,
    mem_size_scale: float = 10.0,
) -> Callable[[str, List[str]], np.ndarray]:
    """
    Build a state encoder f(x, M_k) -> R^{2D+1} for LitQA2.

    Representation:
        state = [q_emb, mean(mem_embs), |M_k| / mem_size_scale]

    where:
        - q_emb is the embedding of the current query x,
        - mem_embs are the embeddings of each memory entry in M_k
          (if none, uses a zero vector),
        - |M_k| is the number of memory entries (not tokens), scaled.
    """

    dim = memory_bank.dim

    def encode(question: str, memory_entries: List[str]) -> np.ndarray:
        # Query embedding
        q_emb = memory_bank.get_embedding(question)  # [D]

        # Memory embeddings
        mem_vecs: List[np.ndarray] = []
        for m in memory_entries:
            try:
                mem_vecs.append(memory_bank.get_embedding(m))
            except KeyError:
                pass  # Skip entries not in memory bank

        if mem_vecs:
            mem_emb = np.mean(np.stack(mem_vecs, axis=0), axis=0)
        else:
            mem_emb = np.zeros(dim, dtype=np.float32)

        mem_size = float(len(memory_entries))
        mem_size_feature = np.array([mem_size / mem_size_scale], dtype=np.float32)

        return np.concatenate([q_emb, mem_emb, mem_size_feature], axis=0)

    return encode


# ============================================================
# 3. Answer function using Dynamic Cheatsheet
# ============================================================


def make_litqa2_answer_fn(
    *,
    model_name: str,
    generator_prompt_path: str,
    cheatsheet_prompt_path: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> Callable[[str, List[str], bool], str]:
    """
    Build an answer function y_hat = π(x, M_k) that uses Dynamic Cheatsheet.

    It uses:
        LanguageModel.advanced_generate(
            approach_name="DynamicCheatsheet_Cumulative",
            input_txt=question,
            cheatsheet=cheatsheet_from_Mk,
            ...
        )

    The retrieved memory entries M_k are concatenated into a text cheatsheet.
    The `wrote_memory` flag can optionally be used to adjust how aggressively
    we update/expand the cheatsheet (e.g., via max_num_rounds).
    """

    # Load templates once
    with open(generator_prompt_path, "r", encoding="utf-8") as f:
        generator_template = f.read()
    with open(cheatsheet_prompt_path, "r", encoding="utf-8") as f:
        cheatsheet_template = f.read()

    # Language model wrapper
    lm = LanguageModel(model_name=model_name)

    def answer_fn(question: str, memory_entries: List[str], wrote_memory: bool) -> str:
        """
        Args:
            question: LAB-Bench input text with choices.
            memory_entries: Retrieved M_k (list of texts).
            wrote_memory: Whether the policy chose to "write/update" memory.
                          Currently used to slightly increase depth when True.
        Returns:
            final_answer: Multiple-choice answer string (e.g., "A", "(B)", etc.)
        """
        cheatsheet = "\n\n".join(memory_entries) if memory_entries else "(empty)"

        # If wrote_memory is True, allow one extra round of interaction; otherwise single-shot.
        max_num_rounds = 1 if not wrote_memory else 2

        result = lm.advanced_generate(
            approach_name="DynamicCheatsheet_Cumulative",
            input_txt=question,
            cheatsheet=cheatsheet,
            generator_template=generator_template,
            cheatsheet_template=cheatsheet_template,
            temperature=temperature,
            max_tokens=max_tokens,
            max_num_rounds=max_num_rounds,
            allow_code_execution=False,
        )

        # `advanced_generate` returns a dict-like structure with "final_answer"
        final_answer = result.get("final_answer", "")
        return final_answer

    return answer_fn


__all__ = [
    "LitQA2EmbeddingMemory",
    "make_litqa2_state_encoder",
    "make_litqa2_answer_fn",
]

