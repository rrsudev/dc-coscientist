# SFT Variants and Ablations

This document describes the four SFT training variants and what each ablation tests.

---

## Data Tracks

Two data tracks are used, depending on retrieval setup:

| Track | Retrieval | Use For |
|-------|-----------|---------|
| **Natural** | Pure embedding retrieval (top-k from corpus) | SFT-Base, SFT-Rationale, SFT-Shuffle |
| **Oracle** | Gold key_passage injected at rank-1 + distractors | SFT-Oracle only |

**Critical:** Base, Rationale, and Shuffle must use the natural track. Oracle must use the oracle track. Mixing them corrupts the ablations.

---

## The Four SFT Variants

### SFT-Base

**What it does:** The student sees the question, answer choices, and all 3 retrieved entries in their original rank order. The assistant target is the teacher’s reasoning + answer.

**Training format:**
```
User: Question + answer choices + [1] entry1, [2] entry2, [3] entry3
Assistant: <teacher reasoning> Answer: <gold answer>
```

**What it tests:** Whether the model can learn to answer retrieval-augmented questions when entries are ordered by retrieval score, without explicit relevance labels or selection signals.

---

### SFT-Rationale

**What it does:** Same input as Base, but the assistant target includes per-entry relevance labels (relevant/not relevant) with short reasons, then reasoning and answer.

**Training format:**
```
User: Question + answer choices + [1] entry1, [2] entry2, [3] entry3
Assistant: Entry [1]: relevant — <reason>
           Entry [2]: not relevant — <reason>
           Entry [3]: relevant — <reason>
           <teacher reasoning>
           Answer: <gold answer>
```

**What it tests:** Whether training with explicit relevance labels improves selectivity (learning which entries to use) and/or accuracy. If Rationale beats Base, the model benefits from that structure.

---

### SFT-Oracle

**What it does:** The student sees only the entries the teacher used, renumbered [1], [2], ... (no unused entries). Uses the **oracle track**, where the gold passage is at rank-1.

**Training format:**
```
User: Question + answer choices + [1] gold_entry, [2] other_used_entry (only)
Assistant: <teacher reasoning> Answer: <gold answer>
```

**What it tests:** Upper bound when the model only ever sees relevant entries and the gold passage is always present. Not a realistic setting; used as a ceiling for what SFT can achieve with perfect retrieval.

---

### SFT-Shuffle

**What it does:** Same structure as Base, but entry order is shuffled (with a per-example seed). Rank no longer reflects retrieval score.

**Training format:**
```
User: Question + answer choices + [1] <random entry>, [2] <random entry>, [3] <random entry>
Assistant: <teacher reasoning> Answer: <gold answer>
```

**What it tests:** Whether Base’s behavior is driven by rank bias (e.g., overusing rank-1) versus true relevance. If Shuffle matches Base, rank is less important; if Shuffle does worse, the model was relying on rank order.

---

## Ablation Summary

| Ablation | Comparison | Question It Answers |
|----------|------------|---------------------|
| **Base vs Rationale** | Does rationale training help? | Do explicit relevance labels improve accuracy or selectivity? |
| **Base vs Shuffle** | Does rank matter? | Is the model using retrieval score via rank, or learning genuine relevance? |
| **Oracle vs others** | Upper bound | What is the best performance with ideal retrieval? |
| **All vs random** | SFT benefit | Does SFT improve over the base (untrained) model? |

---

## Evaluation Metrics

- **Accuracy:** % of eval questions answered correctly.
- **avg-k:** Average number of retrieved entries referenced in the model’s answer (max 3). Lower = more selective.
- **Selectivity:** Spearman correlation between “cosine similarity of dropped entries” and “correctness.” Positive = tends to drop less relevant entries; needs ≥20 examples with dropped entries to be valid.

---

## Outputs

- **Checkpoints:** `checkpoints/sft_base`, `checkpoints/sft_rationale`, `checkpoints/sft_shuffle`, `checkpoints/sft_oracle`
- **Results:** `results/sft_base.json`, etc. (accuracy, avg-k, selectivity per domain)
