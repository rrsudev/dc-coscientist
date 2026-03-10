"""
Embed curriculum texts into a CSV for use as the SFT memory bank.

Processes all .txt and .pdf files in curriculum_texts/ into overlapping
chunks and embeds them with sentence-transformers all-MiniLM-L6-v2.

Output: embeddings/curriculum_embeddings.csv
  columns: text, embedding
"""

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

CURRICULUM_DIR = Path("curriculum_texts")
OUTPUT_CSV = Path("embeddings/curriculum_embeddings.csv")
CHUNK_SIZE = 400  # words per chunk
OVERLAP = 50      # word overlap between chunks


def extract_text(path: Path) -> str:
    if path.suffix == ".txt":
        return path.read_text(errors="ignore")
    elif path.suffix == ".pdf":
        import fitz
        doc = fitz.open(str(path))
        return "\n\n".join(page.get_text() for page in doc)
    return ""


def chunk_text(text: str) -> list:
    words = text.split()
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - OVERLAP
    return chunks


def main():
    all_records = []
    files = [
        f for f in sorted(CURRICULUM_DIR.iterdir())
        if f.suffix in (".txt", ".pdf") and not f.name.startswith(".")
    ]

    print(f"Found {len(files)} curriculum files:")
    for f in files:
        print(f"  {f.name}")

    for f in files:
        print(f"\nProcessing: {f.name}")
        raw = extract_text(f)
        if not raw.strip():
            print(f"  WARNING: no text extracted from {f.name}")
            continue
        chunks = chunk_text(raw)
        print(f"  → {len(raw.split())} words → {len(chunks)} chunks")
        for chunk in chunks:
            if chunk.strip():
                all_records.append({"source": f.name, "text": chunk})

    print(f"\nTotal segments to embed: {len(all_records)}")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = [r["text"] for r in all_records]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)

    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    df = pd.DataFrame({
        "text": texts,
        "embedding": [json.dumps(e.tolist()) for e in embeddings],
    })
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved {len(df)} embeddings → {OUTPUT_CSV}")
    print(f"Embedding dim: {len(embeddings[0])}")
    print("\nPer-source breakdown:")
    sources = [r["source"] for r in all_records]
    for src in sorted(set(sources)):
        print(f"  {src}: {sources.count(src)} chunks")


if __name__ == "__main__":
    main()
