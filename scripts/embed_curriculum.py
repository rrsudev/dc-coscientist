"""
Embed curriculum texts into a CSV for use as the SFT memory bank.

Processes specified .txt, .pdf, and/or .json files from curriculum_texts/
into overlapping chunks and embeds them with sentence-transformers all-MiniLM-L6-v2.

Supported .json format: {"papers": {"<doi>": {"full_text": "<str|null>", ...}}}
Papers without full_text are skipped.

Usage:
    # All files in curriculum_texts/ (default behaviour)
    python scripts/embed_curriculum.py --output embeddings/curriculum_embeddings.csv

    # Specific files only
    python scripts/embed_curriculum.py \
        --files LitQA2_Source_Papers.json \
        --output embeddings/curriculum_LitQA2.csv

    python scripts/embed_curriculum.py \
        --files SeqQA_Molecular_Biology.txt \
        --output embeddings/curriculum_SeqQA.csv

    python scripts/embed_curriculum.py \
        --files CloningScenarios_Addgene_CRISPR_Guide.pdf CloningScenarios_Enzymatic_Assembly.pdf CloningScenarios_PloS_ONE.pdf \
        --output embeddings/curriculum_CloningScenarios.csv

Output CSV columns: text, embedding
"""

import argparse
import json
from pathlib import Path

import pandas as pd

CURRICULUM_DIR = Path("curriculum_texts")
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


def extract_json_records(path: Path) -> list:
    """
    Extract (source_label, text) pairs from a full-text JSON file.
    Format: {"papers": {"<doi>": {"full_text": "<str|null>", ...}}}
    Returns one record per paper that has non-null full_text.
    """
    with open(path) as f:
        data = json.load(f)
    papers = data.get("papers", {})
    records = []
    skipped = 0
    for doi, paper in papers.items():
        full_text = paper.get("full_text")
        if not full_text or not full_text.strip():
            skipped += 1
            continue
        records.append({"source": f"{path.name}::{doi}", "text": full_text})
    print(f"  → {len(records)} papers with text, {skipped} skipped (no full text)")
    return records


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
    parser = argparse.ArgumentParser(description="Embed curriculum files into a retrieval CSV")
    parser.add_argument(
        "--files", nargs="+", default=None,
        help="Specific filenames from curriculum_texts/ to embed (default: all .txt/.pdf/.json files)"
    )
    parser.add_argument(
        "--output", type=str, default="embeddings/curriculum_embeddings.csv",
        help="Output CSV path (default: embeddings/curriculum_embeddings.csv)"
    )
    args = parser.parse_args()

    output_csv = Path(args.output)

    if args.files:
        files = [CURRICULUM_DIR / f for f in args.files]
        missing = [f for f in files if not f.exists()]
        if missing:
            for m in missing:
                print(f"ERROR: file not found: {m}")
            raise SystemExit(1)
    else:
        files = sorted(
            f for f in CURRICULUM_DIR.iterdir()
            if f.suffix in (".txt", ".pdf", ".json") and not f.name.startswith(".")
        )

    print(f"Processing {len(files)} file(s) → {output_csv}")
    for f in files:
        print(f"  {f.name}")

    all_records = []
    for f in files:
        print(f"\nProcessing: {f.name}")

        if f.suffix == ".json":
            json_records = extract_json_records(f)
            for rec in json_records:
                for chunk in chunk_text(rec["text"]):
                    if chunk.strip():
                        all_records.append({"source": rec["source"], "text": chunk})
            total_chunks = sum(len(chunk_text(r["text"])) for r in json_records)
            print(f"  → {total_chunks} total chunks from {len(json_records)} papers")
            continue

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

    output_csv.parent.mkdir(exist_ok=True)
    df = pd.DataFrame({
        "text": texts,
        "embedding": [json.dumps(e.tolist()) for e in embeddings],
    })
    df.to_csv(output_csv, index=False)

    print(f"\nSaved {len(df)} embeddings → {output_csv}")
    print(f"Embedding dim: {len(embeddings[0])}")
    print("\nPer-source breakdown:")
    sources = [r["source"] for r in all_records]
    for src in sorted(set(sources)):
        print(f"  {src}: {sources.count(src)} chunks")


if __name__ == "__main__":
    main()
