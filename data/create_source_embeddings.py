"""
Create embeddings from fetched LitQA2 source papers.

This script takes the output from fetch_litqa2_sources.py and creates
embeddings compatible with the SFT pipeline.

Usage:
    python create_source_embeddings.py --input litqa2_sources.json --output ../embeddings/LABBench_LitQA2_sources.csv
"""

import argparse
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def chunk_text(text: str, max_tokens: int = 400, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks for better retrieval.
    
    Uses simple word-based splitting. For more accurate tokenization,
    consider using tiktoken or the actual model's tokenizer.
    """
    words = text.split()
    
    if len(words) <= max_tokens:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        
        if end >= len(words):
            break
        
        start = end - overlap
    
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Create embeddings from source papers")
    parser.add_argument(
        "--input",
        default="litqa2_sources.json",
        help="Input JSON from fetch_litqa2_sources.py"
    )
    parser.add_argument(
        "--output",
        default="../embeddings/LABBench_LitQA2_sources.csv",
        help="Output embeddings CSV"
    )
    parser.add_argument(
        "--chunk",
        action="store_true",
        help="Split long papers into chunks"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Max words per chunk (default: 400)"
    )
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="Use OpenAI embeddings (requires OPENAI_API_KEY)"
    )
    args = parser.parse_args()
    
    # Load source papers
    print(f"Loading papers from {args.input}...")
    with open(args.input) as f:
        data = json.load(f)
    
    papers = data["papers"]
    print(f"Loaded {len(papers)} papers")
    
    # Prepare texts for embedding
    texts = []
    metadata = []
    
    for doi, paper in papers.items():
        # Combine title and abstract
        content_parts = []
        
        if paper.get("title"):
            content_parts.append(paper["title"])
        
        if paper.get("abstract"):
            content_parts.append(paper["abstract"])
        
        if paper.get("full_text"):
            content_parts.append(paper["full_text"])
        
        if not content_parts:
            continue
        
        full_text = "\n\n".join(content_parts)
        
        if args.chunk:
            chunks = chunk_text(full_text, max_tokens=args.chunk_size)
            for i, chunk in enumerate(chunks):
                texts.append(chunk)
                metadata.append({
                    "doi": doi,
                    "chunk_id": i,
                    "total_chunks": len(chunks),
                    "question_ids": paper.get("question_ids", []),
                    "title": paper.get("title", ""),
                })
        else:
            texts.append(full_text)
            metadata.append({
                "doi": doi,
                "question_ids": paper.get("question_ids", []),
                "title": paper.get("title", ""),
            })
    
    print(f"Prepared {len(texts)} text segments for embedding")
    
    # Generate embeddings
    if args.use_openai:
        print("Generating embeddings with OpenAI...")
        from openai import OpenAI
        
        client = OpenAI()
        embeddings = []
        batch_size = 100
        
        for i in tqdm(range(0, len(texts), batch_size)):
            batch = texts[i:i+batch_size]
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch
            )
            for item in response.data:
                embeddings.append(item.embedding)
    else:
        print("Generating embeddings with sentence-transformers (local)...")
        from sentence_transformers import SentenceTransformer
        
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, show_progress_bar=True)
        embeddings = [e.tolist() for e in embeddings]
    
    # Save to CSV
    df = pd.DataFrame({
        "text": texts,
        "embedding": [json.dumps(e) for e in embeddings],
        "metadata": [json.dumps(m) for m in metadata],
    })
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} embeddings to {output_path}")
    
    # Print stats
    print("\n" + "="*60)
    print("EMBEDDING STATS")
    print("="*60)
    print(f"Total segments: {len(df)}")
    print(f"Embedding dim: {len(embeddings[0])}")
    if args.chunk:
        unique_papers = len(set(m["doi"] for m in metadata))
        print(f"Unique papers: {unique_papers}")
        print(f"Avg chunks per paper: {len(df) / unique_papers:.1f}")


if __name__ == "__main__":
    main()
