#!/usr/bin/env python3
"""
Build an improved passage corpus for LitQA2 retrieval.

This script combines:
1. Full paper text (chunked) from litqa2_full_text.json
2. Abstracts from litqa2_sources.json (fallback)
3. Gold key_passages from litqa2_full.json (guaranteed relevant)

The result is a much richer corpus than the 194-passage key_passages-only CSV.

Usage:
    python build_litqa2_corpus.py --output ../embeddings/LABBench_LitQA2_rich.csv
    
    # With OpenAI embeddings (recommended for better retrieval):
    python build_litqa2_corpus.py --use-openai --output ../embeddings/LABBench_LitQA2_rich.csv
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm


def chunk_text(text: str, max_words: int = 300, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks for better retrieval.
    
    Uses word-based splitting with overlap to ensure context continuity.
    """
    words = text.split()
    
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    
    chunks = []
    start = 0
    
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        
        if end >= len(words):
            break
        
        start = end - overlap
    
    return chunks


def load_data():
    """Load all source data files."""
    script_dir = Path(__file__).parent
    
    # Full text papers
    full_text_path = script_dir.parent / "litqa2_full_text.json"
    if full_text_path.exists():
        with open(full_text_path) as f:
            full_text_data = json.load(f)
    else:
        print(f"Warning: {full_text_path} not found")
        full_text_data = {"results": {}}
    
    # Abstracts and titles
    sources_path = script_dir.parent / "litqa2_sources.json"
    if sources_path.exists():
        with open(sources_path) as f:
            sources_data = json.load(f)
    else:
        print(f"Warning: {sources_path} not found")
        sources_data = {"papers": {}}
    
    # Questions with key_passages
    questions_path = script_dir / "litqa2_full.json"
    if questions_path.exists():
        with open(questions_path) as f:
            questions = json.load(f)
    else:
        print(f"Warning: {questions_path} not found")
        questions = []
    
    return full_text_data, sources_data, questions


def extract_doi(source_url: str) -> Optional[str]:
    """Extract DOI from a source URL."""
    if not source_url:
        return None
    # Handle both https://doi.org/X and just X
    if "doi.org/" in source_url:
        return source_url.split("doi.org/")[-1]
    return source_url


def build_corpus(
    full_text_data: dict,
    sources_data: dict,
    questions: list,
    chunk_size: int = 300,
    overlap: int = 50,
    include_key_passages: bool = True,
) -> tuple[list[str], list[dict]]:
    """
    Build the passage corpus from all available sources.
    
    Returns:
        texts: List of passage strings
        metadata: List of metadata dicts for each passage
    """
    texts = []
    metadata = []
    seen_texts = set()  # Avoid duplicates
    
    full_texts = full_text_data.get("results", {})
    papers = sources_data.get("papers", {})
    
    # Track which DOIs we've processed
    processed_dois = set()
    
    print("Processing papers with full text...")
    for doi, paper in tqdm(full_texts.items()):
        full_text = paper.get("full_text")
        if not full_text:
            continue
        
        processed_dois.add(doi)
        
        # Chunk the full text
        chunks = chunk_text(full_text, max_words=chunk_size, overlap=overlap)
        
        for i, chunk in enumerate(chunks):
            if chunk in seen_texts:
                continue
            seen_texts.add(chunk)
            
            texts.append(chunk)
            metadata.append({
                "doi": doi,
                "source_type": "full_text",
                "chunk_id": i,
                "total_chunks": len(chunks),
            })
    
    print(f"  Added {len(texts)} chunks from {len(processed_dois)} full-text papers")
    
    # Add abstracts for papers without full text
    print("Processing papers with abstracts only...")
    abstract_count = 0
    for doi, paper in tqdm(papers.items()):
        if doi in processed_dois:
            continue  # Already have full text
        
        abstract = paper.get("abstract")
        title = paper.get("title", "")
        
        if not abstract:
            continue
        
        processed_dois.add(doi)
        
        # Combine title + abstract
        content = f"{title}\n\n{abstract}" if title else abstract
        
        # Chunk if needed (though abstracts are usually short)
        chunks = chunk_text(content, max_words=chunk_size, overlap=overlap)
        
        for i, chunk in enumerate(chunks):
            if chunk in seen_texts:
                continue
            seen_texts.add(chunk)
            
            texts.append(chunk)
            metadata.append({
                "doi": doi,
                "source_type": "abstract",
                "chunk_id": i,
                "total_chunks": len(chunks),
            })
            abstract_count += 1
    
    print(f"  Added {abstract_count} abstract passages")
    
    # Add gold key_passages (one per question)
    if include_key_passages:
        print("Adding gold key_passages...")
        key_passage_count = 0
        for q in tqdm(questions):
            key_passage = q.get("key_passage")
            if not key_passage or key_passage in seen_texts:
                continue
            
            seen_texts.add(key_passage)
            texts.append(key_passage)
            
            # Extract DOI from question sources
            sources = q.get("sources", [])
            doi = extract_doi(sources[0]) if sources else None
            
            metadata.append({
                "doi": doi,
                "source_type": "key_passage",
                "question_id": q.get("question_id"),
                "chunk_id": 0,
                "total_chunks": 1,
            })
            key_passage_count += 1
        
        print(f"  Added {key_passage_count} gold key_passages")
    
    print(f"\nTotal corpus size: {len(texts)} passages")
    return texts, metadata


def embed_texts(texts: list[str], use_openai: bool = False) -> list[list[float]]:
    """Generate embeddings for all texts."""
    if use_openai:
        print("Generating embeddings with OpenAI text-embedding-3-small...")
        from openai import OpenAI
        
        client = OpenAI()
        embeddings = []
        batch_size = 100
        
        for i in tqdm(range(0, len(texts), batch_size)):
            batch = texts[i:i+batch_size]
            # Truncate very long texts (OpenAI has 8191 token limit)
            batch = [t[:30000] for t in batch]
            
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch
            )
            for item in response.data:
                embeddings.append(item.embedding)
        
        return embeddings
    else:
        print("Generating embeddings with sentence-transformers (all-MiniLM-L6-v2)...")
        from sentence_transformers import SentenceTransformer
        
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, show_progress_bar=True)
        return [e.tolist() for e in embeddings]


def main():
    parser = argparse.ArgumentParser(
        description="Build rich passage corpus for LitQA2 retrieval"
    )
    parser.add_argument(
        "--output",
        default="../embeddings/LABBench_LitQA2_rich.csv",
        help="Output CSV path"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        help="Max words per chunk (default: 300)"
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Overlap words between chunks (default: 50)"
    )
    parser.add_argument(
        "--use-openai",
        action="store_true",
        help="Use OpenAI embeddings (requires OPENAI_API_KEY)"
    )
    parser.add_argument(
        "--no-key-passages",
        action="store_true",
        help="Don't include gold key_passages (for testing retrieval difficulty)"
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("Building LitQA2 Rich Passage Corpus")
    print("=" * 60)
    
    # Load data
    full_text_data, sources_data, questions = load_data()
    
    # Build corpus
    texts, metadata = build_corpus(
        full_text_data,
        sources_data,
        questions,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        include_key_passages=not args.no_key_passages,
    )
    
    if not texts:
        print("ERROR: No passages to embed!")
        return
    
    # Generate embeddings
    embeddings = embed_texts(texts, use_openai=args.use_openai)
    
    # Save to CSV
    df = pd.DataFrame({
        "text": texts,
        "embedding": [json.dumps(e) for e in embeddings],
        "metadata": [json.dumps(m) for m in metadata],
    })
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    # Print stats
    print("\n" + "=" * 60)
    print("CORPUS STATS")
    print("=" * 60)
    print(f"Total passages: {len(df)}")
    print(f"Embedding dim: {len(embeddings[0])}")
    
    # Breakdown by source type
    source_types = {}
    for m in metadata:
        st = m.get("source_type", "unknown")
        source_types[st] = source_types.get(st, 0) + 1
    
    print("\nBy source type:")
    for st, count in sorted(source_types.items()):
        print(f"  {st}: {count}")
    
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
