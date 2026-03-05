"""
Create a proper memory bank for LitQA2 using key-passage fields.

This fetches the full LitQA2 dataset from HuggingFace which includes:
- key-passage: The source literature passage containing the answer
- sources: DOI links to the papers

The resulting embeddings can be used for memory-augmented QA.
"""

import os
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def create_memory_bank(
    output_path: str = "../embeddings/LABBench_LitQA2_passages.csv",
    use_openai: bool = False,
):
    """
    Create embeddings from LitQA2 key passages.
    
    Args:
        output_path: Where to save the embeddings CSV
        use_openai: If True, use OpenAI embeddings. Otherwise use local sentence-transformers.
    """
    from datasets import load_dataset
    
    print("Loading LitQA2 from HuggingFace...")
    dataset = load_dataset("futurehouse/lab-bench", "LitQA2")
    
    passages = []
    metadata = []
    
    for i, example in enumerate(dataset["train"]):
        passage = example.get("key-passage", "")
        if passage and passage.strip():
            passages.append(passage.strip())
            metadata.append({
                "id": example.get("id", f"litqa2_{i}"),
                "question_id": f"litqa2_{i:04d}",
                "sources": example.get("sources", []),
                "ideal_answer": example.get("ideal", ""),
            })
    
    print(f"Found {len(passages)} key passages")
    
    # Generate embeddings
    if use_openai:
        print("Generating embeddings with OpenAI...")
        from openai import OpenAI
        client = OpenAI()
        
        embeddings = []
        batch_size = 100
        
        for i in tqdm(range(0, len(passages), batch_size)):
            batch = passages[i:i+batch_size]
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
        embeddings = model.encode(passages, show_progress_bar=True)
        embeddings = [e.tolist() for e in embeddings]
    
    # Save to CSV
    df = pd.DataFrame({
        "text": passages,
        "embedding": [json.dumps(e) for e in embeddings],
        "metadata": [json.dumps(m) for m in metadata],
    })
    
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} passages with embeddings to {output_path}")
    
    return df


def preview_passages(n: int = 5):
    """Preview key passages from the dataset."""
    from datasets import load_dataset
    
    print("Loading LitQA2...")
    dataset = load_dataset("futurehouse/lab-bench", "LitQA2")
    
    print(f"\nFirst {n} key passages:\n")
    for i in range(min(n, len(dataset["train"]))):
        example = dataset["train"][i]
        print(f"[{i}] Question: {example['question'][:100]}...")
        print(f"    Answer: {example['ideal']}")
        print(f"    Key passage: {example.get('key-passage', 'N/A')}")
        print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create LitQA2 memory bank")
    parser.add_argument("--preview", action="store_true", help="Preview passages only")
    parser.add_argument("--output", default="../embeddings/LABBench_LitQA2_passages.csv")
    parser.add_argument("--openai", action="store_true", help="Use OpenAI embeddings (requires API key)")
    args = parser.parse_args()
    
    if args.preview:
        preview_passages()
    else:
        create_memory_bank(args.output, use_openai=args.openai)
