"""
Fetch source paper content for LitQA2 questions.

This script:
1. Loads LitQA2 from HuggingFace
2. Extracts DOIs from the `sources` column
3. Fetches paper abstracts and metadata from Semantic Scholar API
4. Optionally fetches full text from open access sources
5. Saves the content in a format compatible with the embedding pipeline

Usage:
    python fetch_litqa2_sources.py --output sources_corpus.json
    python fetch_litqa2_sources.py --output sources_corpus.json --full-text
"""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import requests
from tqdm import tqdm


@dataclass
class PaperContent:
    """Extracted content from a source paper."""
    doi: str
    title: str
    abstract: str
    authors: List[str]
    year: Optional[int]
    venue: Optional[str]
    full_text: Optional[str] = None
    sections: Optional[Dict[str, str]] = None
    question_ids: List[str] = None  # Which LitQA2 questions reference this paper


def extract_doi(url: str) -> Optional[str]:
    """Extract DOI from a URL or DOI string."""
    if not url:
        return None
    
    # Handle direct DOI format
    if url.startswith("10."):
        return url
    
    # Handle doi.org URLs
    doi_match = re.search(r'doi\.org/(10\.\d+/[^\s]+)', url)
    if doi_match:
        return doi_match.group(1)
    
    # Handle other URL formats
    doi_match = re.search(r'(10\.\d+/[^\s\'"<>]+)', url)
    if doi_match:
        return doi_match.group(1).rstrip('.,;')
    
    return None


def fetch_from_semantic_scholar(doi: str, include_full_text: bool = False) -> Optional[PaperContent]:
    """
    Fetch paper content from Semantic Scholar API.
    
    API docs: https://api.semanticscholar.org/api-docs/
    Rate limit: 100 requests per 5 minutes for unauthenticated
    """
    base_url = "https://api.semanticscholar.org/graph/v1/paper"
    
    # Fields to request
    fields = "title,abstract,authors,year,venue,publicationDate"
    if include_full_text:
        fields += ",openAccessPdf"
    
    url = f"{base_url}/DOI:{quote(doi, safe='')}?fields={fields}"
    
    try:
        response = requests.get(url, timeout=30)
        
        if response.status_code == 404:
            return None
        elif response.status_code == 429:
            # Rate limited - don't retry, just return None (CrossRef fallback will handle it)
            return None
        
        response.raise_for_status()
        data = response.json()
        
        authors = [a.get("name", "") for a in data.get("authors", [])]
        
        content = PaperContent(
            doi=doi,
            title=data.get("title", ""),
            abstract=data.get("abstract", ""),
            authors=authors,
            year=data.get("year"),
            venue=data.get("venue"),
            question_ids=[],
        )
        
        return content
        
    except requests.RequestException as e:
        print(f"  Error fetching {doi}: {e}")
        return None


def fetch_from_crossref(doi: str) -> Optional[PaperContent]:
    """
    Fetch paper metadata from CrossRef API as fallback.
    
    API docs: https://api.crossref.org/swagger-ui/index.html
    """
    url = f"https://api.crossref.org/works/{quote(doi, safe='')}"
    
    headers = {
        "User-Agent": "LABBench-Fetcher/1.0 (mailto:research@example.com)"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=30)
        
        if response.status_code == 404:
            return None
        
        response.raise_for_status()
        data = response.json().get("message", {})
        
        # Extract authors
        authors = []
        for author in data.get("author", []):
            name_parts = []
            if author.get("given"):
                name_parts.append(author["given"])
            if author.get("family"):
                name_parts.append(author["family"])
            if name_parts:
                authors.append(" ".join(name_parts))
        
        # Extract year
        year = None
        if "published-print" in data:
            year = data["published-print"].get("date-parts", [[None]])[0][0]
        elif "published-online" in data:
            year = data["published-online"].get("date-parts", [[None]])[0][0]
        
        # Extract abstract (CrossRef sometimes has it)
        abstract = data.get("abstract", "")
        # Clean HTML tags from abstract
        abstract = re.sub(r'<[^>]+>', '', abstract)
        
        content = PaperContent(
            doi=doi,
            title=data.get("title", [""])[0] if data.get("title") else "",
            abstract=abstract,
            authors=authors,
            year=year,
            venue=data.get("container-title", [""])[0] if data.get("container-title") else None,
            question_ids=[],
        )
        
        return content
        
    except requests.RequestException as e:
        print(f"  CrossRef error for {doi}: {e}")
        return None


def fetch_paper_content(doi: str, include_full_text: bool = False, prefer_crossref: bool = True) -> Optional[PaperContent]:
    """
    Fetch paper content, trying multiple sources.
    
    Args:
        doi: The DOI to fetch
        include_full_text: Whether to try fetching full text
        prefer_crossref: If True, use CrossRef first (no rate limits), then S2 for abstracts
    """
    if prefer_crossref:
        # CrossRef first - no strict rate limits
        content = fetch_from_crossref(doi)
        
        # If no abstract from CrossRef, try Semantic Scholar
        if content and not content.abstract:
            s2_content = fetch_from_semantic_scholar(doi, include_full_text)
            if s2_content and s2_content.abstract:
                content.abstract = s2_content.abstract
        elif not content:
            # CrossRef failed entirely, try S2
            content = fetch_from_semantic_scholar(doi, include_full_text)
        
        return content
    else:
        # Original behavior: Semantic Scholar first
        content = fetch_from_semantic_scholar(doi, include_full_text)
        
        if content and content.abstract:
            return content
        
        crossref_content = fetch_from_crossref(doi)
        
        if crossref_content:
            if content:
                if not content.abstract and crossref_content.abstract:
                    content.abstract = crossref_content.abstract
                if not content.title and crossref_content.title:
                    content.title = crossref_content.title
                return content
            return crossref_content
        
        return content


def format_paper_for_embedding(paper: PaperContent) -> str:
    """Format paper content for embedding/retrieval."""
    parts = []
    
    if paper.title:
        parts.append(f"Title: {paper.title}")
    
    if paper.authors:
        parts.append(f"Authors: {', '.join(paper.authors[:5])}")
        if len(paper.authors) > 5:
            parts[-1] += f" et al."
    
    if paper.year:
        parts.append(f"Year: {paper.year}")
    
    if paper.venue:
        parts.append(f"Published in: {paper.venue}")
    
    if paper.abstract:
        parts.append(f"\nAbstract: {paper.abstract}")
    
    if paper.full_text:
        parts.append(f"\nFull Text:\n{paper.full_text}")
    
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Fetch LitQA2 source papers")
    parser.add_argument(
        "--output", 
        default="litqa2_sources.json",
        help="Output JSON file path"
    )
    parser.add_argument(
        "--output-corpus",
        default="litqa2_source_corpus.txt",
        help="Output corpus file (one paper per section, for embedding)"
    )
    parser.add_argument(
        "--full-text",
        action="store_true",
        help="Attempt to fetch full text (slower, may have limited success)"
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.5,
        help="Seconds between API requests (default: 0.5)"
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Maximum number of papers to fetch (for testing)"
    )
    parser.add_argument(
        "--prefer-s2",
        action="store_true",
        help="Prefer Semantic Scholar (better abstracts but strict rate limits)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file (skip already fetched DOIs)"
    )
    args = parser.parse_args()
    
    # Load LitQA2 from HuggingFace
    print("Loading LitQA2 from HuggingFace...")
    from datasets import load_dataset
    dataset = load_dataset("futurehouse/lab-bench", "LitQA2")
    
    # Collect all unique DOIs and map them to questions
    print("Extracting DOIs from sources...")
    doi_to_questions: Dict[str, List[str]] = {}
    
    for i, example in enumerate(dataset["train"]):
        question_id = f"litqa2_{i:04d}"
        sources = example.get("sources", [])
        
        if not sources:
            continue
            
        for source in sources:
            doi = extract_doi(source)
            if doi:
                if doi not in doi_to_questions:
                    doi_to_questions[doi] = []
                doi_to_questions[doi].append(question_id)
    
    print(f"Found {len(doi_to_questions)} unique DOIs from {len(dataset['train'])} questions")
    
    # Load existing data if resuming
    papers: Dict[str, PaperContent] = {}
    failed_dois = []
    
    if args.resume and Path(args.output).exists():
        print(f"Resuming from {args.output}...")
        with open(args.output) as f:
            existing = json.load(f)
        for doi, paper_data in existing.get("papers", {}).items():
            papers[doi] = PaperContent(**paper_data)
        failed_dois = existing.get("failed_dois", [])
        print(f"Loaded {len(papers)} existing papers, {len(failed_dois)} previous failures")
    
    # Determine which DOIs to fetch
    dois = list(doi_to_questions.keys())
    if args.max_papers:
        dois = dois[:args.max_papers]
        print(f"Limiting to first {args.max_papers} DOIs")
    
    # Skip already fetched
    dois_to_fetch = [d for d in dois if d not in papers]
    print(f"DOIs to fetch: {len(dois_to_fetch)} (skipping {len(dois) - len(dois_to_fetch)} already fetched)")
    
    # Fetch paper content
    prefer_crossref = not args.prefer_s2
    api_name = "Semantic Scholar" if args.prefer_s2 else "CrossRef (faster)"
    print(f"\nFetching paper content via {api_name} (rate limit: {args.rate_limit}s)...")
    
    for doi in tqdm(dois_to_fetch):
        content = fetch_paper_content(doi, include_full_text=args.full_text, prefer_crossref=prefer_crossref)
        
        if content:
            content.question_ids = doi_to_questions[doi]
            papers[doi] = content
        else:
            if doi not in failed_dois:
                failed_dois.append(doi)
        
        time.sleep(args.rate_limit)
    
    print(f"\nSuccessfully fetched: {len(papers)}/{len(dois)} papers")
    if failed_dois:
        print(f"Failed to fetch: {len(failed_dois)} DOIs")
    
    # Save JSON output
    output_path = Path(args.output)
    papers_json = {doi: asdict(paper) for doi, paper in papers.items()}
    
    with open(output_path, "w") as f:
        json.dump({
            "papers": papers_json,
            "failed_dois": failed_dois,
            "stats": {
                "total_dois": len(doi_to_questions),
                "fetched": len(papers),
                "failed": len(failed_dois),
                "with_abstract": sum(1 for p in papers.values() if p.abstract),
            }
        }, f, indent=2)
    
    print(f"Saved paper metadata to {output_path}")
    
    # Save corpus for embedding
    corpus_path = Path(args.output_corpus)
    with open(corpus_path, "w") as f:
        for doi, paper in papers.items():
            formatted = format_paper_for_embedding(paper)
            f.write(f"=== DOI: {doi} ===\n")
            f.write(f"Questions: {', '.join(paper.question_ids)}\n")
            f.write(formatted)
            f.write("\n\n" + "="*80 + "\n\n")
    
    print(f"Saved corpus to {corpus_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total unique DOIs in LitQA2: {len(doi_to_questions)}")
    print(f"Successfully fetched: {len(papers)}")
    print(f"With abstracts: {sum(1 for p in papers.values() if p.abstract)}")
    print(f"Failed: {len(failed_dois)}")
    
    if papers:
        # Show sample
        print("\nSample paper:")
        sample_doi = list(papers.keys())[0]
        sample = papers[sample_doi]
        print(f"  DOI: {sample_doi}")
        print(f"  Title: {sample.title[:80]}..." if len(sample.title) > 80 else f"  Title: {sample.title}")
        print(f"  Abstract: {sample.abstract[:150]}..." if sample.abstract and len(sample.abstract) > 150 else f"  Abstract: {sample.abstract or 'N/A'}")
        print(f"  Questions: {sample.question_ids}")


if __name__ == "__main__":
    main()
