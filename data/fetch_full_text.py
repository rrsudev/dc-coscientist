"""
Fetch full text for LitQA2 source papers.

This script processes existing litqa2_sources.json and retrieves full text
from open access sources for SFT/curriculum distillation training.

Sources used (in order of preference):
1. bioRxiv/medRxiv API (direct full text)
2. Unpaywall API (finds OA versions)
3. PubMed Central (NCBI E-utilities)
4. Semantic Scholar Open Access PDFs (via pdf2text)

Usage:
    python fetch_full_text.py --input litqa2_sources.json --output litqa2_full_text.json
    python fetch_full_text.py --input litqa2_sources.json --output litqa2_full_text.json --email your@email.com
"""

import argparse
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from tqdm import tqdm

# Standard browser-like headers to avoid blocking
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Connection": "keep-alive",
}


@dataclass 
class FullTextResult:
    """Result of full text retrieval attempt."""
    doi: str
    full_text: Optional[str] = None
    source: Optional[str] = None  # Where we got the text from
    pdf_url: Optional[str] = None
    error: Optional[str] = None


def extract_doi_parts(doi: str) -> Tuple[str, str]:
    """Extract prefix and suffix from DOI."""
    parts = doi.split('/', 1)
    return parts[0], parts[1] if len(parts) > 1 else ""


def is_biorxiv_medrxiv(doi: str) -> bool:
    """Check if DOI is from bioRxiv or medRxiv."""
    return doi.startswith("10.1101/")


def fetch_biorxiv_text(doi: str, max_retries: int = 3) -> Optional[FullTextResult]:
    """
    Fetch full text from bioRxiv/medRxiv by scraping the full text HTML page.
    
    bioRxiv/medRxiv provide free access to all preprints.
    Includes retry logic with exponential backoff for rate limiting.
    """
    # Try both servers
    for server in ["biorxiv", "medrxiv"]:
        full_url = f"https://www.{server}.org/content/{doi}.full"
        
        for attempt in range(max_retries):
            try:
                response = requests.get(full_url, timeout=60, headers=BROWSER_HEADERS)
                
                if response.status_code == 403:
                    # Rate limited - wait and retry
                    wait_time = (2 ** attempt) * 2  # 2, 4, 8 seconds
                    time.sleep(wait_time)
                    continue
                
                if response.status_code != 200:
                    break  # Try next server
                
                text = extract_text_from_html(response.text)
                if text and len(text) > 500:
                    return FullTextResult(
                        doi=doi,
                        full_text=text,
                        source=server,
                        pdf_url=f"https://www.{server}.org/content/{doi}.full.pdf"
                    )
                break  # Got response but no good text, try next server
                
            except requests.RequestException:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                continue
    
    return None


def extract_text_from_html(html: str) -> Optional[str]:
    """Extract main text content from HTML."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, 'html.parser')
        
        # Remove script, style, nav elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 'noscript']):
            element.decompose()
        
        # Try multiple selectors for main content (bioRxiv, PMC, general)
        selectors = [
            ('div', {'class_': 'article'}),
            ('div', {'class_': 'fulltext-view'}),
            ('div', {'class_': 'highwire-article'}),
            ('article', {}),
            ('main', {}),
            ('div', {'id': 'article-body'}),
            ('div', {'class_': 'content'}),
        ]
        
        main_content = None
        for tag, attrs in selectors:
            main_content = soup.find(tag, **attrs)
            if main_content and len(main_content.get_text(strip=True)) > 500:
                break
        
        if not main_content:
            main_content = soup.body
        
        if main_content:
            text = main_content.get_text(separator='\n', strip=True)
            # Clean up excessive whitespace
            text = re.sub(r'\n{3,}', '\n\n', text)
            text = re.sub(r' {2,}', ' ', text)
            return text
        
        return None
    except ImportError:
        return None
    except Exception as e:
        return None


def fetch_unpaywall(doi: str, email: str) -> Optional[FullTextResult]:
    """
    Query Unpaywall API to find open access versions.
    
    Docs: https://unpaywall.org/products/api
    Free to use with valid email.
    """
    url = f"https://api.unpaywall.org/v2/{quote(doi, safe='')}?email={email}"
    
    try:
        response = requests.get(url, timeout=30)
        
        if response.status_code == 404:
            return None
        
        response.raise_for_status()
        data = response.json()
        
        if not data.get("is_oa"):
            return FullTextResult(doi=doi, error="Not open access")
        
        # Find best OA location
        best_oa = data.get("best_oa_location") or {}
        
        pdf_url = best_oa.get("url_for_pdf")
        landing_url = best_oa.get("url_for_landing_page")
        host_type = best_oa.get("host_type", "unknown")
        
        # Try to get text from PDF
        if pdf_url:
            text = extract_text_from_pdf_url(pdf_url)
            if text:
                return FullTextResult(
                    doi=doi,
                    full_text=text,
                    source=f"unpaywall:{host_type}",
                    pdf_url=pdf_url
                )
        
        return FullTextResult(
            doi=doi,
            pdf_url=pdf_url or landing_url,
            source=f"unpaywall:{host_type}",
            error="PDF found but text extraction failed"
        )
        
    except requests.RequestException as e:
        return FullTextResult(doi=doi, error=str(e))


def extract_text_from_pdf_url(pdf_url: str) -> Optional[str]:
    """Download PDF and extract text."""
    try:
        import pypdf
    except ImportError:
        return None
    
    try:
        response = requests.get(pdf_url, timeout=120, stream=True)
        response.raise_for_status()
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
            temp_path = f.name
        
        try:
            reader = pypdf.PdfReader(temp_path)
            text_parts = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            
            full_text = '\n\n'.join(text_parts)
            
            # Basic quality check
            if len(full_text) < 500:
                return None
            
            return full_text
        finally:
            os.unlink(temp_path)
            
    except Exception as e:
        return None


def fetch_pmc(doi: str, email: str) -> Optional[FullTextResult]:
    """
    Fetch full text from PubMed Central via NCBI E-utilities.
    
    Docs: https://www.ncbi.nlm.nih.gov/pmc/tools/developers/
    """
    # First, convert DOI to PMCID
    id_url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/?ids={quote(doi, safe='')}&format=json&tool=litqa_fetcher&email={email}"
    
    try:
        response = requests.get(id_url, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        records = data.get("records", [])
        if not records:
            return None
        
        pmcid = records[0].get("pmcid")
        if not pmcid:
            return None
        
        # Fetch full text via OA Web Service
        # PMC provides XML and text extraction
        oa_url = f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
        
        text_response = requests.get(oa_url, timeout=60)
        
        if text_response.status_code == 200:
            try:
                bioc_data = text_response.json()
                
                # Extract text from BioC format (can be list or dict)
                text_parts = []
                documents = bioc_data if isinstance(bioc_data, list) else bioc_data.get("documents", [])
                
                for doc in documents:
                    if isinstance(doc, dict):
                        for passage in doc.get("passages", []):
                            text = passage.get("text", "")
                            if text:
                                text_parts.append(text)
                
                full_text = '\n\n'.join(text_parts)
                
                if len(full_text) > 500:
                    return FullTextResult(
                        doi=doi,
                        full_text=full_text,
                        source=f"pmc:{pmcid}",
                        pdf_url=f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/pdf/"
                    )
            except (json.JSONDecodeError, TypeError):
                pass
        
        # Fallback: try direct XML
        xml_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&rettype=full&retmode=xml&tool=litqa_fetcher&email={email}"
        
        xml_response = requests.get(xml_url, timeout=60)
        if xml_response.status_code == 200:
            text = extract_text_from_pmc_xml(xml_response.text)
            if text and len(text) > 500:
                return FullTextResult(
                    doi=doi,
                    full_text=text,
                    source=f"pmc:{pmcid}",
                    pdf_url=f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/pdf/"
                )
        
        return None
        
    except requests.RequestException as e:
        return None


def extract_text_from_pmc_xml(xml_text: str) -> Optional[str]:
    """Extract text from PMC XML format."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(xml_text, 'xml')
        
        text_parts = []
        
        # Extract abstract
        abstract = soup.find('abstract')
        if abstract:
            text_parts.append("ABSTRACT\n" + abstract.get_text(strip=True))
        
        # Extract body paragraphs
        body = soup.find('body')
        if body:
            for sec in body.find_all('sec'):
                title = sec.find('title')
                if title:
                    text_parts.append(f"\n{title.get_text(strip=True).upper()}\n")
                
                for p in sec.find_all('p', recursive=False):
                    text_parts.append(p.get_text(strip=True))
        
        return '\n\n'.join(text_parts)
        
    except Exception:
        return None


def fetch_semantic_scholar_pdf(doi: str) -> Optional[FullTextResult]:
    """
    Try to get PDF from Semantic Scholar's open access links.
    """
    url = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{quote(doi, safe='')}?fields=openAccessPdf"
    
    try:
        response = requests.get(url, timeout=30)
        
        if response.status_code != 200:
            return None
        
        data = response.json()
        oa_pdf = data.get("openAccessPdf") or {}
        pdf_url = oa_pdf.get("url")
        
        if not pdf_url:
            return None
        
        text = extract_text_from_pdf_url(pdf_url)
        if text:
            return FullTextResult(
                doi=doi,
                full_text=text,
                source="semantic_scholar",
                pdf_url=pdf_url
            )
        
        return FullTextResult(
            doi=doi,
            pdf_url=pdf_url,
            source="semantic_scholar",
            error="PDF found but text extraction failed"
        )
        
    except requests.RequestException:
        return None


def fetch_full_text(doi: str, email: str = "research@example.com") -> FullTextResult:
    """
    Attempt to fetch full text from multiple sources.
    
    Order:
    1. bioRxiv/medRxiv (if applicable) - direct API
    2. PubMed Central - good for biomedical
    3. Unpaywall - aggregates OA versions
    4. Semantic Scholar - PDF links
    """
    # bioRxiv/medRxiv first (these are always OA)
    if is_biorxiv_medrxiv(doi):
        result = fetch_biorxiv_text(doi)
        if result and result.full_text:
            return result
    
    # Try PMC (great for biomedical)
    result = fetch_pmc(doi, email)
    if result and result.full_text:
        return result
    
    # Try Unpaywall
    result = fetch_unpaywall(doi, email)
    if result and result.full_text:
        return result
    
    # Try Semantic Scholar
    result = fetch_semantic_scholar_pdf(doi)
    if result and result.full_text:
        return result
    
    # If we found PDF URLs but couldn't extract text, return that info
    if result and result.pdf_url:
        return result
    
    return FullTextResult(doi=doi, error="No open access version found")


def main():
    parser = argparse.ArgumentParser(description="Fetch full text for LitQA2 papers")
    parser.add_argument(
        "--input",
        default="litqa2_sources.json",
        help="Input JSON from fetch_litqa2_sources.py"
    )
    parser.add_argument(
        "--output",
        default="litqa2_full_text.json",
        help="Output JSON with full text"
    )
    parser.add_argument(
        "--email",
        default="research@example.com",
        help="Email for API access (required by Unpaywall/NCBI)"
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=1.0,
        help="Seconds between API requests (default: 1.0)"
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=None,
        help="Maximum number of papers to process (for testing)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file"
    )
    parser.add_argument(
        "--only-biorxiv",
        action="store_true",
        help="Only process bioRxiv/medRxiv papers (guaranteed OA)"
    )
    args = parser.parse_args()
    
    # Load existing sources
    print(f"Loading papers from {args.input}...")
    with open(args.input) as f:
        data = json.load(f)
    
    papers = data["papers"]
    print(f"Loaded {len(papers)} papers")
    
    # Filter if needed
    dois = list(papers.keys())
    if args.only_biorxiv:
        dois = [d for d in dois if is_biorxiv_medrxiv(d)]
        print(f"Filtered to {len(dois)} bioRxiv/medRxiv papers")
    
    if args.max_papers:
        dois = dois[:args.max_papers]
        print(f"Limiting to first {args.max_papers} papers")
    
    # Load existing results if resuming
    results: Dict[str, FullTextResult] = {}
    
    if args.resume and Path(args.output).exists():
        print(f"Resuming from {args.output}...")
        with open(args.output) as f:
            existing = json.load(f)
        for doi, result_data in existing.get("results", {}).items():
            results[doi] = FullTextResult(**result_data)
        print(f"Loaded {len(results)} existing results")
    
    # Skip already processed
    dois_to_fetch = [d for d in dois if d not in results]
    print(f"DOIs to process: {len(dois_to_fetch)}")
    
    # Fetch full text
    print(f"\nFetching full text (rate limit: {args.rate_limit}s)...")
    
    for doi in tqdm(dois_to_fetch):
        result = fetch_full_text(doi, args.email)
        results[doi] = result
        
        # Save progress periodically
        if len(results) % 10 == 0:
            save_results(args.output, results, papers)
        
        time.sleep(args.rate_limit)
    
    # Final save
    save_results(args.output, results, papers)
    
    # Print summary
    print_summary(results)


def save_results(output_path: str, results: Dict[str, FullTextResult], papers: dict):
    """Save results to JSON file."""
    results_json = {doi: asdict(result) for doi, result in results.items()}
    
    # Merge full text back into papers
    papers_with_text = {}
    for doi, paper in papers.items():
        paper_copy = dict(paper)
        if doi in results and results[doi].full_text:
            paper_copy["full_text"] = results[doi].full_text
            paper_copy["text_source"] = results[doi].source
        papers_with_text[doi] = paper_copy
    
    with open(output_path, "w") as f:
        json.dump({
            "results": results_json,
            "papers": papers_with_text,
            "stats": compute_stats(results)
        }, f, indent=2)


def compute_stats(results: Dict[str, FullTextResult]) -> dict:
    """Compute summary statistics."""
    total = len(results)
    with_text = sum(1 for r in results.values() if r.full_text)
    with_pdf = sum(1 for r in results.values() if r.pdf_url)
    
    source_counts = {}
    for r in results.values():
        if r.source:
            base_source = r.source.split(':')[0]
            source_counts[base_source] = source_counts.get(base_source, 0) + 1
    
    return {
        "total": total,
        "with_full_text": with_text,
        "with_pdf_url": with_pdf,
        "success_rate": f"{with_text/total*100:.1f}%" if total > 0 else "0%",
        "by_source": source_counts
    }


def print_summary(results: Dict[str, FullTextResult]):
    """Print summary of results."""
    stats = compute_stats(results)
    
    print("\n" + "="*60)
    print("FULL TEXT RETRIEVAL SUMMARY")
    print("="*60)
    print(f"Total papers processed: {stats['total']}")
    print(f"With full text: {stats['with_full_text']} ({stats['success_rate']})")
    print(f"With PDF URL: {stats['with_pdf_url']}")
    
    print("\nBy source:")
    for source, count in sorted(stats['by_source'].items(), key=lambda x: -x[1]):
        print(f"  {source}: {count}")
    
    # Show sample of successful extractions
    successful = [r for r in results.values() if r.full_text]
    if successful:
        sample = successful[0]
        print(f"\nSample extraction (DOI: {sample.doi}):")
        print(f"  Source: {sample.source}")
        print(f"  Text length: {len(sample.full_text):,} chars")
        preview = sample.full_text[:300].replace('\n', ' ')
        print(f"  Preview: {preview}...")


if __name__ == "__main__":
    main()
