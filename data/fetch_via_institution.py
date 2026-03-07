"""
Fetch papers via institutional proxy access.

This script supports two methods:
1. EZProxy URL prefix (simpler, works for most institutions)
2. Browser automation with Playwright (handles SSO/Shibboleth)

Usage:
    # Method 1: EZProxy (replace with your institution's proxy URL)
    python fetch_via_institution.py --proxy "https://proxy.library.stanford.edu/login?url=" --input ../litqa2_full_text.json
    
    # Method 2: Browser automation (opens browser for you to login once)
    python fetch_via_institution.py --browser --input ../litqa2_full_text.json
    
    # Just export DOIs for manual download
    python fetch_via_institution.py --export-urls --input ../litqa2_full_text.json

Common EZProxy patterns by institution:
    Stanford:  https://login.ezproxy.stanford.edu/login?url=
    MIT:       https://libproxy.mit.edu/login?url=
    Harvard:   https://ezp-prod1.hul.harvard.edu/login?url=
    Berkeley:  https://libproxy.berkeley.edu/login?url=
    Columbia:  https://ezproxy.cul.columbia.edu/login?url=
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote

import requests


def get_failed_dois(input_file: str) -> List[str]:
    """Get DOIs that don't have full text yet."""
    with open(input_file) as f:
        data = json.load(f)
    
    results = data.get('results', {})
    return [doi for doi, r in results.items() if not r.get('full_text')]


def export_urls_for_manual_download(dois: List[str], output_file: str = "papers_to_download.txt"):
    """Export DOI URLs for manual download via browser."""
    with open(output_file, 'w') as f:
        f.write("# Papers to download manually\n")
        f.write("# Open these URLs while connected to your institutional network/VPN\n\n")
        for doi in dois:
            f.write(f"https://doi.org/{doi}\n")
    
    print(f"Exported {len(dois)} URLs to {output_file}")
    print("Open these URLs in your browser while on institutional VPN/network")


def fetch_with_ezproxy(dois: List[str], proxy_url: str, output_dir: str = "pdfs"):
    """
    Fetch PDFs using EZProxy URL prefix.
    
    Requires you to be logged into your institution's proxy in a browser,
    or have valid session cookies.
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    session = requests.Session()
    
    # You may need to add cookies from your browser session
    # Export cookies using a browser extension like "EditThisCookie"
    cookies_file = Path("institution_cookies.json")
    if cookies_file.exists():
        with open(cookies_file) as f:
            cookies = json.load(f)
            for cookie in cookies:
                session.cookies.set(cookie['name'], cookie['value'], domain=cookie.get('domain'))
        print(f"Loaded {len(cookies)} cookies from {cookies_file}")
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
    }
    
    success = 0
    for i, doi in enumerate(dois):
        # Construct proxied URL
        doi_url = f"https://doi.org/{doi}"
        proxied_url = f"{proxy_url}{quote(doi_url, safe='')}"
        
        print(f"[{i+1}/{len(dois)}] Fetching {doi}...")
        
        try:
            resp = session.get(proxied_url, headers=headers, timeout=60, allow_redirects=True)
            
            if resp.status_code == 200 and 'pdf' in resp.headers.get('content-type', '').lower():
                # Save PDF
                pdf_path = Path(output_dir) / f"{doi.replace('/', '_')}.pdf"
                with open(pdf_path, 'wb') as f:
                    f.write(resp.content)
                print(f"  ✓ Saved PDF ({len(resp.content):,} bytes)")
                success += 1
            else:
                print(f"  ✗ Not a PDF (status={resp.status_code}, type={resp.headers.get('content-type', 'unknown')[:50]})")
                
        except Exception as e:
            print(f"  ✗ Error: {e}")
        
        time.sleep(2)  # Rate limit
    
    print(f"\nDownloaded {success}/{len(dois)} PDFs to {output_dir}/")


def fetch_with_browser(dois: List[str], output_dir: str = "pdfs"):
    """
    Fetch PDFs using browser automation (Playwright).
    Opens a browser window for you to login once, then downloads automatically.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed. Install with:")
        print("  pip install playwright")
        print("  playwright install chromium")
        sys.exit(1)
    
    Path(output_dir).mkdir(exist_ok=True)
    
    with sync_playwright() as p:
        # Launch browser with persistent context (saves login)
        user_data_dir = Path.home() / ".cache" / "litqa_browser"
        
        browser = p.chromium.launch_persistent_context(
            str(user_data_dir),
            headless=False,  # Show browser so you can login
            accept_downloads=True,
        )
        
        page = browser.new_page()
        
        # First, let user login to their institution
        print("\n" + "="*60)
        print("BROWSER OPENED - Please login to your institution")
        print("="*60)
        print("1. Navigate to your library's website")
        print("2. Login with your institutional credentials")
        print("3. Once logged in, press ENTER here to continue...")
        print("="*60 + "\n")
        
        page.goto("https://www.google.com")  # Start somewhere neutral
        input("Press ENTER after logging into your institution...")
        
        success = 0
        for i, doi in enumerate(dois):
            doi_url = f"https://doi.org/{doi}"
            print(f"[{i+1}/{len(dois)}] {doi}...")
            
            try:
                page.goto(doi_url, timeout=60000)
                time.sleep(3)  # Wait for redirects
                
                # Try to find PDF link
                pdf_link = page.query_selector('a[href*=".pdf"], a:has-text("PDF"), a:has-text("Download")')
                
                if pdf_link:
                    # Set up download handler
                    with page.expect_download() as download_info:
                        pdf_link.click()
                    
                    download = download_info.value
                    pdf_path = Path(output_dir) / f"{doi.replace('/', '_')}.pdf"
                    download.save_as(pdf_path)
                    print(f"  ✓ Downloaded PDF")
                    success += 1
                else:
                    # Try to detect if we're on a PDF page
                    if 'pdf' in page.url.lower():
                        pdf_path = Path(output_dir) / f"{doi.replace('/', '_')}.pdf"
                        # Save page as PDF
                        page.pdf(path=str(pdf_path))
                        print(f"  ✓ Saved page as PDF")
                        success += 1
                    else:
                        print(f"  ✗ No PDF link found")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
            
            time.sleep(2)
        
        browser.close()
    
    print(f"\nDownloaded {success}/{len(dois)} PDFs to {output_dir}/")


def extract_text_from_pdfs(pdf_dir: str, output_file: str):
    """Extract text from downloaded PDFs and merge with existing data."""
    try:
        import pypdf
    except ImportError:
        print("pypdf not installed. Run: pip install pypdf")
        return
    
    pdf_path = Path(pdf_dir)
    texts = {}
    
    for pdf_file in pdf_path.glob("*.pdf"):
        doi = pdf_file.stem.replace('_', '/')
        print(f"Extracting text from {pdf_file.name}...")
        
        try:
            reader = pypdf.PdfReader(pdf_file)
            text_parts = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            
            full_text = '\n\n'.join(text_parts)
            if len(full_text) > 500:
                texts[doi] = full_text
                print(f"  ✓ Extracted {len(full_text):,} chars")
            else:
                print(f"  ✗ Too short ({len(full_text)} chars)")
        
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    # Merge with existing data
    if texts and Path(output_file).exists():
        with open(output_file) as f:
            data = json.load(f)
        
        for doi, text in texts.items():
            if doi in data.get('results', {}):
                data['results'][doi]['full_text'] = text
                data['results'][doi]['source'] = 'institutional'
            if doi in data.get('papers', {}):
                data['papers'][doi]['full_text'] = text
                data['papers'][doi]['text_source'] = 'institutional'
        
        # Update stats
        results = data.get('results', {})
        data['stats'] = {
            'total': len(results),
            'with_full_text': sum(1 for r in results.values() if r.get('full_text')),
            'with_pdf_url': sum(1 for r in results.values() if r.get('pdf_url')),
        }
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nMerged {len(texts)} papers into {output_file}")
        print(f"New total with full text: {data['stats']['with_full_text']}")


def main():
    parser = argparse.ArgumentParser(description="Fetch papers via institutional access")
    parser.add_argument("--input", default="../litqa2_full_text.json", help="Input JSON file")
    parser.add_argument("--proxy", help="EZProxy URL prefix (e.g., https://proxy.library.edu/login?url=)")
    parser.add_argument("--browser", action="store_true", help="Use browser automation")
    parser.add_argument("--export-urls", action="store_true", help="Just export URLs for manual download")
    parser.add_argument("--output-dir", default="pdfs", help="Directory to save PDFs")
    parser.add_argument("--extract", action="store_true", help="Extract text from downloaded PDFs")
    parser.add_argument("--max", type=int, help="Maximum papers to process")
    args = parser.parse_args()
    
    if args.extract:
        extract_text_from_pdfs(args.output_dir, args.input)
        return
    
    dois = get_failed_dois(args.input)
    print(f"Found {len(dois)} papers without full text")
    
    if args.max:
        dois = dois[:args.max]
        print(f"Limiting to {len(dois)} papers")
    
    if args.export_urls:
        export_urls_for_manual_download(dois)
    elif args.proxy:
        fetch_with_ezproxy(dois, args.proxy, args.output_dir)
    elif args.browser:
        fetch_with_browser(dois, args.output_dir)
    else:
        print("\nUsage options:")
        print("  --export-urls    Export URLs for manual download")
        print("  --proxy URL      Use EZProxy (provide your institution's URL)")
        print("  --browser        Use browser automation (Playwright)")
        print("\nExample:")
        print("  python fetch_via_institution.py --proxy 'https://login.ezproxy.stanford.edu/login?url=' --input ../litqa2_full_text.json")


if __name__ == "__main__":
    main()
