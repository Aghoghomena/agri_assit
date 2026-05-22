"""
Cassava PDF Finder — Nigeria / West Africa / Sub-Saharan Africa
================================================================
Searches PMC, Semantic Scholar, AGRIS, and CORE.ac.uk for open-access
PDFs on cassava farming, diseases, and pests in Nigeria/West Africa.
 
Saves results to: cassava_papers.json
Each entry includes: title, authors, year, abstract, pdf_url, source, doi
 
Requirements:
    pip install requests
 
Usage:
    python cassava_pdf_finder.py
 
No API keys required — all sources used are free and open access.
"""

import json
import time
import re
import hashlib
from datetime import datetime
import requests


# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

# Compute filter years at import time so all functions can use them
_NOW         = datetime.now()
CURRENT_YEAR = _NOW.year
YEAR_FROM    = CURRENT_YEAR - 2
YEAR_TO      = CURRENT_YEAR
 
OUTPUT_FILE = "knowledge_base/cassava_papers.json"
DELAY = 1.5  # seconds between requests
 
HEADERS = {
    "User-Agent": (
        "CassavaRAGResearch/1.0 (academic research; "
        "cassava disease Nigeria West Africa)"
    )
}
 
# All search queries scoped to cassava + Nigeria/West Africa/Sub-Saharan Africa
SEARCH_QUERIES = [
    "cassava mosaic disease Nigeria",
    "cassava brown streak disease West Africa",
    "cassava bacterial blight Nigeria",
    "cassava whitefly Nigeria",
    "cassava mealybug Sub-Saharan Africa",
    "cassava farming Nigeria",
    "cassava variety Nigeria West Africa",
    "cassava post harvest Nigeria",
    "cassava soil fertility West Africa",
    "cassava anthracnose Nigeria",
    "cassava root rot Nigeria",
    "cassava CMD Nigeria resistance",
    "cassava IITA Nigeria improvement",
    "cassava yield Nigeria",
]

# ──────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────
 
def doc_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:12]
 
 
def get(url: str, params: dict = None, timeout: int = 20) -> dict | None:
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=timeout)
        resp.raise_for_status()
        time.sleep(DELAY)
        return resp.json()
    except requests.RequestException as e:
        print(f"    [ERROR] {url} — {e}")
        return None
    except ValueError:
        print(f"    [ERROR] Non-JSON response from {url}")
        return None
 
 
def clean(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


# ──────────────────────────────────────────────────────────
# 1. PubMed Central (PMC) — NCBI E-utilities API
# ──────────────────────────────────────────────────────────
 
PMC_SEARCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PMC_FETCH   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
PMC_PDF_BASE = "https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/pdf/"
 
def search_pmc(query: str, max_results: int = 10) -> list[dict]:
    print(f"  [PMC] '{query}'")
    docs = []
 
    # Step 1 — search for IDs
    data = get(PMC_SEARCH, params={
        "db": "pmc",
        "term": query + " AND open access[filter]",
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "mindate": f"{YEAR_FROM}/01/01",
        "maxdate": f"{YEAR_TO}/12/31",
        "datetype": "pdat",
    })
    if not data:
        return docs
 
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return docs
 
    # Step 2 — fetch summaries for those IDs
    data = get(PMC_FETCH, params={
        "db": "pmc",
        "id": ",".join(ids),
        "retmode": "json",
    })
    if not data:
        return docs
 
    uids = data.get("result", {}).get("uids", [])
    for uid in uids:
        item = data["result"].get(uid, {})
        pmcid = f"PMC{uid}"
        pdf_url = PMC_PDF_BASE.format(pmcid=pmcid)
        title = clean(item.get("title", ""))
        authors = [a.get("name", "") for a in item.get("authors", [])]
        year = clean(item.get("pubdate", ""))[:4]
        doi = clean(item.get("elocationid", ""))
 
        if not title:
            continue
 
        docs.append({
            "id": doc_id(pdf_url),
            "source": "PubMed Central",
            "title": title,
            "authors": authors,
            "year": year,
            "abstract": "",
            "pdf_url": pdf_url,
            "page_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
            "doi": doi,
            "query": query,
            "scraped_at": datetime.utcnow().isoformat(),
        })
 
    print(f"    Found {len(docs)} papers")
    return docs


# ──────────────────────────────────────────────────────────
# 2. Semantic Scholar — free API, no key needed
# ──────────────────────────────────────────────────────────
 
SS_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
 
def search_semantic_scholar(query: str, max_results: int = 10) -> list[dict]:
    print(f"  [Semantic Scholar] '{query}'")
    docs = []
 
    data = get(SS_SEARCH, params={
        "query": query,
        "limit": max_results,
        "fields": "title,authors,year,abstract,openAccessPdf,externalIds",
        "year": f"{YEAR_FROM}-{YEAR_TO}",   # Semantic Scholar supports "YYYY-YYYY"
    })
    if not data:
        return docs
 
    for item in data.get("data", []):
        pdf_info = item.get("openAccessPdf")
        if not pdf_info or not pdf_info.get("url"):
            continue  # skip if no open access PDF
 
        pdf_url = pdf_info["url"]
        authors = [a.get("name", "") for a in item.get("authors", [])]
        doi = item.get("externalIds", {}).get("DOI", "")
 
        docs.append({
            "id": doc_id(pdf_url),
            "source": "Semantic Scholar",
            "title": clean(item.get("title", "")),
            "authors": authors,
            "year": str(item.get("year", "")),
            "abstract": clean(item.get("abstract", "")),
            "pdf_url": pdf_url,
            "page_url": f"https://www.semanticscholar.org/paper/{item.get('paperId', '')}",
            "doi": doi,
            "query": query,
            "scraped_at": datetime.utcnow().isoformat(),
        })
 
    print(f"    Found {len(docs)} papers with open PDF")
    return docs


# ──────────────────────────────────────────────────────────
# 3. CORE.ac.uk — free API, no key needed for basic use
# ──────────────────────────────────────────────────────────
 
CORE_SEARCH = "https://api.core.ac.uk/v3/search/works"
 
def search_core(query: str, max_results: int = 10) -> list[dict]:
    print(f"  [CORE] '{query}'")
    docs = []
 
    # CORE v3 API — no key needed for small volumes
    try:
        resp = requests.get(
            CORE_SEARCH,
            headers=HEADERS,
            params={
                "q": f"{query} AND yearPublished>={YEAR_FROM} AND yearPublished<={YEAR_TO}",
                "limit": max_results,
                "fulltext": False,
            },
            timeout=20,
        )
        resp.raise_for_status()
        time.sleep(DELAY)
        data = resp.json()
    except Exception as e:
        print(f"    [ERROR] CORE — {e}")
        return docs
 
    for item in data.get("results", []):
        # Only include if there's a downloadUrl (PDF)
        pdf_url = item.get("downloadUrl") or item.get("sourceFulltextUrls", [None])[0]
        if not pdf_url:
            continue
 
        authors = [
            a.get("name", "") for a in item.get("authors", [])
        ]
        doi = item.get("doi", "")
        year = str(item.get("yearPublished", ""))
 
        docs.append({
            "id": doc_id(pdf_url),
            "source": "CORE.ac.uk",
            "title": clean(item.get("title", "")),
            "authors": authors,
            "year": year,
            "abstract": clean(item.get("abstract", "")),
            "pdf_url": pdf_url,
            "page_url": f"https://core.ac.uk/works/{item.get('id', '')}",
            "doi": doi,
            "query": query,
            "scraped_at": datetime.utcnow().isoformat(),
        })
 
    print(f"    Found {len(docs)} papers with PDF")
    return docs
 
 # ──────────────────────────────────────────────────────────
# 4. AGRIS (FAO) — free API
# ──────────────────────────────────────────────────────────
 
AGRIS_SEARCH = "https://agris.fao.org/agris-search/search.do"
 
def search_agris(query: str, max_results: int = 10) -> list[dict]:
    """
    AGRIS doesn't have a clean JSON API, so we scrape the HTML results
    and extract PDF links where available.
    """
    print(f"  [AGRIS] '{query}'")
    docs = []
 
    try:
        resp = requests.get(
            AGRIS_SEARCH,
            headers={**HEADERS, "Accept": "text/html"},
            params={
                "query": query,
                "agrovoc": True,
                "startIndexSearch": 0,
                "dateFrom": str(YEAR_FROM),
                "dateTo": str(YEAR_TO),
            },
            timeout=20,
        )
        resp.raise_for_status()
        time.sleep(DELAY)
    except Exception as e:
        print(f"    [ERROR] AGRIS — {e}")
        return docs
 
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(resp.text, "lxml")
 
    results = soup.select(".result-item, .search-result, article")
 
    for item in results[:max_results]:
        # Title
        title_el = item.select_one("h3, h2, .title, a")
        title = clean(title_el.get_text()) if title_el else ""
 
        # PDF link
        pdf_link = None
        for a in item.select("a[href]"):
            href = a["href"]
            if ".pdf" in href.lower() or "download" in href.lower():
                pdf_link = href if href.startswith("http") else f"https://agris.fao.org{href}"
                break
 
        if not pdf_link:
            continue
 
        # Page link
        page_link = ""
        for a in item.select("a[href]"):
            href = a["href"]
            if "agris.fao.org" in href or href.startswith("/"):
                page_link = href if href.startswith("http") else f"https://agris.fao.org{href}"
                break
 
        if not title:
            continue
 
        docs.append({
            "id": doc_id(pdf_link),
            "source": "AGRIS (FAO)",
            "title": title,
            "authors": [],
            "year": "",
            "abstract": "",
            "pdf_url": pdf_link,
            "page_url": page_link,
            "doi": "",
            "query": query,
            "scraped_at": datetime.utcnow().isoformat(),
        })
 
    print(f"    Found {len(docs)} papers with PDF")
    return docs
 

 # ──────────────────────────────────────────────────────────
# Deduplication
# ──────────────────────────────────────────────────────────
 
def deduplicate(docs: list[dict]) -> list[dict]:
    seen_ids = set()
    seen_titles = set()
    unique = []
    for doc in docs:
        title_key = doc["title"].lower().strip()[:80]
        if doc["id"] not in seen_ids and title_key not in seen_titles:
            seen_ids.add(doc["id"])
            seen_titles.add(title_key)
            unique.append(doc)
    return unique
 

 # ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
 
def main():
    all_docs = []
    source_counts = {"PubMed Central": 0, "Semantic Scholar": 0, "CORE.ac.uk": 0, "AGRIS (FAO)": 0}
 
    for query in SEARCH_QUERIES:
        print(f"\n{'─'*55}")
        print(f"Query: {query}")
        print(f"{'─'*55}")
 
        pmc_docs = search_pmc(query, max_results=8)
        ss_docs  = search_semantic_scholar(query, max_results=8)
        core_docs = search_core(query, max_results=8)
        agris_docs = search_agris(query, max_results=8)
 
        all_docs.extend(pmc_docs)
        all_docs.extend(ss_docs)
        all_docs.extend(core_docs)
        all_docs.extend(agris_docs)
 
        source_counts["PubMed Central"]   += len(pmc_docs)
        source_counts["Semantic Scholar"] += len(ss_docs)
        source_counts["CORE.ac.uk"]       += len(core_docs)
        source_counts["AGRIS (FAO)"]      += len(agris_docs)
 
    # Deduplicate
    all_docs = deduplicate(all_docs)
 
    # Sort by year descending
    all_docs.sort(key=lambda d: d.get("year", "0"), reverse=True)
 
    print(f"\n{'='*55}")
    print(f"Total unique papers with PDF links: {len(all_docs)}")
    print(f"{'='*55}")
    for src, count in source_counts.items():
        print(f"  {src:<25} {count} raw results")
 
    # Save
    output = {
        "metadata": {
            "created_at": datetime.utcnow().isoformat(),
            "scope": "Cassava — Nigeria / West Africa / Sub-Saharan Africa",
            "sources": list(source_counts.keys()),
            "total_papers": len(all_docs),
            "queries_used": SEARCH_QUERIES,
        },
        "papers": all_docs,
    }
 
    import os
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
 
    print(f"\nSaved to: {OUTPUT_FILE}")
    print("\nSample results:")
    for doc in all_docs[:5]:
        print(f"\n  [{doc['source']}]")
        print(f"  Title : {doc['title'][:70]}...")
        print(f"  Year  : {doc['year']}")
        print(f"  PDF   : {doc['pdf_url']}")
 
 
if __name__ == "__main__":
    main()