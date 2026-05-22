import os
import json
import re
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from datetime import datetime
import io
import hashlib
import time
from urllib.parse import urljoin
from config import cfg

# ── Load The dataset and chunks its ────────────────────────────
# We load this once so the model and index are not
# reloaded on every farmer query — that would be slow


FAO_SEARCH_URL = "https://www.fao.org/search/en/"
IITA_SEARCH_URL = "https://www.iita.org/?s="
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; CassavaRAGBot/1.0; "
        "research purposes - cassava disease Nigeria)"
    )
}


SEARCH_QUERIES = [
    "cassava disease Nigeria",
    "cassava mosaic virus Nigeria",
    "cassava brown streak disease",
    "cassava bacterial blight",
    "cassava farming Nigeria",
    "cassava pest management Africa",
    "cassava variety Nigeria",
    "cassava post harvest Nigeria",
]

OUTPUT_FILE = "cassava_knowledge_base.json"
DELAY = 2  # seconds between requests — be polite to servers

#for this demo load 10 most recent articles from FAO and IITA(https://biblio.iita.org/index.php?page=pubyear&kind=year&type=iita)
sources = [
    {
        "id": "iita_cassava_overview",
        "title": "IITA Cassava Overview — Diseases and Pests",
        "url": "https://www.iita.org/cropsnew/cassava/",
        "type": "webpage",
        "crop": "cassava"
    },
    {
        "id": "iita_disease_resistant_varieties",
        "title": "IITA Disease Resistant Cassava Varieties",
        "url": "https://propas.iita.org/en/solutions/disease-resistant-cassava-varieties/51/details/",
        "type": "webpage",
        "crop": "cassava"
    },
    {
        "id": "iita_disease_resistant_varieties",
        "title": "IITA Cassava diseases in Nigeria",
        "url": "https://www.iita.org/news-item/cassava-diseases/",
        "type": "webpage",
        "crop": "cassava"
    },
     {
        "id": "iita_disease_resistant_varieties",
        "title": "Managing Cassava disease in Nigeria",
        "url": "https://www.iita.org/news-item/managing-cassava-pests-and-diseases/",
        "type": "webpage",
        "crop": "cassava"
    },
    {
        "id": "fao_world_cassava_economy",
        "title": "FAO World Cassava Economy — Nigeria Context",
        "url": "https://www.fao.org/4/x4007e/X4007E04.htm",
        "type": "webpage",
        "crop": "cassava"
    },
    {
        "id": "fao_world_cassava_economy",
        "title": "FAO Crops",
        "url": "https://www.fao.org/agriculture/crops/thematic-sitemap/theme/spi/scpi-home/managing-ecosystems/control-of-african-cassava-mosaic-disease/en/",
        "type": "webpage",
        "crop": "cassava"
    },
    {
        "id": "Disease_Resistant_Cassava_Varieties",
        "title": "Disease Resistant Cassava Varieties — Pdf",
        "url": "",
        "local_path": "knowledge_base/pdfs/disease_resistant_cassava_varieties.pdf",
        "type": "pdf",
        "crop": "cassava"
    },
    {
        "id": "Cassava_development_in_Nigeria",
        "title": "Cassava Development in Nigeria - AFMA",
        "url": "",
        "local_path": "knowledge_base/pdfs/cassava_development_in_nigeria.pdf",
        "type": "pdf",
        "crop": "cassava"
    },
    
]

# ── Fetch websites functions ───────────────────────────────────────────
def fetch_webpage(url: str) -> str:
    # Downloads a webpage and returns clean plain text.
    # Chrome UA avoids bot-blocking on IITA/FAO; noise tags (nav, footer, etc.)
    # are stripped before extraction so only article body text survives.
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/91.0.4472.124 Safari/537.36"
        )
    }
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")

        # Remove navigation, footer, scripts, styles
        for tag in soup(["script", "style", "nav",
                          "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator=" ")
        return clean_text(text)

    except Exception as e:
        print(f"  ⚠ Could not fetch webpage: {e}")
        return ""
    

# ── Fetch PDF functions ─────────────────────────────────────────────

def fetch_pdf(file_path: str) -> str:
    # Reads a local PDF page-by-page and concatenates the extracted text.
    # Pages without selectable text (scanned images) are silently skipped.
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
        return clean_text(text)
    except Exception as e:
        print(f"  ⚠ Could not read local PDF: {e}")
        return ""
    

# ──────────────────────────────────────────────
# FAO Scraper
# ──────────────────────────────────────────────
 

 
def search_fao(query: str) -> list[dict]:
    # Searches the FAO site and returns up to 5 scraped article docs per query.
    # Filters links by agriculture-related keywords to skip unrelated FAO pages.
    print(f"\n[FAO] Searching: '{query}'")
    results = []
 
    params = {"q": query, "lang": "en"}
    resp = get(FAO_SEARCH_URL, params=params)
    if not resp:
        return results
 
    soup = BeautifulSoup(resp.text, "lxml")
 
    # FAO search results are in <article> or <div class="search-result"> blocks
    links = set()
    for a in soup.select("a[href]"):
        href = a["href"]
        # Keep only FAO content pages — skip PDFs for now (handled separately)
        if (
            "fao.org" in href
            and any(kw in href.lower() for kw in [
                "cassava", "crop", "plant", "disease", "pest",
                "agriculture", "food", "nigeria", "africa"
            ])
            and not href.endswith(".pdf")
        ):
            links.add(href if href.startswith("http") else urljoin("https://www.fao.org", href))
 
    print(f"  Found {len(links)} candidate links")
 
    for url in list(links)[:5]:  # limit per query to avoid hammering
        doc = scrape_fao_page(url)
        if doc:
            results.append(doc)
 
    return results

def scrape_fao_page(url: str) -> dict | None:
    # Fetches a single FAO page and extracts its title + body text.
    # Tries known FAO content containers in priority order before falling back
    # to full-page text. Returns None if the page yields fewer than 200 chars.
    print(f"  [FAO] Fetching: {url}")
    resp = get(url)
    if not resp:
        return None
 
    soup = BeautifulSoup(resp.text, "lxml")
 
    # Remove nav, footer, scripts
    for tag in soup(["nav", "footer", "script", "style", "header", "aside"]):
        tag.decompose()
 
    title = ""
    if soup.find("h1"):
        title = soup.find("h1").get_text(strip=True)
    elif soup.title:
        title = soup.title.get_text(strip=True)
 
    # Try common FAO content containers
    content = ""
    for selector in [
        "article", ".main-content", ".field-body",
        "#main-content", ".content-body", "main"
    ]:
        container = soup.select_one(selector)
        if container:
            content = container.get_text(separator=" ", strip=True)
            break
 
    if not content:
        content = soup.get_text(separator=" ", strip=True)
 
    content = clean_text(content)
 
    if len(content) < 200:
        print(f"    Skipping — too little content ({len(content)} chars)")
        return None
 
    return {
        "id": doc_id(url),
        "source": "FAO",
        "title": title,
        "url": url,
        "content": content[:10000],  # cap at 10k chars per doc
        "scraped_at": datetime.utcnow().isoformat(),
    }


 
# ──────────────────────────────────────────────
# IITA Scraper
# ──────────────────────────────────────────────

def search_iita(query: str) -> list[dict]:
    # Searches IITA's WordPress site and returns up to 5 scraped article docs.
    # IITA result links appear in heading and entry-title anchors on the search page.
    print(f"\n[IITA] Searching: '{query}'")
    results = []
 
    url = IITA_SEARCH_URL + query.replace(" ", "+")
    resp = get(url)
    if not resp:
        return results
 
    soup = BeautifulSoup(resp.text, "lxml")
 
    links = set()
    for a in soup.select("h2 a, h3 a, .entry-title a, article a"):
        href = a.get("href", "")
        if href.startswith("https://www.iita.org") and not href.endswith(".pdf"):
            links.add(href)
 
    print(f"  Found {len(links)} candidate links")
 
    for url in list(links)[:5]:
        doc = scrape_iita_page(url)
        if doc:
            results.append(doc)
 
    return results

def scrape_iita_page(url: str) -> dict | None:
    # Fetches a single IITA article and extracts title + body text.
    # Tries WordPress content selectors in priority order; falls back to full
    # page text. Returns None if fewer than 200 chars are recovered.
    print(f"  [IITA] Fetching: {url}")
    resp = get(url)
    if not resp:
        return None
 
    soup = BeautifulSoup(resp.text, "lxml")
 
    for tag in soup(["nav", "footer", "script", "style", "header", "aside"]):
        tag.decompose()
 
    title = ""
    if soup.find("h1"):
        title = soup.find("h1").get_text(strip=True)
    elif soup.title:
        title = soup.title.get_text(strip=True)
 
    content = ""
    for selector in [
        ".entry-content", "article", ".post-content",
        ".content", "main", "#content"
    ]:
        container = soup.select_one(selector)
        if container:
            content = container.get_text(separator=" ", strip=True)
            break
 
    if not content:
        content = soup.get_text(separator=" ", strip=True)
 
    content = clean_text(content)
 
    if len(content) < 200:
        print(f"    Skipping — too little content ({len(content)} chars)")
        return None
 
    return {
        "id": doc_id(url),
        "source": "IITA",
        "title": title,
        "url": url,
        "content": content[:10000],
        "scraped_at": datetime.utcnow().isoformat(),
    }
    


    # ── Text cleaning ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    # Strips noise from raw extracted text: collapses whitespace, drops
    # sentences shorter than 40 chars (usually nav fragments), and removes
    # non-printable characters that would corrupt downstream embeddings.

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove very short lines (navigation fragments)
    lines = text.split('.')
    lines = [l.strip() for l in lines if len(l.strip()) > 40]
    text = '. '.join(lines)

    # Remove non-printable characters
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)

    return text.strip()

# ── Generate Doc ID ─────────────────────────────────────────────
def doc_id(url: str) -> str:
    # Derives a stable 10-char ID from the URL so the same page always gets
    # the same ID — enables deduplication across separate scraping runs.
    return hashlib.md5(url.encode()).hexdigest()[:10]



# ──────────────────────────────────────────────
# Deduplication
# ──────────────────────────────────────────────
 
def deduplicate(docs: list[dict]) -> list[dict]:
    # Removes duplicate documents by ID, preserving first-seen order.
    # Called after merging static sources, search results, and papers so the
    # same URL scraped from multiple queries doesn't get embedded twice.
    seen = set()
    unique = []
    for doc in docs:
        if doc["id"] not in seen:
            seen.add(doc["id"])
            unique.append(doc)
    return unique

def get(url: str, params: dict = None) -> requests.Response | None:
    # Centralised HTTP GET with a politeness delay between requests.
    # Returns None on any error so callers can skip failed pages gracefully.
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=20)
        resp.raise_for_status()
        time.sleep(DELAY)
        return resp
    except requests.RequestException as e:
        print(f"  [ERROR] {url} — {e}")
        return None


# ── Chunking ──────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = None) -> list:
    # Splits text into ~chunk_size-word chunks at sentence boundaries.
    # Carries the last sentence of each chunk into the next for context overlap,
    # then drops any chunk shorter than 30 words to filter noise.
    if chunk_size is None:
        chunk_size = cfg["chunking"]["sentence"]["chunk_size"]
    if not text:
        return []

    sentences = text.split('. ')
    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        word_count = len(sentence.split())

        if current_word_count + word_count > chunk_size and current_chunk:
            # Save current chunk
            chunks.append('. '.join(current_chunk) + '.')
            # Start new chunk with overlap
            # Keep last sentence for context continuity
            current_chunk = [current_chunk[-1], sentence]
            current_word_count = len(current_chunk[-2].split()) + word_count
        else:
            current_chunk.append(sentence)
            current_word_count += word_count

    # Save final chunk
    if current_chunk:
        chunks.append('. '.join(current_chunk))

    # Filter out chunks that are too short to be useful
    chunks = [c for c in chunks if len(c.split()) > 30]

    return chunks


def chunk_text_recursive(text: str, chunk_size: int = None, chunk_overlap: int = None) -> list[str]:
    # Splits on a hierarchy of separators (\n\n → \n → space) so chunks break
    # at the most natural boundary available within the size limit.
    rcfg = cfg["chunking"]["recursive"]
    if chunk_size is None:
        chunk_size = rcfg["chunk_size"]
    if chunk_overlap is None:
        chunk_overlap = rcfg["chunk_overlap"]
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return [chunk.page_content for chunk in splitter.create_documents([text])]


def chunk_text_semantic(text: str, breakpoint_threshold_type: str = None) -> list[str]:
    # Groups sentences into chunks based on embedding similarity rather than
    # character count. A new chunk starts wherever the semantic distance between
    # consecutive sentences crosses a threshold — so each chunk stays on-topic.
    # Uses HuggingFace embeddings locally to avoid requiring an API key.
    if breakpoint_threshold_type is None:
        breakpoint_threshold_type = cfg["chunking"]["semantic"]["breakpoint_threshold_type"]
    from langchain_experimental.text_splitter import SemanticChunker
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type=breakpoint_threshold_type,
    )
    docs = splitter.create_documents([text])
    return [doc.page_content for doc in docs]


def chunk_text_token(text: str, chunk_size: int = None, chunk_overlap: int = None) -> list[str]:
    # Splits by token count (using cl100k_base tokeniser, same as GPT-4).
    # Useful when you need chunks that reliably fit inside an LLM context window
    # because character count is a poor proxy for actual token usage.
    tcfg = cfg["chunking"]["token"]
    if chunk_size is None:
        chunk_size = tcfg["chunk_size"]
    if chunk_overlap is None:
        chunk_overlap = tcfg["chunk_overlap"]
    from langchain_text_splitters import TokenTextSplitter

    splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


#------- load research papers and journals ----------------------
def load_cassava_papers(path: str = "knowledge_base/cassava_papers.json") -> list[dict]:
    # Loads research paper abstracts from the local JSON file produced by
    # find_journals.py. Papers without an abstract are skipped since an empty
    # string would create a useless chunk that pollutes retrieval results.
    if not os.path.exists(path):
        print(f"  ⚠ {path} not found — skipping")
        return []

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = []
    for paper in data.get("papers", []):
        abstract = paper.get("abstract", "").strip()
        if not abstract:
            continue
        docs.append({
            "id": paper["id"],
            "title": paper.get("title", ""),
            "url": paper.get("page_url") or paper.get("pdf_url", ""),
            "crop": "cassava",
            "content": abstract,
        })

    print(f"  ✓ Loaded {len(docs)} papers from {path}")
    return docs



# ── Main loader ───────────────────────────────────────────────
def fetch_all_docs() -> list[dict]:
    # Fetches all documents from static sources, FAO/IITA search, and research
    # papers. Expensive network I/O — call this once, then pass the result to
    # chunk_all_docs() for each chunking strategy.
    all_docs = []

    # 1. Fetch static sources and normalize to a common shape
    for source in sources:
        print(f"\n📄 Loading: {source['title']}")
        if source["type"] == "pdf":
            text = fetch_pdf(source["local_path"])
        else:
            text = fetch_webpage(source["url"])

        if not text:
            print(f"  ✗ No text extracted — skipping")
            continue

        print(f"  ✓ Extracted {len(text.split())} words")
        all_docs.append({
            "id": source["id"],
            "title": source["title"],
            "url": source.get("url", ""),
            "crop": source["crop"],
            "content": text,
        })

    # 2. Run search queries and collect FAO + IITA results
    search_docs = []
    for query in SEARCH_QUERIES:
        search_docs.extend(search_fao(query))
        search_docs.extend(search_iita(query))

    search_docs = deduplicate(search_docs)
    print(f"\n🔍 {len(search_docs)} unique docs from FAO/IITA search")

    for doc in search_docs:
        all_docs.append({
            "id": doc["id"],
            "title": doc.get("title", ""),
            "url": doc.get("url", ""),
            "crop": "cassava",
            "content": doc.get("content", ""),
        })

    # 3. Research papers from cassava_papers.json
    all_docs.extend(load_cassava_papers())

    # 4. Deduplicate the combined list
    all_docs = deduplicate(all_docs)
    print(f"\n📚 Total unique docs: {len(all_docs)}")
    return all_docs


def chunk_all_docs(all_docs: list[dict], strategy: str = "sentence") -> list[dict]:
    # Chunks pre-fetched documents using the given strategy. Call once per
    # strategy after a single fetch_all_docs() call.
    all_chunks = []
    for doc in all_docs:
        if not doc["content"]:
            continue
        if strategy == "recursive":
            chunks = chunk_text_recursive(doc["content"])
        elif strategy == "semantic":
            chunks = chunk_text_semantic(doc["content"])
        elif strategy == "token":
            chunks = chunk_text_token(doc["content"])
        else:
            chunks = chunk_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{doc['id']}_{i:03d}",
                "source_id": doc["id"],
                "title": doc["title"],
                "url": doc["url"],
                "crop": doc["crop"],
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text": chunk,
                "word_count": len(chunk.split()),
            })

    print(f"\n✅ Total chunks created ({strategy}): {len(all_chunks)}")
    return all_chunks

def save_chunks(chunks: list, output_path: str):
    # Persists the chunk list to a JSON file so the embedder can load it
    # without re-fetching all sources. One file is written per strategy.
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved {len(chunks)} chunks to {output_path}")


# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 AgriAssist — Loading Knowledge Base Sources")
    print("=" * 50)

    # Fetch documents once — reused across all chunking strategies
    all_docs = fetch_all_docs()

    for strategy in cfg["chunking"]["strategies"]:
        print(f"\n{'='*50}")
        print(f"Strategy: {strategy}")
        all_chunks = chunk_all_docs(all_docs, strategy=strategy)

        if all_chunks:
            output_path = f"knowledge_base/processed/chunks_{strategy}.json"
            save_chunks(all_chunks, output_path)

            print("\n📊 Summary:")
            sources_loaded = len(set(c["source_id"] for c in all_chunks))
            print(f"  Sources loaded: {sources_loaded}/{len(sources)}")
            print(f"  Total chunks: {len(all_chunks)}")
            avg_words = sum(c["word_count"] for c in all_chunks) / len(all_chunks)
            print(f"  Average chunk size: {avg_words:.0f} words")
            print(f"\n  First chunk preview:")
            print(f"  {all_chunks[0]['text'][:200]}...")
        else:
            print("⚠ No chunks created — check source fetching and processing")
    