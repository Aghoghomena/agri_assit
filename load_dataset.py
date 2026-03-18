import os
import json
import re
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
import io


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
        "id": "fao_world_cassava_economy",
        "title": "FAO World Cassava Economy — Nigeria Context",
        "url": "https://www.fao.org/4/x4007e/X4007E04.htm",
        "type": "webpage",
        "crop": "cassava"
    },
    {
        "id": "Disease_Resistant_Cassava_Varieties",
        "title": "Disease Resistant Cassava Varieties — IITA",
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
    """Fetches a web page and extracts clean text."""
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
    """Reads a PDF file and extracts clean text."""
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
    


    # ── Text cleaning ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Removes noise from extracted text."""

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove very short lines (navigation fragments)
    lines = text.split('.')
    lines = [l.strip() for l in lines if len(l.strip()) > 40]
    text = '. '.join(lines)

    # Remove non-printable characters
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)

    return text.strip()


# ── Chunking ──────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 300) -> list:
    """
    Splits text into chunks of approximately chunk_size words.
    Tries to split at sentence boundaries.
    """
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


# ── Main loader ───────────────────────────────────────────────
def load_all_sources() -> list:
    """
    Fetches all sources, chunks them, and returns
    a list of chunk dictionaries ready for embedding.
    """
    all_chunks = []
    chunk_counter = 0

    for source in sources:
        print(f"\n📄 Loading: {source['title']}")
        print(f"   URL: {source['url']}")

        # Fetch text based on type
        if source["type"] == "pdf":
            text = fetch_pdf(source["local_path"])
        else:
            text = fetch_webpage(source["url"])

        if not text:
            print(f"  ✗ No text extracted — skipping")
            continue

        word_count = len(text.split())
        print(f"  ✓ Extracted {word_count} words")

        # Chunk the text
        chunks = chunk_text(text)
        print(f"  ✓ Created {len(chunks)} chunks")

        # Create chunk objects with metadata
        for i, chunk in enumerate(chunks):
            chunk_obj = {
                "chunk_id": f"{source['id']}_{i:03d}",
                "source_id": source["id"],
                "title": source["title"],
                "url": source["url"],
                "crop": source["crop"],
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text": chunk,
                "word_count": len(chunk.split())
            }
            all_chunks.append(chunk_obj)
            chunk_counter += 1

    print(f"\n✅ Total chunks created: {chunk_counter}")
    return all_chunks

#save chunks to json file for later embedding
def save_chunks(chunks: list, output_path: str):
    """Saves chunks to JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved {len(chunks)} chunks to {output_path}")


# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 AgriAssist — Loading Knowledge Base Sources")
    print("=" * 50)

    # Load all sources
    all_chunks = load_all_sources()

    # Save chunks to file
    if all_chunks:
        output_path = "knowledge_base/processed/chunks.json"
        save_chunks(all_chunks, output_path)
    
    # Show summary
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
    