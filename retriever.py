import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class TextRetriever:
    """
    Searches the FAISS text index using a query string.
    Returns top-k most relevant chunks.
    """

    def __init__(self, index_dir: str = "indexes"):
        self.model = None
        self.index = None
        self.chunks = None
        self.index_dir = index_dir
        self._load()


    def _load(self):
        """Loads model and index from disk."""
        print("⏳ Loading retriever...")

        # Load Sentence-BERT
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Load FAISS index
        index_path = f"{self.index_dir}/text_index.faiss"
        self.index = faiss.read_index(index_path)

        # Load chunk metadata
        metadata_path = f"{self.index_dir}/text_metadata.json"
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        print(f"✅ Retriever ready — {self.index.ntotal} chunks indexed")



    def search(self, query: str, top_k: int = 3, state: str = None, zone: str = None,season: str = None) -> list:
                """
                Searches index for most relevant chunks.

                Args:
                    query: farmer's question as text
                    top_k: number of results to return

                Returns:
                    List of dicts with text, source, score
                """

                # Enrich query if location provided
                if state or zone:
                    enriched_query = f"{query}"
                    if state:
                        enriched_query += f" {state} Nigeria."
                    if zone:
                        enriched_query += f" {zone} farming zone."
                    if season:
                        enriched_query += f" {season} season."
                    enriched_query += " Cassava disease management."
                else:
                    enriched_query = query
                # Convert query to vector
                # Must happen AFTER encoding
                query_vector = self.model.encode(
                    [enriched_query],
                    convert_to_numpy=True
                )

                # Normalise for cosine similarity
                faiss.normalize_L2(query_vector)

                # Search faiss
                scores, indices = self.index.search(query_vector, top_k)

                # Build results
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx == -1:
                        # FAISS returns -1 when fewer results than top_k
                        continue

                    chunk = self.chunks[idx]
                    results.append({
                        "text": chunk["text"],
                        "source": chunk["title"],
                        "url": chunk["url"],
                        "chunk_id": chunk["chunk_id"],
                        "score": round(float(score), 4),
                        "crop": chunk["crop"]
                    })

                return results

    def format_for_prompt(self, results: list) -> str:
                """
                Formats retrieved chunks into a string
                ready to inject into Claude RAG prompt.
                """
                if not results:
                    return "No relevant knowledge found."

                formatted = "RETRIEVED KNOWLEDGE:\n"
                formatted += "─" * 40 + "\n"

                for i, result in enumerate(results, 1):
                    formatted += f"\n[{i}] Source: {result['source']}\n"
                    formatted += f"    Relevance Score: {result['score']}\n"
                    formatted += f"    Content: {result['text']}\n"

                return formatted
    
# ── Test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 Testing Text Retriever")
    print("=" * 50)

    retriever = TextRetriever()

    # ── Test 1: Basic query ───────────────────────────────────
    print("\n📍 TEST 1 — Basic query (no location)")
    results = retriever.search(
        "cassava leaf yellow brown patches",
        top_k=3
    )
    print(f"Results: {len(results)}")
    for r in results:
        print(f"  [{r['score']}] {r['source']}")
        print(f"  → {r['text'][:100]}...")

    # ── Test 2: Enriched query with location ──────────────────
    print("\n📍 TEST 2 — Enriched query (Benue, Guinea Savanna)")
    results = retriever.search(
        "cassava leaf yellow brown patches",
        top_k=3,
        state="Benue",
        zone="Guinea Savanna",
        season="dry season"
    )
    print(f"Results: {len(results)}")
    for r in results:
        print(f"  [{r['score']}] {r['source']}")
        print(f"  → {r['text'][:100]}...")

    # ── Test 3: Pidgin query ──────────────────────────────────
    print("\n📍 TEST 3 — Pidgin query")
    results = retriever.search(
        "my cassava leaf don yellow and e get brown spot",
        top_k=3,
        state="Lagos",
        zone="Rainforest"
    )
    print(f"Results: {len(results)}")
    for r in results:
        print(f"  [{r['score']}] {r['source']}")
        print(f"  → {r['text'][:100]}...")

    # ── Test 4: Growing advice query ─────────────────────────
    print("\n📍 TEST 4 — Growing advice query")
    results = retriever.search(
        "when should I plant cassava and how to maintain it",
        top_k=3,
        state="Kogi",
        zone="Guinea Savanna"
    )
    print(f"Results: {len(results)}")
    for r in results:
        print(f"  [{r['score']}] {r['source']}")
        print(f"  → {r['text'][:100]}...")

    # ── Test 5: Format for prompt ─────────────────────────────
    print("\n📍 TEST 5 — Format for Claude prompt")
    results = retriever.search("cassava mosaic disease", top_k=2)
    print(retriever.format_for_prompt(results))

    # ── Compare enriched vs basic ─────────────────────────────
    print("\n📍 COMPARISON — Basic vs Enriched scores")
    query = "cassava disease treatment"

    basic = retriever.search(query, top_k=3)
    enriched = retriever.search(
        query, top_k=3,
        state="Benue",
        zone="Guinea Savanna",
        season="dry season"
    )

    print("\nBasic query scores:")
    for r in basic:
        print(f"  [{r['score']}] {r['source'][:50]}")

    print("\nEnriched query scores:")
    for r in enriched:
        print(f"  [{r['score']}] {r['source'][:50]}")