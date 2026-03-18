import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# ── Model Loader ───────────────────────────────────────────────
def load_model():
    """
    Loads Sentence-BERT model.
    Downloads automatically on first run — about 90MB.
    """
    print("Loading Sentence-BERT model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ Model loaded")
    return model


# ── Embed chunks using Sentence-BERT ──────────────────────────────────────────────
def embed_chunks(chunks: list, model) -> np.ndarray:
    """
    Converts text chunks into vectors.
    Returns a numpy array of shape (num_chunks, 384)
    """
    print(f"⏳ Embedding {len(chunks)} chunks...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"✅ Created embeddings: {embeddings.shape}")
    return embeddings


# ── Build FAISS index ─────────────────────────────────────────
def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Builds a FAISS index from embeddings.
    Uses cosine similarity via Inner Product on normalised vectors.
    """
    dimension = embeddings.shape[1]
    print(f"⏳ Building FAISS index (dimension: {dimension})...")

    # Normalise vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    # Create index
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    print(f"✅ FAISS index built with {index.ntotal} vectors")
    return index


# ── Save everything ───────────────────────────────────────────
def save_index(index, chunks: list, index_dir: str):
    """
    Saves FAISS index and chunk metadata to disk.
    We save chunks separately so we can retrieve
    the original text when FAISS returns a match.
    """
    os.makedirs(index_dir, exist_ok=True)

    # Save FAISS index
    index_path = os.path.join(index_dir, "text_index.faiss")
    faiss.write_index(index, index_path)
    print(f"💾 FAISS index saved to {index_path}")

    # Save chunk metadata alongside index
    # This is our lookup table — when FAISS returns
    # index position 42 we look up chunks[42] to get the text
    metadata_path = os.path.join(index_dir, "text_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"💾 Metadata saved to {metadata_path}")


# ── Load index ────────────────────────────────────────────────
def load_index(index_dir: str):
    """
    Loads FAISS index and chunk metadata from disk.
    Called by retriever.py at query time.
    """
    index_path = os.path.join(index_dir, "text_index.faiss")
    metadata_path = os.path.join(index_dir, "text_metadata.json")

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. "
            "Run embedder.py first."
        )

    index = faiss.read_index(index_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"✅ Loaded FAISS index with {index.ntotal} vectors")
    return index, chunks


# ── Run ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 AgriAssist — Building Text Knowledge Base Index")
    print("=" * 50)

    # Load chunks from previous knowledege base loading step
    chunks_path = "knowledge_base/processed/chunks.json"
    if not os.path.exists(chunks_path):
        print("❌ chunks.json not found. Run load_sources.py first.")
        exit(1)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"📄 Loaded {len(chunks)} chunks")

    # Build index
    model = load_model()
    embeddings = embed_chunks(chunks, model)
    index = build_faiss_index(embeddings)

    # Save
    save_index(index, chunks, "indexes")

    print("\n✅ Done — text index ready")
    print(f"   Index location: indexes/text_index.faiss")
    print(f"   Metadata location: indexes/text_metadata.json")