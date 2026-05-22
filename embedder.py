import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import pickle
import numpy as np
import faiss

from config import cfg


EMBEDDER_CONFIGS = {
    "minilm": {
        "type": "sentence_transformer",
        "model_name": "all-MiniLM-L6-v2",
        "index_prefix": "minilm",
        "description": "all-MiniLM-L6-v2 (384 dims)",
    },
    "mpnet": {
        "type": "huggingface",
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "index_prefix": "mpnet",
        "description": "all-mpnet-base-v2 (768 dims)",
    },
    "nomic": {
        "type": "sentence_transformer",
        "model_name": "nomic-ai/nomic-embed-text-v1.5",
        "index_prefix": "nomic",
        "description": "nomic-embed-text-v1.5 (768 dims)",
        "trust_remote_code": True,
    },
    "bge": {
        "type": "sentence_transformer",
        "model_name": "BAAI/bge-large-en-v1.5",
        "index_prefix": "bge",
        "description": "bge-large-en-v1.5 (1024 dims)",
    },
    "openai": {
        "type": "openai",
        "model_name": "text-embedding-3-small",
        "index_prefix": "openai",
        "description": "OpenAI text-embedding-3-small (1536 dims)",
    },
    "bm25": {
        "type": "bm25",
        "model_name": None,
        "index_prefix": "bm25",
        "description": "BM25 keyword retrieval (no vectors)",
    },
}


# ── Model Loaders ──────────────────────────────────────────────

def load_model(embedder: str):
    config = EMBEDDER_CONFIGS[embedder]
    kind   = config["type"]
    print(f"Loading {config['description']}...")

    if kind == "sentence_transformer":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(
            config["model_name"],
            trust_remote_code=config.get("trust_remote_code", False),
        )

    elif kind == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        model = HuggingFaceEmbeddings(
            model_name=config["model_name"],
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    elif kind == "openai":
        from langchain_openai import OpenAIEmbeddings
        model = OpenAIEmbeddings(model=config["model_name"])

    elif kind == "bm25":
        model = None

    print(f"✅ Model ready")
    return model


# ── Embed chunks ───────────────────────────────────────────────

def embed_chunks(chunks: list, model, embedder: str) -> np.ndarray:
    # Converts every text chunk into a vector using the chosen model.
    # The output is a 2-D numpy array of shape (num_chunks, vector_size),
    # where each row is the numeric value representing the meaning of one chunk.
    # BM25 is the exception — it returns a BM25Okapi object instead of an array.
    print(f"⏳ Embedding {len(chunks)} chunks with {embedder}...")
    texts = [chunk["text"] for chunk in chunks]

    kind = EMBEDDER_CONFIGS[embedder]["type"]

    if kind == "sentence_transformer":
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

    elif kind == "huggingface":
        raw = model.embed_documents(texts)
        embeddings = np.array(raw, dtype=np.float32)

    elif kind == "openai":
        raw = model.embed_documents(texts)
        embeddings = np.array(raw, dtype=np.float32)

    elif kind == "bm25":
        from rank_bm25 import BM25Okapi
        tokenised = [text.lower().split() for text in texts]
        embeddings = BM25Okapi(tokenised)
        print(f"✅ BM25 index built over {len(tokenised)} documents")
        return embeddings

    print(f"✅ Created embeddings: {embeddings.shape}")
    return embeddings


# ── Build FAISS index ─────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    # Organises all vectors into a FAISS "filing cabinet" for fast similarity
    # search. normalize_L2 rescales every vector to length 1 so that the
    # Inner Product (IP) score becomes equivalent to cosine similarity —
    # meaning we rank by topic closeness, not by how long the text was.
    # IndexFlatIP does an exact (brute-force) search; fine for small corpora.
    dimension = embeddings.shape[1]
    print(f"⏳ Building FAISS index (dimension: {dimension})...")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"✅ FAISS index built with {index.ntotal} vectors")
    return index


# ── Save / Load ───────────────────────────────────────────────

def save_index(index, chunks: list, index_dir: str, prefix: str):
    # Persists the index and the original chunk texts to disk.
    # Neural embedders save a FAISS binary + metadata JSON.
    # BM25 saves a pickle of the BM25Okapi object + the same metadata JSON,
    # because BM25 scores are computed live at query time from the stored object.
    # Each embedder gets its own subdirectory to keep outputs cleanly separated.
    print(f" inndex_dir {index_dir}, prefix {prefix}")
    embedder_dir = os.path.join(index_dir, prefix)
    os.makedirs(embedder_dir, exist_ok=True)
    metadata_path = os.path.join(embedder_dir, "metadata.json")

    if prefix == "bm25":
        index_path = os.path.join(embedder_dir, "index.pkl")
        with open(index_path, "wb") as f:
            pickle.dump(index, f)
        print(f"💾 BM25 index saved to {index_path}")
    else:
        index_path = os.path.join(embedder_dir, "index.faiss")
        faiss.write_index(index, index_path)
        print(f"💾 FAISS index saved to {index_path}")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"💾 Metadata saved to {metadata_path}")


def load_index(index_dir: str, embedder: str):
    # Reads a previously built index back into memory so the retriever can
    # search it without re-embedding everything. The embedder name determines
    # which subdirectory to load from (e.g. indexes/openai/, indexes/bm25/).
    prefix = EMBEDDER_CONFIGS[embedder]["index_prefix"]
    embedder_dir = os.path.join(index_dir, prefix)
    metadata_path = os.path.join(embedder_dir, "metadata.json")

    if embedder == "bm25":
        index_path = os.path.join(embedder_dir, "index.pkl")
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"BM25 index not found at {index_path}. "
                f"Run: python embedder.py --embedder bm25"
            )
        with open(index_path, "rb") as f:
            index = pickle.load(f)
    else:
        index_path = os.path.join(embedder_dir, "index.faiss")
        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. "
                f"Run: python embedder.py --embedder {embedder}"
            )
        index = faiss.read_index(index_path)

    with open(metadata_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"✅ Loaded {embedder} index with {len(chunks)} documents")
    return index, chunks


# ── Run ───────────────────────────────────────────────────────

CHUNKING_STRATEGIES = {"sentence", "recursive", "semantic", "token"}


def run(embedder: str, index_dir: str = None, chunking: str = None):
    # Orchestrates the full pipeline for one embedder: load chunks → embed →
    # build index → save. BM25 skips the FAISS step since embed_chunks returns
    # the BM25Okapi object directly as the index.
    if index_dir is None:
        index_dir = cfg["embedders"]["index_dir"]
    if chunking is None:
        chunking = cfg["embedders"]["chunking"]
    if chunking not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unknown chunking strategy '{chunking}'. Choose from {CHUNKING_STRATEGIES}")

    config = EMBEDDER_CONFIGS[embedder]
    print(f"\n🌱 AgriAssist — Building Index [{config['description']}] | chunking: {chunking}")
    print("=" * 60)

    chunks_path = f"knowledge_base/processed/chunks_{chunking}.json"
    if not os.path.exists(chunks_path):
        print(f"❌ {chunks_path} not found. Run load_dataset.py first.")
        exit(1)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"📄 Loaded {len(chunks)} chunks from chunks_{chunking}.json")

    model = load_model(embedder)
    result = embed_chunks(chunks, model, embedder)

    if embedder == "bm25":
        index = result  # BM25Okapi object is the index itself
    else:
        index = build_faiss_index(result)

    save_index(index, chunks, index_dir, config["index_prefix"])

    ext = "pkl" if embedder == "bm25" else "faiss"
    print(f"\n✅ Done — {embedder} index ready")
    print(f"   Chunks:   chunks_{chunking}.json")
    print(f"   Index:    {index_dir}/{config['index_prefix']}/index.{ext}")
    print(f"   Metadata: {index_dir}/{config['index_prefix']}/metadata.json")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build AgriAssist embedding indexes")
    parser.add_argument(
        "--embedder", nargs="+", default=None,
        help="Embedder(s) to build. Defaults to embedders.build in config.yaml"
    )
    parser.add_argument(
        "--chunking", default=None,
        choices=sorted(CHUNKING_STRATEGIES),
        help="Chunking strategy to use. Defaults to embedders.chunking in config.yaml"
    )
    parser.add_argument("--index-dir", default=None, help="Override index output directory")
    args = parser.parse_args()

    _build_list = args.embedder or cfg["embedders"]["build"]
    _index_dir  = args.index_dir or cfg["embedders"]["index_dir"]
    _chunking   = args.chunking  or cfg["embedders"]["chunking"]

    print(f"🌱 Building indexes for: {_build_list} | chunking: {_chunking}")
    for name in _build_list:
        run(name, index_dir=_index_dir, chunking=_chunking)
