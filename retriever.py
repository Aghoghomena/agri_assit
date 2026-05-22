import numpy as np
import faiss

from config import cfg
from embedder import load_index, load_model


class TextRetriever:
    # Searches the knowledge base index for chunks relevant to a query.
    # Supports four backends — minilm, mpnet, openai (dense FAISS search)
    # and bm25 (sparse keyword search). The chosen embedder must have a
    # pre-built index under indexes/<embedder>/ before the retriever is used.

    def __init__(self, embedder: str = None, index_dir: str = None):
        self.embedder  = embedder  or cfg["embedders"]["default"]
        self.index_dir = index_dir or cfg["embedders"]["index_dir"]
        self.model = None
        self.index = None
        self.chunks = None
        self._load()

    def _load(self):
        # Loads the index and the model used to encode queries.
        # Both are kept in memory so repeated searches don't hit disk.
        print(f"⏳ Loading retriever [{self.embedder}]...")
        self.index, self.chunks = load_index(self.index_dir, self.embedder)
        self.model = load_model(self.embedder)
        print(f"✅ Retriever ready — {len(self.chunks)} chunks indexed")

    def _enrich_query(self, query: str, state: str, zone: str, season: str) -> str:
        # Appends location and season context to the raw query so the search
        # returns results that are geographically and temporally relevant.
        if not (state or zone or season):
            return query
        enriched = query
        if state:
            enriched += f" {state} Nigeria."
        if zone:
            enriched += f" {zone} farming zone."
        if season:
            enriched += f" {season} season."
        enriched += " Cassava disease management."
        return enriched

    def _encode_query(self, query: str) -> np.ndarray:
        from embedder import EMBEDDER_CONFIGS
        kind = EMBEDDER_CONFIGS[self.embedder]["type"]

        if kind == "sentence_transformer":
            vec = self.model.encode([query], convert_to_numpy=True)
        else:
            # huggingface and openai LangChain embedders use embed_query
            raw = self.model.embed_query(query)
            vec = np.array([raw], dtype=np.float32)

        faiss.normalize_L2(vec)
        return vec

    def _search_faiss(self, query: str, top_k: int) -> list:
        # Encodes the query, queries the FAISS index, then maps returned
        # integer positions back to the original chunk text via self.chunks.
        query_vec = self._encode_query(query)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                # FAISS returns -1 when the index has fewer vectors than top_k
                continue
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["title"],
                "url": chunk["url"],
                "chunk_id": chunk["chunk_id"],
                "score": round(float(score), 4),
                "crop": chunk["crop"],
            })
        return results

    def _search_bm25(self, query: str, top_k: int) -> list:
        # Tokenises the query and scores every document using BM25.
        # BM25 rewards chunks that contain rare query words frequently,
        # so it complements dense search which focuses on overall meaning.
        tokenized = query.lower().split()
        scores = self.index.get_scores(tokenized)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] == 0:
                continue
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["title"],
                "url": chunk["url"],
                "chunk_id": chunk["chunk_id"],
                "score": round(float(scores[idx]), 4),
                "crop": chunk["crop"],
            })
        return results

    def search(
        self,
        query: str,
        top_k: int = None,
        state: str = None,
        zone: str = None,
        season: str = None,
    ) -> list:
        # Main entry point. Enriches the query with location context, then
        # dispatches to the appropriate search backend based on the embedder.
        if top_k is None:
            top_k = cfg["retrieval"]["top_k_candidates"]
        enriched = self._enrich_query(query, state, zone, season)
        if self.embedder == "bm25":
            return self._search_bm25(enriched, top_k)
        return self._search_faiss(enriched, top_k)

    def format_for_prompt(self, results: list) -> str:
        # Formats retrieved chunks into a labelled block ready to inject into
        # a RAG prompt so the LLM knows which source each passage came from.
        if not results:
            return "No relevant knowledge found."

        formatted = "RETRIEVED KNOWLEDGE:\n"
        formatted += "─" * 40 + "\n"
        for i, result in enumerate(results, 1):
            formatted += f"\n[{i}] Source: {result['source']}\n"
            if result.get("url"):
                formatted += f"    URL: {result['url']}\n"
            formatted += f"    Relevance Score: {result['score']}\n"
            formatted += f"    Content: {result['text']}\n"
        return formatted


class MultiRetriever:
    # Runs the same query through all available embedders and merges the
    # results into a single ranked list using Reciprocal Rank Fusion (RRF).
    #
    # RRF formula: rrf_score(chunk) = Σ  1 / (k + rank_in_embedder)
    #   — k=60 dampens the influence of top-ranked outliers
    #   — a chunk that ranks #1 in three embedders scores much higher than
    #     one that ranks #1 in only one, so consistent results rise to the top
    #   — chunks are deduplicated by chunk_id before re-ranking

    RRF_K = 60

    def __init__(self, embedders: list = None, index_dir: str = None):
        # Loads a TextRetriever for each requested embedder, silently skipping
        # any whose index hasn't been built yet so a missing index doesn't
        # prevent the others from working.
        if embedders is None:
            embedders = cfg["embedders"]["build"]
        if index_dir is None:
            index_dir = cfg["embedders"]["index_dir"]

        self.retrievers = {}
        for name in embedders:
            try:
                self.retrievers[name] = TextRetriever(embedder=name, index_dir=index_dir)
            except FileNotFoundError as e:
                print(f"⚠ Skipping {name} — {e}")

        if not self.retrievers:
            raise RuntimeError("No indexes found. Run embedder.py --all first.")

        print(f"✅ MultiRetriever ready with: {list(self.retrievers.keys())}")

    def rrf_merge(self, ranked_lists: list[list], top_k: int) -> list:
        # Merges multiple ranked result lists into one using Reciprocal Rank Fusion.
        rrf_scores = {}
        chunk_store = {}

        for results in ranked_lists:
            for rank, result in enumerate(results, start=1):
                cid = result["chunk_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0) + 1 / (self.RRF_K + rank)
                if cid not in chunk_store:
                    chunk_store[cid] = result

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        merged = []
        for cid, score in ranked[:top_k]:
            result = dict(chunk_store[cid])
            result["score"] = round(score, 6)
            merged.append(result)
        return merged

    def search(
        self,
        query: str,
        top_k: int = None,
        state: str = None,
        zone: str = None,
        season: str = None,
    ) -> list:
        if top_k is None:
            top_k = cfg["retrieval"]["top_k_final"]
        candidate_k = top_k * 2

        ranked_lists = [
            retriever.search(query, top_k=candidate_k, state=state, zone=zone, season=season)
            for retriever in self.retrievers.values()
        ]
        return self.rrf_merge(ranked_lists, top_k)

    def _build_chunk_lookup(self) -> dict:
        chunks = next(iter(self.retrievers.values())).chunks
        return {c["chunk_id"]: c for c in chunks}

    def expand_context(self, results: list) -> list:
        # For each result, attaches the chunk immediately before and after it
        # from the same source so the LLM has surrounding context.
        lookup = self._build_chunk_lookup()
        expanded = []
        for result in results:
            chunk = lookup.get(result["chunk_id"], {})
            source_id = chunk.get("source_id", "")
            idx = chunk.get("chunk_index", 0)
            total = chunk.get("total_chunks", 1)

            prev_id = f"{source_id}_{idx - 1:03d}" if idx > 0 else None
            next_id = f"{source_id}_{idx + 1:03d}" if idx < total - 1 else None

            r = dict(result)
            r["context_before"] = lookup[prev_id]["text"] if prev_id and prev_id in lookup else None
            r["context_after"]  = lookup[next_id]["text"] if next_id and next_id in lookup else None
            expanded.append(r)
        return expanded

    def format_for_prompt(self, results: list) -> str:
        if not results:
            return "No relevant knowledge found."

        formatted = "RETRIEVED KNOWLEDGE:\n"
        formatted += "─" * 40 + "\n"
        for i, result in enumerate(results, 1):
            formatted += f"\n[{i}] Source: {result['source']}\n"
            if result.get("url"):
                formatted += f"    URL: {result['url']}\n"
            formatted += f"    RRF Score: {result['score']}\n"
            if result.get("context_before"):
                formatted += f"    [Before] {result['context_before']}\n"
            formatted += f"    [Match]  {result['text']}\n"
            if result.get("context_after"):
                formatted += f"    [After]  {result['context_after']}\n"
        return formatted


class Reranker:
    # Re-scores a list of retrieved chunks against the original query using a
    # more powerful model than the one used for initial retrieval.
    #
    # Supports two backends:
    #   "cross_encoder" — sentence-transformers CrossEncoder (ms-marco-MiniLM-L-6-v2).
    #       Scores every (query, chunk) pair jointly; no API key required.
    #   "flashrank"     — FlashRank local reranker (ms-marco-MiniLM-L-12-v2).
    #       Faster and lighter than cross_encoder; also fully local.
    #
    # When both are given, each produces a score per chunk, both are min-max
    # normalised to [0,1] so their scales match, then averaged into one final
    # score. This rewards chunks that both models agree are relevant.

    VALID = {"cross_encoder", "flashrank"}

    def __init__(self, rerankers=None):
        # rerankers can be a single string, a list, or None to use config.yaml.
        if rerankers is None:
            rerankers = cfg["reranker"]["models"]
        if isinstance(rerankers, str):
            rerankers = [rerankers]
        unknown = set(rerankers) - self.VALID
        if unknown:
            raise ValueError(f"Unknown reranker(s): {unknown}. Choose from {self.VALID}")
        self.rerankers = rerankers
        self._models = {}
        self._load()

    def _load(self):
        # Loads each model once at construction so rerank() calls are fast.
        if "cross_encoder" in self.rerankers:
            from sentence_transformers import CrossEncoder
            self._models["cross_encoder"] = CrossEncoder(
                "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            print("✅ Cross-encoder reranker loaded")

        if "flashrank" in self.rerankers:
            from flashrank import Ranker
            self._models["flashrank"] = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
            print("✅ FlashRank reranker loaded")

    def _score_cross_encoder(self, query: str, results: list) -> list:
        # Feeds (query, chunk_text) pairs to the CrossEncoder and returns
        # one raw logit score per chunk — higher means more relevant.
        model = self._models["cross_encoder"]
        pairs = [(query, r["text"]) for r in results]
        scores = model.predict(pairs)
        return scores.tolist()

    def _score_flashrank(self, query: str, results: list) -> list:
        # Passes all chunks through FlashRank's reranker and maps scores back
        # to the original list order (FlashRank returns items sorted by score).
        from flashrank import RerankRequest
        ranker = self._models["flashrank"]
        passages = [{"id": i, "text": r["text"]} for i, r in enumerate(results)]
        response = ranker.rerank(RerankRequest(query=query, passages=passages))
        scores = [0.0] * len(results)
        for item in response:
            scores[item["id"]] = item["score"]
        return scores

    def _normalize(self, scores: list) -> list:
        # Min-max normalises a score list to [0, 1] so cross-encoder logits
        # and FlashRank scores can be directly averaged.
        lo, hi = min(scores), max(scores)
        if hi == lo:
            return [1.0] * len(scores)
        return [(s - lo) / (hi - lo) for s in scores]

    def rerank(self, query: str, results: list, top_k: int = None) -> list:
        # Scores all candidates, optionally with both rerankers, then returns
        # the top_k chunks sorted by the final averaged score.
        if not results:
            return results
        if top_k is None:
            top_k = cfg["retrieval"]["top_k_final"]

        all_scores = []
        for name in self.rerankers:
            if name == "cross_encoder":
                raw = self._score_cross_encoder(query, results)
            else:
                raw = self._score_flashrank(query, results)
            all_scores.append(self._normalize(raw))

        # Average across however many rerankers were used (1 or 2)
        final = [
            sum(all_scores[r][i] for r in range(len(self.rerankers))) / len(self.rerankers)
            for i in range(len(results))
        ]

        scored = sorted(zip(final, results), key=lambda x: x[0], reverse=True)
        reranked = []
        for score, result in scored[:top_k]:
            r = dict(result)
            r["score"] = round(score, 4)
            reranked.append(r)
        return reranked


# ── Test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🌱 Testing MultiRetriever — RRF across all embedders")
    print("=" * 50)

    TEST_QUERY = "cassava leaf yellow brown patches"

    retriever = MultiRetriever()

    # Basic query
    print("\n📍 Basic query")
    results = retriever.search(TEST_QUERY)
    for r in results:
        print(f"  [{r['score']}] {r['source']}")
        print(f"  → {r['text'][:100]}...")

    # Enriched query with location
    print("\n📍 Enriched query (Benue, Guinea Savanna, dry season)")
    results = retriever.search(
        TEST_QUERY,
        state="Benue", zone="Guinea Savanna", season="dry season"
    )
    for r in results:
        print(f"  [{r['score']}] {r['source']}")
        print(f"  → {r['text'][:100]}...")

    # Prompt format with surrounding context
    print("\n📍 Formatted for prompt (with context expansion)")
    results = retriever.search("cassava mosaic disease")
    results = retriever.expand_context(results)
    print(retriever.format_for_prompt(results))
