"""
Simple sequential embedder evaluation — no LangGraph, no parallelism.

Usage:
    python -m evaluator.embedder_eval
    python -m evaluator.embedder_eval --top-k 5
    python -m evaluator.embedder_eval --embedders minilm bge bm25
    python -m evaluator.embedder_eval --questions 5   # limit questions per run
"""

import sys
import os
import argparse
import re
import json
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import cfg
from lms import get_model
from retriever import TextRetriever
from evaluator.dataset import QUESTIONS

# Use a fast Groq model for scoring — much lower latency than DeepSeek
_scorer = get_model("qwen-32b")

_PROMPT = """\
You are evaluating a retrieval system for an agricultural AI assistant for Nigerian farmers.

Question: {question}
Retrieved chunks:
{chunks}

Score relevance 1-5 (1=unrelated, 5=fully answers the question).
Reply with JSON only: {{"score": <int>, "reason": "<one sentence>"}}
"""


def score(question: str, docs: list) -> tuple[int, str]:
    chunks = "\n\n".join(f"[{i}] {d['text'][:200]}" for i, d in enumerate(docs, 1))
    try:
        response = _scorer.invoke(
            _PROMPT.format(question=question, chunks=chunks),
            config={"timeout": 20},
        )
        text = response.content if hasattr(response, "content") else str(response)
        m = re.search(r'\{.*?\}', text, re.DOTALL)
        if m:
            data = json.loads(m.group())
            return int(data.get("score", 1)), data.get("reason", "")
    except Exception as e:
        return 1, f"scorer error: {e}"
    return 1, "parse error"


def evaluate(embedders: list[str], questions: list[dict], top_k: int, use_llm: bool = True):
    results = defaultdict(list)

    for emb in embedders:
        print(f"\n-- {emb} --")
        try:
            retriever = TextRetriever(embedder=emb)
        except Exception as e:
            print(f"  skip: {e}")
            continue

        for q in questions:
            question = q["question"]
            try:
                docs = retriever.search(question, top_k=top_k)
            except Exception as e:
                print(f"  ERR: {e}")
                results[emb].append(0)
                continue

            if not docs:
                print(f"  [no results]")
                results[emb].append(0)
                continue

            if not use_llm:
                # Proxy: count retrieved docs as a hit-rate score
                print(f"  retrieved={len(docs)}")
                results[emb].append(len(docs))
                continue

            s, reason = score(question, docs)
            print(f"  score={s}  {reason[:70]}")
            results[emb].append(s)

    print("\n" + "=" * 50)
    print("  EMBEDDER RANKING (mean relevance 1-5)")
    print("=" * 50)
    ranked = sorted(
        [(emb, scores) for emb, scores in results.items()],
        key=lambda x: sum(x[1]) / len(x[1]),
        reverse=True,
    )
    for rank, (emb, scores) in enumerate(ranked, 1):
        mean = sum(scores) / len(scores)
        bar = "".join(str(s) for s in scores)
        print(f"  {rank}. {emb:<12} mean={mean:.2f}  [{bar}]")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=cfg["retrieval"]["top_k_final"])
    parser.add_argument("--embedders", nargs="+", default=cfg["embedders"]["build"])
    parser.add_argument("--questions", type=int, default=len(QUESTIONS),
                        help="Max questions to evaluate (default: all)")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM scoring — show retrieval hit counts only")
    args = parser.parse_args()

    questions = QUESTIONS[: args.questions]
    print(f"AgriAssist — Embedder Eval")
    print(f"Embedders : {args.embedders}")
    print(f"Questions : {len(questions)}  Top-k: {args.top_k}")

    evaluate(args.embedders, questions, args.top_k, use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
