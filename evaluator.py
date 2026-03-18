import json
from retriever import TextRetriever
from datetime import datetime


retriever = TextRetriever()


# ── Test queries ──────────────────────────────────────────────
# Each query has a ground truth — the source we expect
# to appear in the top results based on our knowledge base

EVAL_QUERIES = [
    {
        "query": "cassava mosaic disease symptoms treatment",
        "state": "Lagos",
        "zone": "Rainforest",
        "expected_source_keywords": ["mosaic", "iita", "cassava"],
        "description": "English — CMD treatment"
    },
    {
        "query": "my cassava leaf don yellow and e get brown spot",
        "state": "Ogun",
        "zone": "Rainforest",
        "expected_source_keywords": ["mosaic", "iita", "cassava"],
        "description": "Pidgin — yellow leaf"
    },
    {
        "query": "cassava bacterial blight tip die back",
        "state": "Benue",
        "zone": "Guinea Savanna",
        "expected_source_keywords": ["bacterial", "iita", "cassava"],
        "description": "English — bacterial blight"
    },
    {
        "query": "when should I plant cassava Nigeria",
        "state": "Kogi",
        "zone": "Guinea Savanna",
        "expected_source_keywords": ["plant", "growing", "season"],
        "description": "English — planting advice"
    },
    {
        "query": "wetin I go use kill whitefly cassava",
        "state": "Rivers",
        "zone": "Rainforest",
        "expected_source_keywords": ["whitefly", "pest", "cassava"],
        "description": "Pidgin — whitefly control"
    },
    {
        "query": "cassava root rot waterlogged soil",
        "state": "Rivers",
        "zone": "Rainforest",
        "expected_source_keywords": ["rot", "root", "cassava"],
        "description": "English — root rot"
    },
    {
        "query": "best cassava variety resistant disease Nigeria",
        "state": "Enugu",
        "zone": "Derived Savanna",
        "expected_source_keywords": ["variety", "resistant", "tme"],
        "description": "English — variety selection"
    },
    {
        "query": "Ewe cassava mi ti di ofeefee ati brown",
        "state": "Ogun",
        "zone": "Rainforest",
        "expected_source_keywords": ["mosaic", "cassava", "disease"],
        "description": "Yoruba — yellow leaf"
    },
    {
        "query": "drought stress cassava dry season",
        "state": "Kano",
        "zone": "Sudan Savanna",
        "expected_source_keywords": ["drought", "dry", "cassava"],
        "description": "English — drought stress"
    },
    {
        "query": "cassava brown streak disease control",
        "state": "Lagos",
        "zone": "Rainforest",
        "expected_source_keywords": ["brown", "streak", "cassava"],
        "description": "English — brown streak"
    },
]


# ── Evaluation functions ──────────────────────────────────────

def is_relevant(result: dict, expected_keywords: list) -> bool:
    """
    Checks if a result is relevant by looking for
    expected keywords in the source name or text.
    A result is relevant if ANY keyword matches.
    """
    text_to_check = (
        result["source"].lower() + " " +
        result["text"].lower()
    )
    return any(
        keyword.lower() in text_to_check
        for keyword in expected_keywords
    )


def precision_at_k(results: list, expected_keywords: list, k: int) -> float:
    """
    Precision@k — of top k results how many are relevant?
    """
    if not results:
        return 0.0
    top_k = results[:k]
    relevant = sum(
        1 for r in top_k
        if is_relevant(r, expected_keywords)
    )
    return round(relevant / k, 4)


def reciprocal_rank(results: list, expected_keywords: list) -> float:
    """
    Reciprocal Rank — 1/rank of first relevant result.
    If first result is relevant = 1.0
    If second result is relevant = 0.5
    If third result is relevant = 0.33
    If none relevant = 0.0
    """
    for i, result in enumerate(results, 1):
        if is_relevant(result, expected_keywords):
            return round(1.0 / i, 4)
    return 0.0


def run_comparison():
    """
    Runs all queries in two conditions:
    1. Basic — query text only
    2. Enriched — query + state + zone

    Computes Precision@1, Precision@3, and MRR
    for both conditions and compares them.
    """

    print("\n🌱 AgriAssist — Ablation Study")
    print("Comparing Basic vs Enriched Query Retrieval")
    print("=" * 60)

    basic_results = []
    enriched_results = []

    for i, case in enumerate(EVAL_QUERIES, 1):
        print(f"\n[{i}/{len(EVAL_QUERIES)}] {case['description']}")
        print(f"  Query: {case['query'][:50]}")
        print(f"  State: {case['state']} | Zone: {case['zone']}")

        # ── Condition 1: Basic query ──────────────────────────
        basic = retriever.search(
            query=case["query"],
            top_k=3
        )

        basic_p1 = precision_at_k(basic, case["expected_source_keywords"], 1)
        basic_p3 = precision_at_k(basic, case["expected_source_keywords"], 3)
        basic_rr = reciprocal_rank(basic, case["expected_source_keywords"])

        basic_results.append({
            "query": case["query"],
            "description": case["description"],
            "p@1": basic_p1,
            "p@3": basic_p3,
            "rr": basic_rr,
            "top_source": basic[0]["source"] if basic else "none",
            "top_score": basic[0]["score"] if basic else 0
        })

        # ── Condition 2: Enriched query ───────────────────────
        enriched = retriever.search(
            query=case["query"],
            top_k=3,
            state=case["state"],
            zone=case["zone"]
        )

        enriched_p1 = precision_at_k(enriched, case["expected_source_keywords"], 1)
        enriched_p3 = precision_at_k(enriched, case["expected_source_keywords"], 3)
        enriched_rr = reciprocal_rank(enriched, case["expected_source_keywords"])

        enriched_results.append({
            "query": case["query"],
            "description": case["description"],
            "p@1": enriched_p1,
            "p@3": enriched_p3,
            "rr": enriched_rr,
            "top_source": enriched[0]["source"] if enriched else "none",
            "top_score": enriched[0]["score"] if enriched else 0
        })

        # ── Per query comparison ──────────────────────────────
        print(f"\n  {'Metric':<12} {'Basic':>10} {'Enriched':>10} {'Diff':>10}")
        print(f"  {'─'*12} {'─'*10} {'─'*10} {'─'*10}")

        for metric, b_val, e_val in [
            ("P@1",  basic_p1,  enriched_p1),
            ("P@3",  basic_p3,  enriched_p3),
            ("MRR",  basic_rr,  enriched_rr),
        ]:
            diff = round(e_val - b_val, 4)
            diff_str = f"+{diff}" if diff > 0 else str(diff)
            arrow = "⬆" if diff > 0 else ("⬇" if diff < 0 else "=")
            print(f"  {metric:<12} {b_val:>10} {e_val:>10} {diff_str:>8} {arrow}")

        print(f"\n  Basic top:    [{basic[0]['score']}] {basic[0]['source'][:40]}" if basic else "")
        print(f"  Enriched top: [{enriched[0]['score']}] {enriched[0]['source'][:40]}" if enriched else "")

    # ── Overall results ───────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("📊 OVERALL RESULTS")
    print("=" * 60)

    # Calculate averages
    avg_basic_p1  = round(sum(r["p@1"] for r in basic_results) / len(basic_results), 4)
    avg_basic_p3  = round(sum(r["p@3"] for r in basic_results) / len(basic_results), 4)
    avg_basic_mrr = round(sum(r["rr"]  for r in basic_results) / len(basic_results), 4)

    avg_enr_p1    = round(sum(r["p@1"] for r in enriched_results) / len(enriched_results), 4)
    avg_enr_p3    = round(sum(r["p@3"] for r in enriched_results) / len(enriched_results), 4)
    avg_enr_mrr   = round(sum(r["rr"]  for r in enriched_results) / len(enriched_results), 4)

    print(f"\n{'Metric':<15} {'Basic':>10} {'Enriched':>10} {'Improvement':>12}")
    print(f"{'─'*15} {'─'*10} {'─'*10} {'─'*12}")

    for metric, b_val, e_val in [
        ("Precision@1",  avg_basic_p1,  avg_enr_p1),
        ("Precision@3",  avg_basic_p3,  avg_enr_p3),
        ("MRR",          avg_basic_mrr, avg_enr_mrr),
    ]:
        diff = round(e_val - b_val, 4)
        diff_pct = round((diff / b_val * 100) if b_val > 0 else 0, 1)
        diff_str = f"+{diff} (+{diff_pct}%)" if diff >= 0 else f"{diff} ({diff_pct}%)"
        print(f"{metric:<15} {b_val:>10} {e_val:>10} {diff_str:>12}")

    # ── Verdict ───────────────────────────────────────────────
    print("\n📋 VERDICT:")
    if avg_enr_p1 > avg_basic_p1:
        print("  ✅ Query enrichment IMPROVES retrieval accuracy")
        print(f"  ✅ Precision@1 improved by "
              f"{round((avg_enr_p1 - avg_basic_p1) * 100, 1)}%")
    elif avg_enr_p1 == avg_basic_p1:
        print("  ➡️  Query enrichment shows NO CHANGE in Precision@1")
        print("  ➡️  Both conditions perform equally")
    else:
        print("  ⚠️  Query enrichment DECREASES Precision@1")
        print("  ⚠️  Basic query performs better for this knowledge base")

    # ── Save results ──────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "timestamp": timestamp,
        "total_queries": len(EVAL_QUERIES),
        "basic": {
            "avg_precision_at_1": avg_basic_p1,
            "avg_precision_at_3": avg_basic_p3,
            "avg_mrr": avg_basic_mrr,
            "per_query": basic_results
        },
        "enriched": {
            "avg_precision_at_1": avg_enr_p1,
            "avg_precision_at_3": avg_enr_p3,
            "avg_mrr": avg_enr_mrr,
            "per_query": enriched_results
        }
    }

    output_path = f"evaluation_results_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Full results saved to: {output_path}")
    print("=" * 60)


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    run_comparison()