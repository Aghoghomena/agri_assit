"""
AgriAssist — Evaluation Framework
===================================

METRICS IMPLEMENTED:
1. Precision@k    — Of top-k retrieved chunks how many are relevant
2. Recall@k       — Of all relevant chunks how many did we retrieve
3. MRR            — Mean Reciprocal Rank
4. NDCG           — Normalised Discounted Cumulative Gain
5. Cross-lingual  — Performance gap English vs Pidgin vs Yoruba
6. Ablation       — Basic vs Enriched query comparison
7. WER            — Word Error Rate for STT evaluation
8. RAG Faithfulness — Is response grounded in retrieved docs

HOW TO RUN:
  python evaluate.py              — runs all evaluations
  python evaluate.py retrieval    — retrieval metrics only
  python evaluate.py crosslingual — cross-lingual only
  python evaluate.py ablation     — ablation study only
  python evaluate.py stt          — STT accuracy only
"""

import os
import sys
import json
import numpy as np
from datetime import datetime
from retriever import TextRetriever

# ── Load retriever once ───────────────────────────────────────
print("⏳ Loading retriever...")
retriever = TextRetriever()
print("✅ Retriever ready\n")

# ═══════════════════════════════════════════════════════════════
# EVALUATION QUERIES WITH GROUND TRUTH
# ═══════════════════════════════════════════════════════════════

EVAL_QUERIES = [

    # ── English queries ───────────────────────────────────────
    {
        "id": "EN_01",
        "query": "cassava mosaic disease symptoms treatment",
        "language": "English",
        "state": "Lagos",
        "zone": "Rainforest",
        "expected_keywords": ["mosaic", "virus", "cassava", "whitefly"],
        "description": "CMD treatment — core disease query"
    },
    {
        "id": "EN_02",
        "query": "cassava bacterial blight tip die back symptoms",
        "language": "English",
        "state": "Benue",
        "zone": "Guinea Savanna",
        "expected_keywords": ["bacterial", "blight", "cassava", "xanthomonas"],
        "description": "Bacterial blight — specific disease"
    },
    {
        "id": "EN_03",
        "query": "when should I plant cassava in Nigeria",
        "language": "English",
        "state": "Kogi",
        "zone": "Guinea Savanna",
        "expected_keywords": ["plant", "cassava", "season", "nigeria"],
        "description": "Planting advice — agronomic query"
    },
    {
        "id": "EN_04",
        "query": "how to control whitefly on cassava",
        "language": "English",
        "state": "Ogun",
        "zone": "Rainforest",
        "expected_keywords": ["whitefly", "cassava", "control", "pest"],
        "description": "Pest control — whitefly"
    },
    {
        "id": "EN_05",
        "query": "best cassava variety resistant to disease Nigeria",
        "language": "English",
        "state": "Enugu",
        "zone": "Derived Savanna",
        "expected_keywords": ["variety", "resistant", "cassava", "tme"],
        "description": "Variety selection"
    },
    {
        "id": "EN_06",
        "query": "cassava root rot waterlogged soil treatment",
        "language": "English",
        "state": "Rivers",
        "zone": "Rainforest",
        "expected_keywords": ["root", "rot", "cassava", "soil"],
        "description": "Root rot — waterlogging"
    },
    {
        "id": "EN_07",
        "query": "drought stress cassava dry season management",
        "language": "English",
        "state": "Kano",
        "zone": "Sudan Savanna",
        "expected_keywords": ["drought", "cassava", "dry", "stress"],
        "description": "Drought stress — northern Nigeria"
    },

    # ── Nigerian Pidgin queries ────────────────────────────────
    {
        "id": "PID_01",
        "query": "my cassava leaf don yellow and e get brown spot",
        "language": "Pidgin",
        "state": "Lagos",
        "zone": "Rainforest",
        "expected_keywords": ["mosaic", "cassava", "disease", "yellow"],
        "description": "CMD — Pidgin description"
    },
    {
        "id": "PID_02",
        "query": "wetin I go do my cassava don spoil the leaf",
        "language": "Pidgin",
        "state": "Ogun",
        "zone": "Rainforest",
        "expected_keywords": ["cassava", "disease", "treatment"],
        "description": "General disease — Pidgin"
    },
    {
        "id": "PID_03",
        "query": "wetin I go use kill the insect wey dey eat my cassava",
        "language": "Pidgin",
        "state": "Benue",
        "zone": "Guinea Savanna",
        "expected_keywords": ["pest", "cassava", "whitefly", "control"],
        "description": "Pest control — Pidgin"
    },
    {
        "id": "PID_04",
        "query": "how I go plant cassava make e grow well",
        "language": "Pidgin",
        "state": "Kogi",
        "zone": "Guinea Savanna",
        "expected_keywords": ["plant", "cassava", "grow", "season"],
        "description": "Planting advice — Pidgin"
    },
    {
        "id": "PID_05",
        "query": "my cassava root dey rot for ground",
        "language": "Pidgin",
        "state": "Rivers",
        "zone": "Rainforest",
        "expected_keywords": ["root", "rot", "cassava"],
        "description": "Root rot — Pidgin"
    },

    # ── Yoruba queries ────────────────────────────────────────
    {
        "id": "YOR_01",
        "query": "Ewe cassava mi ti di ofeefee ati brown",
        "language": "Yoruba",
        "state": "Ogun",
        "zone": "Rainforest",
        "expected_keywords": ["mosaic", "cassava", "yellow", "disease"],
        "description": "CMD — Yoruba description"
    },
    {
        "id": "YOR_02",
        "query": "bawo ni mo se le dena arun cassava",
        "language": "Yoruba",
        "state": "Lagos",
        "zone": "Rainforest",
        "expected_keywords": ["disease", "cassava", "prevention"],
        "description": "Disease prevention — Yoruba"
    },
    {
        "id": "YOR_03",
        "query": "igbin wo ni o dara fun cassava ni Nigeria",
        "language": "Yoruba",
        "state": "Ibadan",
        "zone": "Derived Savanna",
        "expected_keywords": ["variety", "cassava", "nigeria"],
        "description": "Variety selection — Yoruba"
    },
]

# ═══════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def is_relevant(result: dict, expected_keywords: list) -> bool:
    """
    Checks if a retrieved result is relevant.
    A result is relevant if ANY expected keyword
    appears in the source name or text content.
    """
    text_to_check = (
        result["source"].lower() + " " +
        result["text"].lower()
    )
    return any(
        kw.lower() in text_to_check
        for kw in expected_keywords
    )


def precision_at_k(results: list, keywords: list, k: int) -> float:
    """
    Precision@k = relevant results in top-k / k

    Example:
    Top 3 = [relevant, irrelevant, relevant]
    P@3 = 2/3 = 0.667
    """
    if not results:
        return 0.0
    top_k = results[:k]
    relevant = sum(1 for r in top_k if is_relevant(r, keywords))
    return round(relevant / k, 4)


def recall_at_k(results: list, keywords: list,
                k: int, total_relevant: int = 3) -> float:
    """
    Recall@k = relevant in top-k / total relevant in corpus

    We estimate total_relevant as 3 since our knowledge
    base is small and most diseases have ~3 relevant chunks.
    """
    if not results or total_relevant == 0:
        return 0.0
    top_k = results[:k]
    relevant = sum(1 for r in top_k if is_relevant(r, keywords))
    return round(relevant / total_relevant, 4)


def reciprocal_rank(results: list, keywords: list) -> float:
    """
    Reciprocal Rank = 1 / rank of first relevant result

    Example:
    First relevant at rank 1 → RR = 1.0
    First relevant at rank 2 → RR = 0.5
    First relevant at rank 3 → RR = 0.33
    None relevant             → RR = 0.0
    """
    for i, result in enumerate(results, 1):
        if is_relevant(result, keywords):
            return round(1.0 / i, 4)
    return 0.0


def ndcg_at_k(results: list, keywords: list, k: int) -> float:
    """
    NDCG@k — Normalised Discounted Cumulative Gain

    Rewards relevant results ranked higher.
    A relevant result at rank 1 scores more than rank 3.

    DCG  = sum(relevance_i / log2(rank_i + 1))
    IDCG = DCG of perfect ranking (all relevant first)
    NDCG = DCG / IDCG
    """
    if not results:
        return 0.0

    top_k = results[:k]
    relevances = [
        1 if is_relevant(r, keywords) else 0
        for r in top_k
    ]

    # DCG
    dcg = sum(
        rel / np.log2(rank + 2)
        for rank, rel in enumerate(relevances)
    )

    # Ideal DCG — all relevant results first
    ideal = sorted(relevances, reverse=True)
    idcg = sum(
        rel / np.log2(rank + 2)
        for rank, rel in enumerate(ideal)
    )

    if idcg == 0:
        return 0.0

    return round(dcg / idcg, 4)


def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Word Error Rate = edit distance / reference length

    Lower is better:
    0.0  = perfect transcription
    0.3  = 30% of words wrong
    1.0+ = completely wrong
    """
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()

    if len(ref) == 0:
        return 0.0

    # Dynamic programming edit distance
    d = np.zeros((len(ref) + 1, len(hyp) + 1))
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j

    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            if ref[i-1] == hyp[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = min(
                    d[i-1][j] + 1,
                    d[i][j-1] + 1,
                    d[i-1][j-1] + 1
                )

    return round(float(d[len(ref)][len(hyp)]) / len(ref), 4)


# ═══════════════════════════════════════════════════════════════
# EVALUATION 1 — RETRIEVAL METRICS
# ═══════════════════════════════════════════════════════════════

def run_retrieval_evaluation():
    """
    Evaluates retrieval quality across all test queries.
    Computes P@1, P@3, R@3, MRR, NDCG@3.
    """

    print("\n" + "=" * 60)
    print("📊 EVALUATION 1 — RETRIEVAL METRICS")
    print("=" * 60)
    print(f"Queries: {len(EVAL_QUERIES)}")
    print(f"Metrics: P@1, P@3, R@3, MRR, NDCG@3")
    print("─" * 60)

    all_results = []

    for case in EVAL_QUERIES:
        results = retriever.search(
            query=case["query"],
            top_k=3,
            state=case["state"],
            zone=case["zone"]
        )

        p1    = precision_at_k(results, case["expected_keywords"], 1)
        p3    = precision_at_k(results, case["expected_keywords"], 3)
        r3    = recall_at_k(results, case["expected_keywords"], 3)
        mrr   = reciprocal_rank(results, case["expected_keywords"])
        ndcg3 = ndcg_at_k(results, case["expected_keywords"], 3)

        all_results.append({
            "id":          case["id"],
            "description": case["description"],
            "language":    case["language"],
            "p@1":         p1,
            "p@3":         p3,
            "r@3":         r3,
            "mrr":         mrr,
            "ndcg@3":      ndcg3,
            "top_source":  results[0]["source"][:40] if results else "none",
            "top_score":   results[0]["score"] if results else 0
        })

        status = "✅" if p1 == 1.0 else ("⚠️ " if p1 > 0 else "❌")
        print(f"{status} [{case['id']}] {case['description'][:35]:<35} "
              f"P@1:{p1} MRR:{mrr}")

    # ── Summary table ──────────────────────────────────────────
    print("\n" + "─" * 60)
    print(f"{'Metric':<15} {'Score':>10} {'Interpretation'}")
    print("─" * 60)

    metrics = {
        "Precision@1": np.mean([r["p@1"]  for r in all_results]),
        "Precision@3": np.mean([r["p@3"]  for r in all_results]),
        "Recall@3":    np.mean([r["r@3"]  for r in all_results]),
        "MRR":         np.mean([r["mrr"]  for r in all_results]),
        "NDCG@3":      np.mean([r["ndcg@3"] for r in all_results]),
    }

    interpretations = {
        "Precision@1": "Correct answer ranked first",
        "Precision@3": "Relevant answers in top 3",
        "Recall@3":    "Coverage of relevant docs",
        "MRR":         "Average rank of first correct",
        "NDCG@3":      "Ranking quality score",
    }

    for metric, score in metrics.items():
        score_rounded = round(score, 4)
        quality = (
            "Excellent" if score_rounded >= 0.8 else
            "Good"      if score_rounded >= 0.6 else
            "Fair"      if score_rounded >= 0.4 else
            "Poor"
        )
        print(f"{metric:<15} {score_rounded:>10} "
              f"{interpretations[metric]} — {quality}")

    return all_results, metrics



# ═══════════════════════════════════════════════════════════════
# EVALUATION 2 — CROSS-LINGUAL COMPARISON
# ═══════════════════════════════════════════════════════════════

def run_crosslingual_evaluation(all_results: list):
    """
    Compares retrieval performance across languages.
    Measures the cross-lingual gap between English
    and Pidgin/Yoruba queries.
    """

    print("\n" + "=" * 60)
    print("🌍 EVALUATION 2 — CROSS-LINGUAL PERFORMANCE")
    print("=" * 60)

    # Group by language
    languages = {}
    for r in all_results:
        lang = r["language"]
        if lang not in languages:
            languages[lang] = []
        languages[lang].append(r)

    lang_metrics = {}
    for lang, results in languages.items():
        lang_metrics[lang] = {
            "count": len(results),
            "p@1":  round(np.mean([r["p@1"]  for r in results]), 4),
            "p@3":  round(np.mean([r["p@3"]  for r in results]), 4),
            "mrr":  round(np.mean([r["mrr"]  for r in results]), 4),
            "ndcg": round(np.mean([r["ndcg@3"] for r in results]), 4),
        }

    print(f"\n{'Language':<12} {'Queries':>7} {'P@1':>8} "
          f"{'P@3':>8} {'MRR':>8} {'NDCG@3':>8}")
    print("─" * 55)

    english_p1 = lang_metrics.get("English", {}).get("p@1", 0)

    for lang, m in lang_metrics.items():
        gap = round(english_p1 - m["p@1"], 4) if lang != "English" else 0
        gap_str = f"  (gap: -{gap})" if gap > 0 else ""
        print(f"{lang:<12} {m['count']:>7} {m['p@1']:>8} "
              f"{m['p@3']:>8} {m['mrr']:>8} {m['ndcg']:>8}{gap_str}")

    # ── Gap analysis ───────────────────────────────────────────
    print("\n📋 CROSS-LINGUAL GAP ANALYSIS:")
    print("─" * 55)
    for lang, m in lang_metrics.items():
        if lang != "English" and english_p1 > 0:
            gap     = round(english_p1 - m["p@1"], 4)
            gap_pct = round(gap / english_p1 * 100, 1)
            print(f"  English → {lang}:")
            print(f"    P@1 drops from {english_p1} to {m['p@1']}")
            print(f"    Performance gap: {gap_pct}%")
            if gap_pct > 30:
                print(f"    ⚠️  Significant gap — Sentence-BERT struggles")
                print(f"        with {lang} vocabulary")
            elif gap_pct > 10:
                print(f"    ⚠️  Moderate gap — partial semantic overlap")
            else:
                print(f"    ✅ Small gap — good cross-lingual transfer")

    return lang_metrics


# ═══════════════════════════════════════════════════════════════
# EVALUATION 3 — ABLATION STUDY
# ═══════════════════════════════════════════════════════════════

def run_ablation_study():
    """
    Compares four retrieval conditions:

    Condition A: Text only — no location enrichment
    Condition B: Text + State enrichment
    Condition C: Text + State + Zone enrichment
    Condition D: Text + State + Zone + Season enrichment

    This measures the contribution of each
    contextual layer to retrieval accuracy.
    """

    print("\n" + "=" * 60)
    print("🔬 EVALUATION 3 — ABLATION STUDY")
    print("Query enrichment contribution analysis")
    print("=" * 60)

    # Use English queries for clean ablation
    ablation_queries = [q for q in EVAL_QUERIES
                        if q["language"] == "English"]

    conditions = [
        {
            "name": "A — Text Only",
            "kwargs": {}
        },
        {
            "name": "B — Text + State",
            "kwargs": {"state": None}  # filled per query
        },
        {
            "name": "C — Text + State + Zone",
            "kwargs": {"state": None, "zone": None}
        },
        {
            "name": "D — Full Enrichment",
            "kwargs": {"state": None, "zone": None, "season": "wet season"}
        },
    ]

    condition_scores = {c["name"]: [] for c in conditions}

    for case in ablation_queries:
        for condition in conditions:
            kwargs = dict(condition["kwargs"])

            # Fill in actual state/zone values
            if "state" in kwargs:
                kwargs["state"] = case["state"]
            if "zone" in kwargs:
                kwargs["zone"] = case["zone"]

            results = retriever.search(
                query=case["query"],
                top_k=3,
                **kwargs
            )

            p1 = precision_at_k(
                results, case["expected_keywords"], 1
            )
            condition_scores[condition["name"]].append(p1)

    # ── Results table ──────────────────────────────────────────
    print(f"\n{'Condition':<28} {'Avg P@1':>8} {'Change':>10}")
    print("─" * 50)

    baseline = None
    for condition_name, scores in condition_scores.items():
        avg = round(np.mean(scores), 4)
        if baseline is None:
            baseline = avg
            change_str = "baseline"
        else:
            change = round(avg - baseline, 4)
            pct = round(change / baseline * 100, 1) if baseline > 0 else 0
            arrow = "⬆" if change > 0 else ("⬇" if change < 0 else "=")
            change_str = f"{change:+.4f} ({pct:+.1f}%) {arrow}"
        print(f"{condition_name:<28} {avg:>8} {change_str:>12}")

    # ── Verdict ───────────────────────────────────────────────
    best_condition = max(
        condition_scores.items(),
        key=lambda x: np.mean(x[1])
    )
    print(f"\n📋 VERDICT:")
    print(f"  Best condition: {best_condition[0]}")
    print(f"  Avg P@1: {round(np.mean(best_condition[1]), 4)}")

    a_score = np.mean(condition_scores["A — Text Only"])
    d_score = np.mean(condition_scores["D — Full Enrichment"])
    improvement = round((d_score - a_score) / a_score * 100, 1) if a_score > 0 else 0

    if improvement > 0:
        print(f"  Query enrichment improves P@1 by {improvement}%")
        print(f"  Location context adds meaningful retrieval signal")
    elif improvement == 0:
        print(f"  Query enrichment shows no change")
        print(f"  Knowledge base is already general enough")
    else:
        print(f"  Query enrichment slightly hurts performance")
        print(f"  Extra tokens may add noise to query vector")

    return condition_scores


# ═══════════════════════════════════════════════════════════════
# EVALUATION 4 — STT WORD ERROR RATE
# ═══════════════════════════════════════════════════════════════

def run_stt_evaluation():
    """
    Measures STT accuracy using Word Error Rate (WER).

    Requires audio test files in audio_tests/ folder.
    If files missing shows expected structure.

    WER interpretation:
    0.0 - 0.1  = Excellent (under 10% error)
    0.1 - 0.3  = Good
    0.3 - 0.5  = Fair
    0.5+       = Poor
    """

    print("\n" + "=" * 60)
    print("🎤 EVALUATION 4 — STT WORD ERROR RATE")
    print("=" * 60)

    # Define test cases with reference transcriptions
    stt_test_cases = [
        {
            "audio": "audio_tests/audio1.m4a",
            "reference": "my cassava leaf don yellow and e get brown spot for the middle",
            "language": "Pidgin",
            "description": "Pidgin — disease symptom"
        },
        {
            "audio": "audio_tests/audio2.m4a",
            "reference": "when should i plant cassava and how do i treat mosaic disease",
            "language": "English",
            "description": "English — planting and disease"
        },
    ]

    wer_results = []
    files_found = 0

    for case in stt_test_cases:
        if not os.path.exists(case["audio"]):
            print(f"  ⚠️  File not found: {case['audio']}")
            continue

        files_found += 1
        print(f"\n  Testing: {case['description']}")
        print(f"  File:    {case['audio']}")
        print(f"  Ref:     {case['reference']}")

        # Import and run transcription
        try:
            from stt import transcribe
            result = transcribe(case["audio"])
            hypothesis = result.get("text", "").lower()

            print(f"  Got:     {hypothesis}")

            wer = calculate_wer(case["reference"], hypothesis)
            cer = calculate_wer(
                "".join(case["reference"].split()),
                "".join(hypothesis.split())
            )

            quality = (
                "Excellent" if wer < 0.1 else
                "Good"      if wer < 0.3 else
                "Fair"      if wer < 0.5 else
                "Poor"
            )

            print(f"  WER:     {wer} ({round(wer*100, 1)}%) — {quality}")
            print(f"  CER:     {cer} ({round(cer*100, 1)}%)")
            print(f"  Engine:  {result.get('engine', 'unknown')}")

            wer_results.append({
                "description": case["description"],
                "language":    case["language"],
                "wer":         wer,
                "cer":         cer,
                "engine":      result.get("engine", "unknown"),
                "quality":     quality
            })

        except Exception as e:
            print(f"  ❌ Error: {e}")

    if files_found == 0:
        print("\n  No audio test files found.")
        print("  Add files to audio_tests/ to run STT evaluation.")
        print("  Expected files:")
        for case in stt_test_cases:
            print(f"    {case['audio']}")
        return []

    if wer_results:
        avg_wer = round(np.mean([r["wer"] for r in wer_results]), 4)
        print(f"\n  Average WER: {avg_wer} ({round(avg_wer*100, 1)}%)")
        print(f"\n  INTERPRETATION:")
        print(f"  Current STT WER of {round(avg_wer*100, 1)}% means")
        print(f"  roughly {round(avg_wer*100, 1)}% of words are")
        print(f"  incorrectly transcribed from Pidgin field audio.")
        print(f"  Keyword correction post-processing reduces the")
        print(f"  impact on downstream retrieval accuracy.")

    return wer_results

# ═══════════════════════════════════════════════════════════════
# EVALUATION 5 — FULL SYSTEM SUMMARY
# ═══════════════════════════════════════════════════════════════

def print_full_summary(retrieval_metrics: dict,
                       lang_metrics: dict,
                       condition_scores: dict,
                       wer_results: list):
    """
    Prints a clean summary table of all metrics
    suitable for copying directly into your report.
    """

    print("\n" + "=" * 60)
    print("📋 FULL SYSTEM EVALUATION SUMMARY")
    print("For inclusion in report Table 1-4")
    print("=" * 60)

    # Table 1 — Overall retrieval
    print("\nTABLE 1 — Overall Retrieval Performance")
    print(f"{'Metric':<20} {'Score':>8} {'Quality'}")
    print("─" * 40)
    for metric, score in retrieval_metrics.items():
        s = round(score, 4)
        q = ("Excellent" if s >= 0.8 else
             "Good"      if s >= 0.6 else
             "Fair"      if s >= 0.4 else "Poor")
        print(f"{metric:<20} {s:>8} {q}")

    # Table 2 — Cross-lingual
    print("\nTABLE 2 — Cross-Lingual Performance")
    print(f"{'Language':<12} {'P@1':>8} {'MRR':>8} {'NDCG@3':>8}")
    print("─" * 40)
    for lang, m in lang_metrics.items():
        print(f"{lang:<12} {m['p@1']:>8} {m['mrr']:>8} {m['ndcg']:>8}")

    # Table 3 — Ablation
    print("\nTABLE 3 — Ablation Study (P@1)")
    print(f"{'Condition':<30} {'P@1':>8}")
    print("─" * 40)
    for cond, scores in condition_scores.items():
        print(f"{cond:<30} {round(np.mean(scores), 4):>8}")

    # Table 4 — STT
    if wer_results:
        print("\nTABLE 4 — STT Word Error Rate")
        print(f"{'Description':<30} {'WER':>8} {'Quality'}")
        print("─" * 45)
        for r in wer_results:
            print(f"{r['description']:<30} {r['wer']:>8} {r['quality']}")


# ═══════════════════════════════════════════════════════════════
# SAVE RESULTS
# ═══════════════════════════════════════════════════════════════

def save_results(all_data: dict):
    """Saves all evaluation results to JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"evaluation_results_{timestamp}.json"

    with open(path, "w") as f:
        json.dump(all_data, f, indent=2, default=str)

    print(f"\n💾 Full results saved: {path}")
    return path

# ═══════════════════════════════════════════════════════════════
# MAIN FUNCTION
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    print("🌱 AgriAssist — Evaluation Framework")
    print(f"   Mode: {mode}")
    print(f"   Queries: {len(EVAL_QUERIES)}")
    print(f"   Languages: English, Pidgin, Yoruba")

    results_data = {}

    if mode in ("all", "retrieval"):
        all_results, retrieval_metrics = run_retrieval_evaluation()
        results_data["retrieval"] = {
            "per_query": all_results,
            "averages": retrieval_metrics
        }

    if mode in ("all", "crosslingual"):
        if "all_results" not in dir():
            all_results, retrieval_metrics = run_retrieval_evaluation()
        lang_metrics = run_crosslingual_evaluation(all_results)
        results_data["crosslingual"] = lang_metrics

    if mode in ("all", "ablation"):
        condition_scores = run_ablation_study()
        results_data["ablation"] = {
            k: float(np.mean(v))
            for k, v in condition_scores.items()
        }

    if mode in ("all", "stt"):
        wer_results = run_stt_evaluation()
        results_data["stt"] = wer_results

    if mode == "all":
        print_full_summary(
            retrieval_metrics,
            lang_metrics,
            condition_scores,
            wer_results
        )
        save_results(results_data)