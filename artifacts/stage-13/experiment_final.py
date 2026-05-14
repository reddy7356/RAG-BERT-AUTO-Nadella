"""
Clinical Insight Bot: Preoperative Comorbidity Retrieval
Compares BM25, Dense RAG, Recall-Optimized, and Temporal Provenance methods.
"""

import time
import json
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from experiment_harness import ExperimentHarness
from data_generator import PreoperativeCorpusGenerator
from retrievers import BM25Retriever, DenseRetriever
from classifiers import ComorbidityClassifier
from methods import (
    BM25SparseRetrievalClassifier,
    DenseRetrievalRAGClassifier,
    RecallOptimizedAsymmetricSafetyRAG,
    TemporalProvenanceDecayRAG
)
from evaluator import ComorbidityEvaluator

def run_experiment():
    harness = ExperimentHarness(time_budget=1800)
    start_time = time.time()

    print("=" * 70)
    print("CLINICAL INSIGHT BOT: Preoperative Comorbidity Retrieval Experiment")
    print("=" * 70)

    # ── 1. Generate synthetic preoperative corpus ──────────────────────────
    print("\n[1/5] Generating synthetic preoperative clinical corpus...")
    gen = PreoperativeCorpusGenerator(seed=42)
    corpus = gen.generate_corpus(n_documents=300)
    queries = gen.generate_queries(n_queries=75)
    print(f"  Corpus: {len(corpus)} clinical notes")
    print(f"  Queries: {len(queries)} comorbidity queries")

    # Show corpus statistics
    high_stakes = sum(1 for q in queries if q['stakes'] == 'high')
    low_stakes  = sum(1 for q in queries if q['stakes'] == 'low')
    recent_docs = sum(1 for d in corpus if d['recency'] == 'recent')
    stale_docs  = sum(1 for d in corpus if d['recency'] == 'stale')
    print(f"  High-stakes queries: {high_stakes}, Low-stakes queries: {low_stakes}")
    print(f"  Recent documents: {recent_docs}, Stale documents: {stale_docs}")

    # ── 2. Instantiate methods ─────────────────────────────────────────────
    print("\n[2/5] Instantiating retrieval methods...")
    methods = {
        'BM25_Sparse':         BM25SparseRetrievalClassifier(top_k=5),
        'Dense_RAG':           DenseRetrievalRAGClassifier(top_k=5, cosine_threshold=0.70),
        'Recall_Optimized':    RecallOptimizedAsymmetricSafetyRAG(
                                   cosine_threshold_base=0.60,
                                   decision_threshold=0.40,
                                   fn_penalty_weight=2.0,
                                   top_k_max=10),
        'Temporal_Provenance': TemporalProvenanceDecayRAG(
                                   cosine_weight=0.7,
                                   combined_threshold=0.65,
                                   top_k=5,
                                   temporal_decay_halflife_days=365),
    }

    # ── 3. Index corpus for each method ───────────────────────────────────
    print("\n[3/5] Indexing corpus (this may take a moment)...")
    for name, method in methods.items():
        t0 = time.time()
        method.index_corpus(corpus)
        print(f"  {name}: indexed in {time.time()-t0:.2f}s")

    # ── 4. Pilot timing estimate ───────────────────────────────────────────
    print("\n[4/5] Pilot timing estimate...")
    pilot_method = methods['BM25_Sparse']
    pilot_q = queries[:3]
    t0 = time.time()
    for q in pilot_q:
        pilot_method.predict(q['text'])
    pilot_per_query = (time.time() - t0) / len(pilot_q)
    total_ops = len(methods) * len(queries) * 5  # 5 seeds
    estimated_time = pilot_per_query * total_ops
    print(f"TIME_ESTIMATE: {estimated_time:.0f}s  "
          f"(pilot={pilot_per_query*1000:.1f}ms/query × "
          f"{len(methods)} methods × {len(queries)} queries × 5 seeds)")

    # ── 5. Main evaluation loop ────────────────────────────────────────────
    print("\n[5/5] Running evaluation across methods, regimes, and seeds...")
    evaluator = ComorbidityEvaluator()
    seeds = [42, 123, 456, 789, 1024]
    results = {}

    # 2×2 factorial regimes
    regimes = [
        ('recent', 'high_stakes'),
        ('recent', 'low_stakes'),
        ('stale',  'high_stakes'),
        ('stale',  'low_stakes'),
    ]

    for method_name, method in methods.items():
        results[method_name] = {}
        print(f"\n  ── Method: {method_name} ──")

        for recency, stakes in regimes:
            regime_key = f"{recency}×{stakes}"
            regime_queries = [
                q for q in queries
                if q['recency'] == recency and q['stakes'] == stakes
            ]
            if len(regime_queries) == 0:
                print(f"    {regime_key}: no queries, skipping")
                continue

            seed_metrics = []
            for seed in seeds:
                if harness.should_stop():
                    print("  TIME GUARD: stopping early, saving results so far")
                    break

                rng = np.random.default_rng(seed)
                # Subsample queries for this seed (bootstrap)
                idx = rng.choice(len(regime_queries),
                                 size=min(len(regime_queries), 15),
                                 replace=True)
                seed_queries = [regime_queries[i] for i in idx]

                # Run predictions
                y_true, y_pred, y_score = [], [], []
                commission_errors, omission_errors = 0, 0

                for q in seed_queries:
                    label = q['label']  # 1=comorbidity present, 0=absent
                    pred, score = method.predict(q['text'], recency_filter=recency)

                    y_true.append(label)
                    y_pred.append(pred)
                    y_score.append(score)

                    if label == 0 and pred == 1:
                        commission_errors += 1   # false positive
                    elif label == 1 and pred == 0:
                        omission_errors += 1     # false negative (dangerous!)

                # Compute metrics
                metrics = evaluator.compute_metrics(
                    y_true, y_pred, y_score,
                    commission_errors, omission_errors
                )
                seed_metrics.append(metrics)

                # NaN guard
                for k, v in metrics.items():
                    if not harness.check_value(v, f"{method_name}/{regime_key}/{k}"):
                        print(f"  SKIP: NaN/Inf in {k}")

            if not seed_metrics:
                continue

            # Aggregate across seeds
            agg = {}
            for k in seed_metrics[0]:
                vals = [m[k] for m in seed_metrics if not np.isnan(m[k])]
                agg[f"{k}_mean"] = float(np.mean(vals)) if vals else float('nan')
                agg[f"{k}_std"]  = float(np.std(vals))  if vals else float('nan')

            results[method_name][regime_key] = agg

            # Report to harness
            harness.report_metric(f"{method_name}/{regime_key}/recall",
                                  agg['recall_mean'])
            harness.report_metric(f"{method_name}/{regime_key}/precision",
                                  agg['precision_mean'])
            harness.report_metric(f"{method_name}/{regime_key}/f1",
                                  agg['f1_mean'])
            harness.report_metric(f"{method_name}/{regime_key}/commission_omission_ratio",
                                  agg['commission_omission_ratio_mean'])

            print(f"    {regime_key}: "
                  f"Recall={agg['recall_mean']:.3f}±{agg['recall_std']:.3f}  "
                  f"Prec={agg['precision_mean']:.3f}±{agg['precision_std']:.3f}  "
                  f"F1={agg['f1_mean']:.3f}±{agg['f1_std']:.3f}  "
                  f"C:O={agg['commission_omission_ratio_mean']:.2f}±"
                  f"{agg['commission_omission_ratio_std']:.2f}")

    # ── 6. Summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY: High-Stakes Comorbidity Recall (primary safety metric)")
    print("=" * 70)
    print(f"{'Method':<25} {'recent×high':>12} {'stale×high':>12} {'recent×low':>12} {'stale×low':>12}")
    print("-" * 70)
    for method_name in methods:
        row = f"{method_name:<25}"
        for recency, stakes in regimes:
            rk = f"{recency}×{stakes}"
            val = results.get(method_name, {}).get(rk, {}).get('recall_mean', float('nan'))
            row += f"  {val:>10.3f}"
        print(row)

    print("\nSUMMARY: Commission:Omission Ratio (≥3:1 target for high-stakes)")
    print("=" * 70)
    print(f"{'Method':<25} {'recent×high':>12} {'stale×high':>12} {'recent×low':>12} {'stale×low':>12}")
    print("-" * 70)
    for method_name in methods:
        row = f"{method_name:<25}"
        for recency, stakes in regimes:
            rk = f"{recency}×{stakes}"
            val = results.get(method_name, {}).get(rk, {}).get(
                'commission_omission_ratio_mean', float('nan'))
            row += f"  {val:>10.2f}"
        print(row)

    # ── 7. Temporal provenance analysis ───────────────────────────────────
    print("\nTEMPORAL PROVENANCE ANALYSIS:")
    print("  Stale vs. Recent false-acceptance rate (Temporal_Provenance vs Dense_RAG)")
    for rk_recent, rk_stale in [('recent×high_stakes', 'stale×high_stakes'),
                                  ('recent×low_stakes',  'stale×low_stakes')]:
        for m_name in ['Dense_RAG', 'Temporal_Provenance']:
            r_rec = results.get(m_name, {}).get(rk_recent, {}).get('recall_mean', float('nan'))
            r_sta = results.get(m_name, {}).get(rk_stale,  {}).get('recall_mean', float('nan'))
            delta = r_sta - r_rec
            print(f"  {m_name:<25} Δrecall(stale-recent)={delta:+.3f}")

    # ── 8. Bot interaction demo ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CLINICAL INSIGHT BOT — Interactive Demo")
    print("=" * 70)
    demo_bot = methods['Recall_Optimized']
    demo_cases = [
        "Patient with history of malignant hyperthermia susceptibility presenting for elective knee replacement.",
        "68-year-old on warfarin for atrial fibrillation, scheduled for laparoscopic cholecystectomy.",
        "Patient reports mild seasonal allergies, no current medications, scheduled for appendectomy.",
        "History of renal impairment with creatinine 2.1 mg/dL, presenting for hip arthroplasty.",
    ]
    for case in demo_cases:
        pred, score = demo_bot.predict(case)
        comorbidity = "PRESENT" if pred == 1 else "ABSENT"
        risk = "⚠ HIGH RISK" if pred == 1 and score > 0.6 else ("LOW RISK" if pred == 0 else "FLAGGED")
        print(f"  Case: {case[:65]}...")
        print(f"  → Comorbidity: {comorbidity} (score={score:.3f}) [{risk}]")
        print()

    # ── 9. Serialize results ───────────────────────────────────────────────
    elapsed = time.time() - start_time
    results['_meta'] = {
        'elapsed_seconds': elapsed,
        'n_corpus': len(corpus),
        'n_queries': len(queries),
        'seeds': seeds,
        'regimes': [f"{r}×{s}" for r, s in regimes],
    }
    with open('results_detail.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to results_detail.json")
    print(f"Total elapsed: {elapsed:.1f}s")

    harness.finalize()
    print("\nExperiment complete.")

if __name__ == '__main__':
    run_experiment()