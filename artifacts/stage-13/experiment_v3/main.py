"""
Main experiment runner for comorbidity detection RAG evaluation.
"""

import numpy as np
from config import Config
from data_generator import PreoperativeCorpusGenerator
from retrieval_engines import TFIDFVectorizer, BM25Engine, DenseEngine, TemporalDecayEngine
from evaluate import compute_binary_metrics, compute_regime_metrics, print_results_table

def run_experiment():
    config = Config()
    print("=" * 65)
    print("Comorbidity Detection RAG Experiment")
    print("=" * 65)

    all_seed_results = {
        "bm25": [],
        "dense": [],
        "temporal": [],
    }

    for seed in config.seed_list:
        print(f"\n--- Seed {seed} ---")
        np.random.seed(seed)

        # Generate corpus and queries
        gen = PreoperativeCorpusGenerator(seed=seed)
        corpus = gen.generate_corpus(n_documents=300)
        queries = gen.generate_queries(n_queries=config.num_synthetic_queries)

        # Split train/test (simple 80/20)
        rng = np.random.RandomState(seed)
        indices = list(range(len(queries)))
        rng.shuffle(indices)
        n_test = max(1, int(len(indices) * 0.2))
        test_indices = indices[:n_test]
        test_queries = [queries[i] for i in test_indices]

        if not test_queries:
            print("  No test queries, skipping seed.")
            continue

        # Fit shared vectorizer on corpus texts + query texts
        all_texts = [d["text"] for d in corpus] + [q["text"] for q in queries]
        vectorizer = TFIDFVectorizer()
        vectorizer.fit(all_texts)

        # Build retrieval engines
        bm25_engine = BM25Engine(corpus, k1=config.bm25_k1, b=config.bm25_b)
        dense_engine = DenseEngine(corpus, vectorizer)
        temporal_engine = TemporalDecayEngine(
            corpus,
            vectorizer,
            cosine_weight=config.temporal_cosine_weight,
            recency_weight=config.temporal_recency_weight,
            decay_halflife_days=config.temporal_decay_halflife_days,
            combined_threshold=config.temporal_combined_threshold,
            reference_date="2024-06-01",
        )

        y_true = np.array([q["label"] for q in test_queries], dtype=float)
        regimes = []
        for q in test_queries:
            stakes = q.get("stakes", "low")
            recency = q.get("recency", "recent")
            regimes.append(f"{recency}_{stakes}_stakes")

        # --- Baseline 1: BM25 ---
        bm25_scores = []
        for q in test_queries:
            results = bm25_engine.retrieve(q["text"], top_k=config.bm25_top_k)
            if results:
                # Use normalized top score as prediction probability
                top_score = results[0][1]
                # Normalize BM25 score to [0, 1] range heuristically
                bm25_scores.append(min(1.0, top_score / 10.0))
            else:
                bm25_scores.append(0.0)
        bm25_preds = np.array(bm25_scores, dtype=float)

        bm25_metrics = compute_binary_metrics(y_true, bm25_preds, threshold=config.classification_threshold)
        bm25_regime_metrics = compute_regime_metrics(y_true, bm25_preds, regimes, threshold=config.classification_threshold)
        all_seed_results["bm25"].append(bm25_metrics)

        # --- Baseline 2: Dense RAG ---
        dense_scores = []
        for q in test_queries:
            results = dense_engine.retrieve(q["text"], top_k=config.dense_top_k, threshold=0.0)
            if results:
                top_score = results[0][1]
                dense_scores.append(float(np.clip(top_score, 0.0, 1.0)))
            else:
                dense_scores.append(0.0)
        dense_preds = np.array(dense_scores, dtype=float)

        dense_metrics = compute_binary_metrics(y_true, dense_preds, threshold=config.dense_cosine_threshold)
        dense_regime_metrics = compute_regime_metrics(y_true, dense_preds, regimes, threshold=config.dense_cosine_threshold)
        all_seed_results["dense"].append(dense_metrics)

        # --- Method: Temporal Decay RAG ---
        temporal_scores = []
        for q in test_queries:
            recency_filter = q.get("recency", None)
            results = temporal_engine.retrieve(
                q["text"],
                top_k=config.temporal_top_k,
                recency_filter=recency_filter,
            )
            if results:
                top_score = results[0][1]
                temporal_scores.append(float(np.clip(top_score, 0.0, 1.0)))
            else:
                temporal_scores.append(0.0)
        temporal_preds = np.array(temporal_scores, dtype=float)

        temporal_metrics = compute_binary_metrics(y_true, temporal_preds, threshold=config.temporal_combined_threshold)
        temporal_regime_metrics = compute_regime_metrics(y_true, temporal_preds, regimes, threshold=config.temporal_combined_threshold)
        all_seed_results["temporal"].append(temporal_metrics)

        if seed == config.seed_list[0]:
            print_results_table("BM25 Baseline", bm25_metrics, bm25_regime_metrics)
            print_results_table("Dense RAG Baseline", dense_metrics, dense_regime_metrics)
            print_results_table("Temporal Decay RAG", temporal_metrics, temporal_regime_metrics)

    # Aggregate across seeds
    print("\n" + "=" * 65)
    print("Aggregated Results Across Seeds")
    print("=" * 65)

    for method_name, seed_results in all_seed_results.items():
        if not seed_results:
            continue
        all_keys = seed_results[0].keys()
        print(f"\nMethod: {method_name}")
        for key in ["accuracy", "precision", "recall", "f1", "fnr", "commission_omission_ratio"]:
            if key in all_keys:
                vals = [r[key] for r in seed_results]
                mean_val = float(np.mean(vals))
                std_val = float(np.std(vals))
                print(f"  {key:<35s}: {mean_val:.4f} +/- {std_val:.4f}")

    print("\nExperiment complete.")

if __name__ == '__main__':
    run_experiment()