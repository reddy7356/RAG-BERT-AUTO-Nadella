"""
Main experiment runner for comorbidity detection RAG evaluation.
"""

import numpy as np
import time
import torch
from collections import defaultdict

from config import Config
from data import (
    load_medqa_corpus,
    generate_synthetic_comorbidity_queries,
    train_test_split_queries,
)
from retrieval import (
    TFIDFVectorizer,
    BM25Retriever,
    DenseRetriever,
    RecallOptimizedRetriever,
    TemporalDecayRetriever,
)
from models import (
    LogisticClassifier,
    AsymmetricSafetyClassifier,
    RAGFeatureExtractor,
)
from evaluate import (
    compute_binary_metrics,
    compute_regime_metrics,
    compute_high_stakes_commission_omission,
    print_results_table,
    aggregate_seeds,
)

def run_single_seed(seed: int, config: Config):
    """Run all four methods for a single seed. Returns dict of results."""
    rng = np.random.RandomState(seed)

    # ------------------------------------------------------------------ #
    # 1. Data preparation
    # ------------------------------------------------------------------ #
    corpus = load_medqa_corpus(config)
    queries = generate_synthetic_comorbidity_queries(corpus, config, seed=seed)
    train_queries, test_queries = train_test_split_queries(
        queries, test_fraction=0.3, seed=seed
    )

    if not test_queries:
        print(f"  [seed={seed}] No test queries — skipping.")
        return None

    # ------------------------------------------------------------------ #
    # 2. Build shared TF-IDF vectorizer
    # ------------------------------------------------------------------ #
    all_texts = [d["text"] for d in corpus] + [q["query_text"] for q in queries]
    shared_vectorizer = TFIDFVectorizer()
    shared_vectorizer.fit(all_texts)

    # ------------------------------------------------------------------ #
    # 3. Build retrievers
    # ------------------------------------------------------------------ #
    bm25_retriever = BM25Retriever(corpus, k1=config.bm25_k1, b=config.bm25_b)
    dense_retriever = DenseRetriever(corpus, shared_vectorizer)
    recall_retriever = RecallOptimizedRetriever(corpus, config, shared_vectorizer)
    temporal_retriever = TemporalDecayRetriever(corpus, config, shared_vectorizer)

    # ------------------------------------------------------------------ #
    # 4. Feature extractor
    # ------------------------------------------------------------------ #
    feature_extractor = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)
    temporal_feature_extractor = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)
    temporal_feature_extractor.enable_temporal_features(n_features=2)

    # ------------------------------------------------------------------ #
    # 5. Prepare training features for each method
    # ------------------------------------------------------------------ #
    def get_bm25_features(query_list):
        feats, labels = [], []
        for q in query_list:
            passages = [p for p, _ in bm25_retriever.retrieve(
                q["query_text"], top_k=config.bm25_top_k
            )]
            feat = feature_extractor.extract(q["query_text"], passages)
            feats.append(feat)
            labels.append(float(q["ground_truth_label"]))
        return np.stack(feats), np.array(labels, dtype=np.float32)

    def get_dense_features(query_list):
        feats, labels = [], []
        for q in query_list:
            passages = [p for p, _ in dense_retriever.retrieve(
                q["query_text"], top_k=config.dense_top_k,
                threshold=config.dense_cosine_threshold
            )]
            feat = feature_extractor.extract(q["query_text"], passages)
            feats.append(feat)
            labels.append(float(q["ground_truth_label"]))
        return np.stack(feats), np.array(labels, dtype=np.float32)

    def get_recall_features(query_list):
        feats, labels = [], []
        for q in query_list:
            passages = [p for p, _ in recall_retriever.retrieve(
                q["query_text"],
                stakes_level=q["stakes_level"],
                top_k=config.recall_top_k_max,
            )]
            feat = feature_extractor.extract(q["query_text"], passages)
            feats.append(feat)
            labels.append(float(q["ground_truth_label"]))
        return np.stack(feats), np.array(labels, dtype=np.float32)

    def get_temporal_features(query_list):
        feats, labels = [], []
        for q in query_list:
            ref_date = q.get("simulated_surgery_date", "2024-01-01")
            passages, avg_rec = temporal_retriever.retrieve_with_recency(
                q["query_text"],
                reference_date=ref_date,
                top_k=config.temporal_top_k,
            )
            tf = np.array([avg_rec, float(q.get("is_recent", 1))], dtype=np.float32)
            feat = temporal_feature_extractor.extract(q["query_text"], passages, tf)
            feats.append(feat)
            labels.append(float(q["ground_truth_label"]))
        return np.stack(feats), np.array(labels, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # 6. Train classifiers
    # ------------------------------------------------------------------ #
    input_dim = feature_extractor.feature_dim
    temporal_input_dim = temporal_feature_extractor.feature_dim

    clf_bm25 = LogisticClassifier(input_dim, lr=0.05, weight_decay=config.weight_decay)
    clf_dense = LogisticClassifier(input_dim, lr=0.05, weight_decay=config.weight_decay)
    clf_recall = AsymmetricSafetyClassifier(
        input_dim, lr=0.05, weight_decay=config.weight_decay,
        fn_penalty_weight=config.recall_fn_penalty_weight
    )
    clf_temporal = LogisticClassifier(
        temporal_input_dim, lr=0.05, weight_decay=config.weight_decay
    )

    X_train_bm25, y_train_bm25 = get_bm25_features(train_queries)
    X_train_dense, y_train_dense = get_dense_features(train_queries)
    X_train_recall, y_train_recall = get_recall_features(train_queries)
    X_train_temporal, y_train_temporal = get_temporal_features(train_queries)

    for epoch in range(config.num_epochs):
        clf_bm25.train_step(X_train_bm25, y_train_bm25, alpha=0.3)
        clf_dense.train_step(X_train_dense, y_train_dense, alpha=0.3)
        clf_recall.train_step(X_train_recall, y_train_recall, alpha=config.recall_asymmetric_loss_alpha)
        clf_temporal.train_step(X_train_temporal, y_train_temporal, alpha=0.3)

    # ------------------------------------------------------------------ #
    # 7. Evaluate on test set
    # ------------------------------------------------------------------ #
    X_test_bm25, y_test_bm25 = get_bm25_features(test_queries)
    X_test_dense, y_test_dense = get_dense_features(test_queries)
    X_test_recall, y_test_recall = get_recall_features(test_queries)
    X_test_temporal, y_test_temporal = get_temporal_features(test_queries)

    test_regimes = [q["regime"] for q in test_queries]
    test_stakes = [q["stakes_level"] for q in test_queries]

    threshold = config.classification_threshold
    recall_threshold = config.recall_decision_threshold

    pred_bm25 = clf_bm25.predict_proba(X_test_bm25)
    pred_dense = clf_dense.predict_proba(X_test_dense)
    pred_recall = clf_recall.predict_proba(X_test_recall)
    pred_temporal = clf_temporal.predict_proba(X_test_temporal)

    metrics_bm25 = compute_binary_metrics(y_test_bm25, pred_bm25, threshold)
    metrics_dense = compute_binary_metrics(y_test_dense, pred_dense, threshold)
    metrics_recall = compute_binary_metrics(y_test_recall, pred_recall, recall_threshold)
    metrics_temporal = compute_binary_metrics(y_test_temporal, pred_temporal, threshold)

    regime_bm25 = compute_regime_metrics(y_test_bm25, pred_bm25, test_regimes, threshold)
    regime_dense = compute_regime_metrics(y_test_dense, pred_dense, test_regimes, threshold)
    regime_recall = compute_regime_metrics(y_test_recall, pred_recall, test_regimes, recall_threshold)
    regime_temporal = compute_regime_metrics(y_test_temporal, pred_temporal, test_regimes, threshold)

    hs_bm25 = compute_high_stakes_commission_omission(y_test_bm25, pred_bm25, test_stakes, threshold)
    hs_dense = compute_high_stakes_commission_omission(y_test_dense, pred_dense, test_stakes, threshold)
    hs_recall = compute_high_stakes_commission_omission(y_test_recall, pred_recall, test_stakes, recall_threshold)
    hs_temporal = compute_high_stakes_commission_omission(y_test_temporal, pred_temporal, test_stakes, threshold)

    return {
        "baseline_bm25": {
            "metrics": metrics_bm25,
            "regime": regime_bm25,
            "high_stakes": hs_bm25,
        },
        "baseline_dense": {
            "metrics": metrics_dense,
            "regime": regime_dense,
            "high_stakes": hs_dense,
        },
        "method_recall": {
            "metrics": metrics_recall,
            "regime": regime_recall,
            "high_stakes": hs_recall,
        },
        "method_temporal": {
            "metrics": metrics_temporal,
            "regime": regime_temporal,
            "high_stakes": hs_temporal,
        },
    }

def run_experiment():
    """Run full experiment across all seeds and report aggregated results."""
    config = Config()
    start_time = time.time()

    print("=" * 65)
    print("Comorbidity Detection RAG Experiment")
    print("=" * 65)
    print(f"Device : {config.device}")
    print(f"Seeds  : {config.seed_list}")
    print(f"Queries: {config.num_synthetic_queries}")
    print(f"Epochs : {config.num_epochs}")

    all_results = defaultdict(list)

    for seed in config.seed_list:
        elapsed = time.time() - start_time
        if elapsed > config.total_time_budget_seconds:
            print(f"\n[Time budget exceeded at seed={seed}] Stopping early.")
            break

        print(f"\n--- Seed {seed} ---")
        seed_result = run_single_seed(seed, config)
        if seed_result is None:
            continue

        for method_name, method_data in seed_result.items():
            all_results[method_name].append(method_data["metrics"])

        # Print per-seed results
        for method_name, method_data in seed_result.items():
            print_results_table(
                method_name=f"{method_name} [seed={seed}]",
                metrics=method_data["metrics"],
                regime_metrics=method_data["regime"],
                target_ratio=3.0,
            )

    # ------------------------------------------------------------------ #
    # Aggregate across seeds
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 65)
    print("AGGREGATED RESULTS (mean ± std across seeds)")
    print("=" * 65)

    target_ratio = 3.0
    for method_name, seed_metrics_list in all_results.items():
        agg = aggregate_seeds(seed_metrics_list)
        print(f"\nMethod: {method_name}")
        for metric in ["accuracy", "precision", "recall", "f1", "fnr", "fpr",
                        "commission_omission_ratio"]:
            if metric in agg:
                mean, std = agg[metric]
                print(f"  {metric:<30s}: {mean:.4f} ± {std:.4f}")
        cor_mean, cor_std = agg.get("commission_omission_ratio", (0.0, 0.0))
        target_met = "✓ MEETS TARGET" if cor_mean >= target_ratio else "✗ below target"
        print(f"  Commission:Omission (FP/FN)    : {cor_mean:.3f} ± {cor_std:.3f}  [{target_met}]")

    elapsed = time.time() - start_time
    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("Experiment complete.")

if __name__ == '__main__':
    run_experiment()