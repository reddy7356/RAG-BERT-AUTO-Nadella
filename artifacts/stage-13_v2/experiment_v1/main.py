```python
"""
Centralized hyperparameter configuration for all experiment conditions.
"""

import torch
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class Config:
    # Hardware
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_list = [0, 1, 2]
    total_time_budget_seconds = 1800

    # Dataset paths
    medqa_path = "/workspace/data/medqa"

    # Corpus / retrieval shared
    max_seq_length = 128
    top_k_passages = 5

    # BM25 (baseline_1)
    bm25_k1 = 1.5
    bm25_b = 0.75
    bm25_top_k = 5

    # Dense RAG (baseline_2)
    dense_cosine_threshold = 0.70
    dense_top_k = 5

    # Method 1 — Recall-Optimized Asymmetric Safety RAG
    recall_chunk_size = 256
    recall_chunk_overlap = 32
    recall_cosine_threshold_base = 0.50
    recall_high_stakes_reduction = 0.10
    recall_decision_threshold = 0.35
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0
    recall_asymmetric_loss_alpha = 0.3

    # Method 2 — Temporal Provenance Decay RAG
    temporal_chunk_size = 256
    temporal_chunk_overlap = 32
    temporal_combined_threshold = 0.45
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_top_k = 5

    # Evaluation
    high_stakes_categories = [
        "malignant_hyperthermia",
        "anticoagulation",
        "renal_impairment",
        "cardiac_disease",
    ]
    low_stakes_categories = [
        "mild_allergy",
        "resolved_infection",
        "musculoskeletal",
        "other_low_stakes",
    ]
    classification_threshold = 0.50
    num_synthetic_queries = 120

    # Training
    num_epochs = 3
    train_batch_size = 16
    lr = 0.05
    weight_decay = 0.01

    # Regime labels
    regimes = [
        "recent_high_stakes",
        "recent_low_stakes",
        "stale_high_stakes",
        "stale_low_stakes",
    ]
    recent_window_days = 180
    stale_threshold_days = 730

# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment():
    from data import load_medqa_corpus, generate_synthetic_comorbidity_queries, train_test_split_queries
    from retrieval import TFIDFVectorizer, BM25Retriever, DenseRetriever, RecallOptimizedRetriever, TemporalDecayRetriever
    from models import LogisticClassifier, AsymmetricSafetyClassifier, RAGFeatureExtractor
    from evaluate import (
        compute_binary_metrics,
        compute_regime_metrics,
        compute_high_stakes_commission_omission,
        print_results_table,
        aggregate_seeds,
    )

    config = Config()
    all_seed_results = {
        "baseline_bm25": [],
        "baseline_dense": [],
        "method_recall": [],
        "method_temporal": [],
    }

    for seed in config.seed_list:
        print(f"\n{'='*65}")
        print(f"Running seed {seed}")
        print(f"{'='*65}")

        np.random.seed(seed)

        # Load corpus and generate queries
        corpus = load_medqa_corpus(config)
        queries = generate_synthetic_comorbidity_queries(corpus, config, seed=seed)
        train_queries, test_queries = train_test_split_queries(queries, test_fraction=0.3, seed=seed)

        # Build shared vocabulary from all texts
        all_texts = [d["text"] for d in corpus]
        all_texts += [q["query_text"] for q in queries]

        shared_vectorizer = TFIDFVectorizer()
        shared_vectorizer.fit(all_texts)

        # ----------------------------------------------------------------
        # Baseline 1: BM25 + Logistic Classifier
        # ----------------------------------------------------------------
        bm25_retriever = BM25Retriever(corpus, k1=config.bm25_k1, b=config.bm25_b)
        feature_extractor_bm25 = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

        # Build training features
        train_features_bm25 = []
        train_labels_bm25 = []
        for q in train_queries:
            retrieved = bm25_retriever.retrieve(q["query_text"], top_k=config.bm25_top_k)
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_bm25.extract(q["query_text"], passages)
            train_features_bm25.append(feat)
            train_labels_bm25.append(float(q["ground_truth_label"]))

        X_train_bm25 = np.stack(train_features_bm25)
        y_train_bm25 = np.array(train_labels_bm25)

        clf_bm25 = LogisticClassifier(
            input_dim=X_train_bm25.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        for epoch in range(config.num_epochs):
            for start in range(0, len(X_train_bm25), config.train_batch_size):
                end = start + config.train_batch_size
                X_batch = X_train_bm25[start:end]
                y_batch = y_train_bm25[start:end]
                if len(X_batch) == 0:
                    continue
                clf_bm25.train_step(X_batch, y_batch, alpha=0.3)

        # Evaluate
        test_features_bm25 = []
        test_labels_bm25 = []
        test_regimes_bm25 = []
        test_stakes_bm25 = []
        for q in test_queries:
            retrieved = bm25_retriever.retrieve(q["query_text"], top_k=config.bm25_top_k)
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_bm25.extract(q["query_text"], passages)
            test_features_bm25.append(feat)
            test_labels_bm25.append(float(q["ground_truth_label"]))
            test_regimes_bm25.append(q["regime"])
            test_stakes_bm25.append(q["stakes_level"])

        X_test_bm25 = np.stack(test_features_bm25)
        y_test_bm25 = np.array(test_labels_bm25)
        preds_bm25 = clf_bm25.predict_proba(X_test_bm25)

        metrics_bm25 = compute_binary_metrics(y_test_bm25, preds_bm25, threshold=config.classification_threshold)
        regime_metrics_bm25 = compute_regime_metrics(y_test_bm25, preds_bm25, test_regimes_bm25, threshold=config.classification_threshold)
        print_results_table("Baseline BM25", metrics_bm25, regime_metrics_bm25)
        all_seed_results["baseline_bm25"].append(metrics_bm25)

        # ----------------------------------------------------------------
        # Baseline 2: Dense RAG + Logistic Classifier
        # ----------------------------------------------------------------
        dense_retriever = DenseRetriever(corpus, shared_vectorizer=shared_vectorizer)
        feature_extractor_dense = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

        train_features_dense = []
        train_labels_dense = []
        for q in train_queries:
            retrieved = dense_retriever.retrieve(q["query_text"], top_k=config.dense_top_k, threshold=config.dense_cosine_threshold)
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_dense.extract(q["query_text"], passages)
            train_features_dense.append(feat)
            train_labels_dense.append(float(q["ground_truth_label"]))

        X_train_dense = np.stack(train_features_dense)
        y_train_dense = np.array(train_labels_dense)

        clf_dense = LogisticClassifier(
            input_dim=X_train_dense.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        for epoch in range(config.num_epochs):
            for start in range(0, len(X_train_dense), config.train_batch_size):
                end = start + config.train_batch_size
                X_batch = X_train_dense[start:end]
                y_batch = y_train_dense[start:end]
                if len(X_batch) == 0:
                    continue
                clf_dense.train_step(X_batch, y_batch, alpha=0.3)

        test_features_dense = []
        test_labels_dense = []
        test_regimes_dense = []
        test_stakes_dense = []
        for q in test_queries:
            retrieved = dense_retriever.retrieve(q["query_text"], top_k=config.dense_top_k, threshold=config.dense_cosine_threshold)
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_dense.extract(q["query_text"], passages)
            test_features_dense.append(feat)
            test_labels_dense.append(float(q["ground_truth_label"]))
            test_regimes_dense.append(q["regime"])
            test_stakes_dense.append(q["stakes_level"])

        X_test_dense = np.stack(test_features_dense)
        y_test_dense = np.array(test_labels_dense)
        preds_dense = clf_dense.predict_proba(X_test_dense)

        metrics_dense = compute_binary_metrics(y_test_dense, preds_dense, threshold=config.classification_threshold)
        regime_metrics_dense = compute_regime_metrics(y_test_dense, preds_dense, test_regimes_dense, threshold=config.classification_threshold)
        print_results_table("Baseline Dense RAG", metrics_dense, regime_metrics_dense)
        all_seed_results["baseline_dense"].append(metrics_dense)

        # ----------------------------------------------------------------
        # Method 1: Recall-Optimized Asymmetric Safety RAG
        # ----------------------------------------------------------------
        recall_retriever = RecallOptimizedRetriever(corpus, config, shared_vectorizer=shared_vectorizer)
        feature_extractor_recall = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

        train_features_recall = []
        train_labels_recall = []
        for q in train_queries:
            retrieved = recall_retriever.retrieve(q["query_text"], stakes_level=q["stakes_level"])
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_recall.extract(q["query_text"], passages)
            train_features_recall.append(feat)
            train_labels_recall.append(float(q["ground_truth_label"]))

        X_train_recall = np.stack(train_features_recall)
        y_train_recall = np.array(train_labels_recall)

        clf_recall = AsymmetricSafetyClassifier(
            input_dim=X_train_recall.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
            fn_penalty_weight=config.recall_fn_penalty_weight,
        )
        for epoch in range(config.num_epochs):
            for start in range(0, len(X_train_recall), config.train_batch_size):
                end = start + config.train_batch_size
                X_batch = X_train_recall[start:end]
                y_batch = y_train_recall[start:end]
                if len(X_batch) == 0:
                    continue
                clf_recall.train_step(X_batch, y_batch, alpha=config.recall_asymmetric_loss_alpha)

        test_features_recall = []
        test_labels_recall = []
        test_regimes_recall = []
        test_stakes_recall = []
        for q in test_queries:
            retrieved = recall_retriever.retrieve(q["query_text"], stakes_level=q["stakes_level"])
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_recall.extract(q["query_text"], passages)
            test_features_recall.append(feat)
            test_labels_recall.append(float(q["ground_truth_label"]))
            test_regimes_recall.append(q["regime"])
            test_stakes_recall.append(q["stakes_level"])

        X_test_recall = np.stack(test_features_recall)
        y_test_recall = np.array(test_labels_recall)
        preds_recall = clf_recall.predict_proba(X_test_recall)

        metrics_recall = compute_binary_metrics(y_test_recall, preds_recall, threshold=config.recall_decision_threshold)
        regime_metrics_recall = compute_regime_metrics(y_test_recall, preds_recall, test_regimes_recall, threshold=config.recall_decision_threshold)
        hs_metrics_recall = compute_high_stakes_commission_omission(y_test_recall, preds_recall, test_stakes_recall, threshold=config.recall_decision_threshold)
        print_results_table("Method 1: Recall-Optimized Asymmetric Safety RAG", metrics_recall, regime_metrics_recall)
        print(f"  High-stakes commission:omission ratio: {hs_metrics_recall.get('commission_omission_ratio', 0.0):.3f}")
        all_seed_results["method_recall"].append(metrics_recall)

        # ----------------------------------------------------------------
        # Method 2: Temporal Provenance Decay RAG
        # ----------------------------------------------------------------
        temporal_retriever = TemporalDecayRetriever(corpus, config, shared_vectorizer=shared_vectorizer)
        feature_extractor_temporal = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)
        feature_extractor_temporal.enable_temporal_features(n_features=2)

        train_features_temporal = []
        train_labels_temporal = []
        for q in train_queries:
            ref_date = q.get("simulated_surgery_date", "2024-01-01")
            retrieved, avg_recency = temporal_retriever.retrieve_with_recency(
                q["query_text"], reference_date=ref_date, top_k=config.temporal_top_k
            )
            passages = [doc for doc, _ in retrieved]
            temporal_feat = np.array([avg_recency, float(q.get("is_recent", 1))], dtype=np.float32)
            feat = feature_extractor_temporal.extract(q["query_text"], passages, temporal_features=temporal_feat)
            train_features_temporal.append(feat)
            train_labels_temporal.append(float(q["ground_truth_label"]))

        X_train_temporal = np.stack(train_features_temporal)
        y_train_temporal = np.array(train_labels_temporal)

        clf_temporal = LogisticClassifier(
            input_dim=X_train_temporal.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,