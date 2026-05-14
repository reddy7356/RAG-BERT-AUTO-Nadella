Looking at the error, the issue is clear: `run_experiment()` is called in `main.py` but never defined. I need to implement the `run_experiment` function that uses the existing modules.

```python
"""
Main experiment runner for comorbidity detection RAG evaluation.
"""

import numpy as np
import time
import torch
from typing import List, Dict, Tuple

from config import Config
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

def run_single_seed(config: Config, seed: int) -> Dict:
    """Run all methods for a single seed and return results dict."""
    np.random.seed(seed)

    # Load corpus and generate queries
    corpus = load_medqa_corpus(config)
    queries = generate_synthetic_comorbidity_queries(corpus, config, seed=seed)
    train_queries, test_queries = train_test_split_queries(queries, test_fraction=0.3, seed=seed)

    # Build shared vocabulary from corpus + queries
    all_texts = [d["text"] for d in corpus]
    all_texts += [q["query_text"] for q in queries]
    shared_vectorizer = TFIDFVectorizer()
    shared_vectorizer.fit(all_texts)

    results = {}

    # -----------------------------------------------------------------------
    # Baseline 1: BM25 + Logistic Regression
    # -----------------------------------------------------------------------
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

    X_train_bm25 = np.stack(train_features_bm25, axis=0)
    y_train_bm25 = np.array(train_labels_bm25, dtype=np.float32)

    clf_bm25 = LogisticClassifier(input_dim=X_train_bm25.shape[1], lr=0.05, weight_decay=0.01)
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

    X_test_bm25 = np.stack(test_features_bm25, axis=0)
    y_test_bm25 = np.array(test_labels_bm25, dtype=np.float32)
    y_pred_bm25 = clf_bm25.predict_proba(X_test_bm25)

    metrics_bm25 = compute_binary_metrics(y_test_bm25, y_pred_bm25, threshold=config.classification_threshold)
    regime_metrics_bm25 = compute_regime_metrics(y_test_bm25, y_pred_bm25, test_regimes_bm25, threshold=config.classification_threshold)
    hs_metrics_bm25 = compute_high_stakes_commission_omission(y_test_bm25, y_pred_bm25, test_stakes_bm25, threshold=config.classification_threshold)

    results["baseline_1_bm25"] = {
        "metrics": metrics_bm25,
        "regime_metrics": regime_metrics_bm25,
        "hs_metrics": hs_metrics_bm25,
    }

    # -----------------------------------------------------------------------
    # Baseline 2: Dense RAG + Logistic Regression
    # -----------------------------------------------------------------------
    dense_retriever = DenseRetriever(corpus, shared_vectorizer=shared_vectorizer)
    feature_extractor_dense = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

    train_features_dense = []
    train_labels_dense = []
    for q in train_queries:
        retrieved = dense_retriever.retrieve(q["query_text"], top_k=config.dense_top_k, threshold=0.0)
        passages = [doc for doc, _ in retrieved]
        feat = feature_extractor_dense.extract(q["query_text"], passages)
        train_features_dense.append(feat)
        train_labels_dense.append(float(q["ground_truth_label"]))

    X_train_dense = np.stack(train_features_dense, axis=0)
    y_train_dense = np.array(train_labels_dense, dtype=np.float32)

    clf_dense = LogisticClassifier(input_dim=X_train_dense.shape[1], lr=0.05, weight_decay=0.01)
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
        retrieved = dense_retriever.retrieve(q["query_text"], top_k=config.dense_top_k, threshold=0.0)
        passages = [doc for doc, _ in retrieved]
        feat = feature_extractor_dense.extract(q["query_text"], passages)
        test_features_dense.append(feat)
        test_labels_dense.append(float(q["ground_truth_label"]))
        test_regimes_dense.append(q["regime"])
        test_stakes_dense.append(q["stakes_level"])

    X_test_dense = np.stack(test_features_dense, axis=0)
    y_test_dense = np.array(test_labels_dense, dtype=np.float32)
    y_pred_dense = clf_dense.predict_proba(X_test_dense)

    metrics_dense = compute_binary_metrics(y_test_dense, y_pred_dense, threshold=config.classification_threshold)
    regime_metrics_dense = compute_regime_metrics(y_test_dense, y_pred_dense, test_regimes_dense, threshold=config.classification_threshold)
    hs_metrics_dense = compute_high_stakes_commission_omission(y_test_dense, y_pred_dense, test_stakes_dense, threshold=config.classification_threshold)

    results["baseline_2_dense"] = {
        "metrics": metrics_dense,
        "regime_metrics": regime_metrics_dense,
        "hs_metrics": hs_metrics_dense,
    }

    # -----------------------------------------------------------------------
    # Method 1: Recall-Optimized Asymmetric Safety RAG
    # -----------------------------------------------------------------------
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

    X_train_recall = np.stack(train_features_recall, axis=0)
    y_train_recall = np.array(train_labels_recall, dtype=np.float32)

    clf_recall = AsymmetricSafetyClassifier(
        input_dim=X_train_recall.shape[1],
        lr=0.05,
        weight_decay=0.01,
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

    X_test_recall = np.stack(test_features_recall, axis=0)
    y_test_recall = np.array(test_labels_recall, dtype=np.float32)
    y_pred_recall = clf_recall.predict_proba(X_test_recall)

    metrics_recall = compute_binary_metrics(y_test_recall, y_pred_recall, threshold=config.recall_decision_threshold)
    regime_metrics_recall = compute_regime_metrics(y_test_recall, y_pred_recall, test_regimes_recall, threshold=config.recall_decision_threshold)
    hs_metrics_recall = compute_high_stakes_commission_omission(y_test_recall, y_pred_recall, test_stakes_recall, threshold=config.recall_decision_threshold)

    results["method_1_recall_optimized"] = {
        "metrics": metrics_recall,
        "regime_metrics": regime_metrics_recall,
        "hs_metrics": hs_metrics_recall,
    }

    # -----------------------------------------------------------------------
    # Method 2: Temporal Provenance Decay RAG
    # -----------------------------------------------------------------------
    temporal_retriever = TemporalDecayRetriever(corpus, config, shared_vectorizer=shared_vectorizer)
    feature_extractor_temporal = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)
    feature_extractor_temporal.enable_temporal_features(n_features=2)

    train_features_temporal = []
    train_labels_temporal = []
    reference_date = "2024-01-01"
    for q in train_queries:
        retrieved, avg_recency = temporal_retriever.retrieve_with_recency(
            q["query_text"], reference_date=reference_date
        )
        passages = [doc for doc, _ in retrieved]
        temporal_feats = np.array([avg_recency, avg_recency], dtype=np.float32)
        feat = feature_extractor_temporal.extract(q["query_text"], passages, temporal_features=temporal_feats)
        train_features_temporal.append(feat)
        train_labels_temporal.append(float(q["ground_truth_label"]))

    X_train_temporal = np.stack(train_features_temporal, axis=0)
    y_train_temporal = np.array(train_labels_temporal, dtype=np.float32)

    clf_temporal = LogisticClassifier(
        input_dim=X_train_temporal.shape[1],
        lr=0.05,
        weight_decay=0.01,
    )
    for epoch in range(config.num_epochs):
        for start in range(0, len(X_train_temporal), config.train_batch_size):
            end = start + config.train_batch_size
            X_batch = X_train_temporal[start:end]
            y_batch = y_train_temporal[start:end]
            if len(X_batch) == 0:
                continue
            clf_temporal.train_step(X_batch, y_batch, alpha=0.3)

    test_features_temporal = []
    test_labels_temporal = []
    test_regimes_temporal = []
    test_stakes_temporal = []
    for q in test_queries:
        retrieved, avg_recency = temporal_retriever.retrieve_with_recency(
            q["query_text"], reference_date=reference_date
        )
        passages = [doc for doc, _ in retrieved]
        temporal_feats = np.array([avg_recency, avg_recency], dtype=np.float32)
        feat = feature_extractor_temporal.extract(q["query_text"], passages, temporal_features=temporal_feats)
        test_features_temporal.append(feat)
        test_labels_temporal.append(float(q["ground_truth_label"]))
        test_regimes_temporal.append(q["regime"])
        test_stakes_temporal.append(q["stakes_level"])

    X_test_temporal = np.stack(test_features_temporal, axis=0)
    y_test_temporal = np.array(test_labels_temporal, dtype=np.float32)
    y_pred_temporal = clf_temporal.predict_proba(X_test_temporal)

    metrics_temporal = compute_binary_metrics(y_test_temporal, y_pred_temporal, threshold=config.classification_threshold)
    regime_metrics_temporal = compute_regime_metrics(y_test_temporal, y_pred_temporal, test_regimes_temporal, threshold=config.classification_threshold)
    hs_metrics_temporal = compute_high_stakes_commission_omission(y_test_temporal, y_pred_temporal, test_stakes_temporal, threshold=config.classification_threshold)

    results["method_2_temporal_decay"] = {
        "metrics": metrics_temporal,
        "regime_metrics": regime_metrics_temporal,
        "hs_metrics": hs_metrics_temporal,