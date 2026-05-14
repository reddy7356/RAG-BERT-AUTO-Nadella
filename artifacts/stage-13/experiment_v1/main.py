"""Main experiment runner."""
import numpy as np
from typing import List, Dict, Tuple

import torch

class Config:
    device = "cpu"
    seed_list = [0, 1, 2]

    # Corpus
    num_corpus_docs = 300
    num_queries = 75

    # BM25
    bm25_k1 = 1.5
    bm25_b = 0.75
    bm25_top_k = 5

    # Dense RAG
    dense_cosine_threshold = 0.70
    dense_top_k = 5

    # Method 1 - Recall Optimized
    recall_cosine_threshold_base = 0.55
    recall_high_stakes_reduction = 0.10
    recall_decision_threshold = 0.35
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0

    # Method 2 - Temporal Provenance
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_combined_threshold = 0.50
    temporal_top_k = 5

    # Chunking
    chunk_size = 64
    chunk_overlap = 8

    # Training
    num_epochs = 5
    lr = 0.05
    weight_decay = 0.01

    # Categories
    high_stakes_categories = [
        "malignant_hyperthermia", "anticoagulation",
        "renal_impairment", "cardiac_disease"
    ]
    low_stakes_categories = [
        "mild_allergy", "resolved_infection",
        "musculoskeletal", "other_low_stakes"
    ]

def run_experiment():
    from data_generator import PreoperativeCorpusGenerator
    from retrieval import TFIDFVectorizer, BM25Retriever, DenseRetriever, TemporalDecayRetriever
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
        "method1_recall": [],
        "method2_temporal": [],
    }

    for seed in config.seed_list:
        print(f"\n{'='*65}")
        print(f"Running seed {seed}")
        print(f"{'='*65}")

        # Generate data
        gen = PreoperativeCorpusGenerator(seed=seed)
        corpus = gen.generate_corpus(n_documents=config.num_corpus_docs)
        queries = gen.generate_queries(n_queries=config.num_queries)

        corpus_texts = [d["text"] for d in corpus]

        # Build vectorizer on corpus
        vectorizer = TFIDFVectorizer()
        vectorizer.fit(corpus_texts)

        # Split queries into train/test (60/40)
        rng = np.random.RandomState(seed)
        indices = list(range(len(queries)))
        rng.shuffle(indices)
        split = int(0.6 * len(indices))
        train_idx = indices[:split]
        test_idx = indices[split:]
        train_queries = [queries[i] for i in train_idx]
        test_queries = [queries[i] for i in test_idx]

        y_test = np.array([q["label"] for q in test_queries], dtype=float)
        stakes_test = [q["stakes"] for q in test_queries]
        regimes_test = [f"{q['recency']}_{q['stakes']}_stakes" for q in test_queries]

        # ----------------------------------------------------------------
        # Baseline 1: BM25 + Logistic Classifier
        # ----------------------------------------------------------------
        bm25 = BM25Retriever(corpus, k1=config.bm25_k1, b=config.bm25_b)
        feature_extractor_bm25 = RAGFeatureExtractor(vectorizer)

        # Build train features
        train_feats_bm25 = []
        train_labels_bm25 = []
        for q in train_queries:
            retrieved = [doc for doc, _ in bm25.retrieve(q["text"], top_k=config.bm25_top_k)]
            feat = feature_extractor_bm25.extract(q["text"], retrieved)
            train_feats_bm25.append(feat)
            train_labels_bm25.append(float(q["label"]))

        X_train_bm25 = np.stack(train_feats_bm25, axis=0)
        y_train_bm25 = np.array(train_labels_bm25, dtype=float)

        clf_bm25 = LogisticClassifier(
            input_dim=X_train_bm25.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
            seed=seed,
        )
        for epoch in range(config.num_epochs):
            loss = clf_bm25.train_step(X_train_bm25, y_train_bm25)

        # Test
        test_feats_bm25 = []
        for q in test_queries:
            retrieved = [doc for doc, _ in bm25.retrieve(q["text"], top_k=config.bm25_top_k)]
            feat = feature_extractor_bm25.extract(q["text"], retrieved)
            test_feats_bm25.append(feat)
        X_test_bm25 = np.stack(test_feats_bm25, axis=0)
        y_pred_bm25 = clf_bm25.predict_proba(X_test_bm25)

        metrics_bm25 = compute_binary_metrics(y_test, y_pred_bm25)
        regime_metrics_bm25 = compute_regime_metrics(y_test, y_pred_bm25, regimes_test)
        all_seed_results["baseline_bm25"].append(metrics_bm25)
        print_results_table("Baseline BM25", metrics_bm25, regime_metrics_bm25)

        # ----------------------------------------------------------------
        # Baseline 2: Dense RAG + Logistic Classifier
        # ----------------------------------------------------------------
        dense_retriever = DenseRetriever(corpus, vectorizer)
        feature_extractor_dense = RAGFeatureExtractor(vectorizer)

        train_feats_dense = []
        train_labels_dense = []
        for q in train_queries:
            retrieved = [doc for doc, _ in dense_retriever.retrieve(
                q["text"], top_k=config.dense_top_k, threshold=config.dense_cosine_threshold
            )]
            feat = feature_extractor_dense.extract(q["text"], retrieved)
            train_feats_dense.append(feat)
            train_labels_dense.append(float(q["label"]))

        X_train_dense = np.stack(train_feats_dense, axis=0)
        y_train_dense = np.array(train_labels_dense, dtype=float)

        clf_dense = LogisticClassifier(
            input_dim=X_train_dense.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
            seed=seed,
        )
        for epoch in range(config.num_epochs):
            loss = clf_dense.train_step(X_train_dense, y_train_dense)

        test_feats_dense = []
        for q in test_queries:
            retrieved = [doc for doc, _ in dense_retriever.retrieve(
                q["text"], top_k=config.dense_top_k, threshold=config.dense_cosine_threshold
            )]
            feat = feature_extractor_dense.extract(q["text"], retrieved)
            test_feats_dense.append(feat)
        X_test_dense = np.stack(test_feats_dense, axis=0)
        y_pred_dense = clf_dense.predict_proba(X_test_dense)

        metrics_dense = compute_binary_metrics(y_test, y_pred_dense)
        regime_metrics_dense = compute_regime_metrics(y_test, y_pred_dense, regimes_test)
        all_seed_results["baseline_dense"].append(metrics_dense)
        print_results_table("Baseline Dense RAG", metrics_dense, regime_metrics_dense)

        # ----------------------------------------------------------------
        # Method 1: Recall-Optimized Asymmetric Safety RAG
        # ----------------------------------------------------------------
        feature_extractor_recall = RAGFeatureExtractor(vectorizer)

        def get_recall_threshold(stakes: str) -> float:
            base = config.recall_cosine_threshold_base
            if stakes == "high":
                return max(0.0, base - config.recall_high_stakes_reduction)
            return base

        train_feats_recall = []
        train_labels_recall = []
        for q in train_queries:
            threshold = get_recall_threshold(q["stakes"])
            top_k = config.recall_top_k_max if q["stakes"] == "high" else config.dense_top_k
            retrieved = [doc for doc, _ in dense_retriever.retrieve(
                q["text"], top_k=top_k, threshold=threshold
            )]
            feat = feature_extractor_recall.extract(q["text"], retrieved)
            train_feats_recall.append(feat)
            train_labels_recall.append(float(q["label"]))

        X_train_recall = np.stack(train_feats_recall, axis=0)
        y_train_recall = np.array(train_labels_recall, dtype=float)

        clf_recall = AsymmetricSafetyClassifier(
            input_dim=X_train_recall.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
            fn_penalty_weight=config.recall_fn_penalty_weight,
            seed=seed,
        )
        for epoch in range(config.num_epochs):
            loss = clf_recall.train_step(X_train_recall, y_train_recall)

        test_feats_recall = []
        for q in test_queries:
            threshold = get_recall_threshold(q["stakes"])
            top_k = config.recall_top_k_max if q["stakes"] == "high" else config.dense_top_k
            retrieved = [doc for doc, _ in dense_retriever.retrieve(
                q["text"], top_k=top_k, threshold=threshold
            )]
            feat = feature_extractor_recall.extract(q["text"], retrieved)
            test_feats_recall.append(feat)
        X_test_recall = np.stack(test_feats_recall, axis=0)
        y_pred_recall = clf_recall.predict_proba(X_test_recall)

        metrics_recall = compute_binary_metrics(
            y_test, y_pred_recall, threshold=config.recall_decision_threshold
        )
        regime_metrics_recall = compute_regime_metrics(
            y_test, y_pred_recall, regimes_test, threshold=config.recall_decision_threshold
        )
        all_seed_results["method1_recall"].append(metrics_recall)
        print_results_table("Method 1: Recall-Optimized Safety RAG", metrics_recall, regime_metrics_recall)

        # ----------------------------------------------------------------
        # Method 2: Temporal Provenance Decay RAG
        # ----------------------------------------------------------------
        temporal_retriever = TemporalDecayRetriever(
            corpus,
            vectorizer,
            cosine_weight=config.temporal_cosine_weight,
            recency_weight=config.temporal_recency_weight,
            decay_halflife_days=config.temporal_decay_halflife_days,
            threshold=config.temporal_combined_threshold,
            top_k=config.temporal_top_k,
        )
        feature_extractor_temporal = RAGFeatureExtractor(vectorizer)

        train_feats_temporal = []
        train_labels_temporal = []
        for q in train_queries:
            retrieved = [doc for doc, _ in temporal_retriever.retrieve(q["text"])]
            feat = feature_extractor_temporal.extract(q["text"], retrieved)
            train_feats_temporal.append(feat)
            train_labels_temporal.append(float(q["label"]))

        X_train_temporal = np.stack(train_feats_temporal, axis=0)
        y_train_temporal = np.array(train_labels_temporal, dtype=float)

        clf_temporal = LogisticClassifier(
            input_dim=X_train_temporal.shape[1],
            lr=config.lr,
            weight_decay=config.weight_decay,
            seed=seed,
        )
        for epoch in range(config.num_epochs):
            loss = clf_temporal.train_step(X_train_temporal, y_train_temporal)

        test_feats_temporal = []
        for q in test_queries:
            retrieved = [doc for doc, _ in temporal_retriever.retrieve(q["text"])]
            feat = feature_extractor_temporal.extract(q["text"], retrieved)
            test_feats_temporal.append(feat)
        X_test_temporal = np.stack(test_feats_temporal, axis=0)
        y_pred_temporal = clf_temporal.predict_proba(X_test_temporal)

        metrics_temporal = compute_binary_metrics(y_test, y_pred_temporal)
        regime_metrics_temporal = compute_regime_metrics(y_test, y_pred_temporal, regimes_test)
        all_seed_results["method2_temporal"].append(metrics_temporal)
        print_results_table("Method 2: Temporal Provenance Decay RAG", metrics_temporal, regime_metrics_temporal)

    # ----------------------------------------------------------------
    # Aggregate across seeds
    # ----------------------------------------------------------------
    print(f"\n{'='*65}")
    print("AGGREGATED RESULTS ACROSS SEEDS")
    print(f"{'='*65}")
    for method_name, seed_results in all_seed_results.items():
        agg = aggregate_seeds(seed_results)
        print(f"\n{method_name}:")
        for metric in ["accuracy", "precision", "recall", "f1", "fnr", "commission_omission_ratio"]:
            if metric in agg:
                mean, std = agg[metric]
                print(f"  {metric:<35s}: {mean:.4f} ± {std:.4f}")

if __name__ == '__main__':
    run_experiment()