"""Centralized hyperparameter configuration and experiment runner."""
import numpy as np
from datetime import datetime
from collections import defaultdict

import torch

from retrieval import TFIDFVectorizer, BM25Retriever, DenseRetriever, RecallOptimizedRetriever, TemporalDecayRetriever
from models import LogisticClassifier, AsymmetricSafetyClassifier, RAGFeatureExtractor
from evaluate import compute_binary_metrics, compute_regime_metrics, print_results_table
from data_generator import PreoperativeCorpusGenerator

class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    # Recall-Optimized
    recall_cosine_threshold_base = 0.60
    recall_high_stakes_reduction = 0.05
    recall_decision_threshold = 0.40
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0

    # Temporal Provenance
    temporal_combined_threshold = 0.55
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_top_k = 5

    # Chunking
    recall_chunk_size = 64
    recall_chunk_overlap = 8
    temporal_chunk_size = 64
    temporal_chunk_overlap = 8

    # Categories
    high_stakes_categories = ["malignant_hyperthermia", "anticoagulation", "renal_impairment", "cardiac_disease"]
    low_stakes_categories = ["mild_allergy", "resolved_infection", "musculoskeletal", "other_low_stakes"]

    # Training
    classification_threshold = 0.50
    num_epochs = 3
    lr = 0.05
    weight_decay = 0.01

    recent_window_days = 180
    stale_threshold_days = 730

def run_single_seed(seed: int, config: Config):
    """Run all four methods for a single seed and return results."""
    gen = PreoperativeCorpusGenerator(seed=seed)
    corpus = gen.generate_corpus(n_documents=config.num_corpus_docs)
    queries = gen.generate_queries(n_queries=config.num_queries)

    corpus_texts = [d["text"] for d in corpus]
    query_texts = [q["text"] for q in queries]
    y_true = np.array([q["label"] for q in queries], dtype=float)
    stakes_levels = [q["stakes"] for q in queries]
    regimes = [f"{q['recency']}_{q['stakes']}_stakes" for q in queries]

    # Shared vectorizer fitted on corpus
    shared_vec = TFIDFVectorizer()
    shared_vec.fit(corpus_texts)

    results = {}

    # ------------------------------------------------------------------
    # Baseline 1: BM25 + Logistic Classifier
    # ------------------------------------------------------------------
    bm25 = BM25Retriever(corpus, k1=config.bm25_k1, b=config.bm25_b)
    fe_bm25 = RAGFeatureExtractor(shared_vectorizer=shared_vec)
    clf_bm25 = LogisticClassifier(
        input_dim=fe_bm25.feature_dim,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    # Build training features
    train_passages_bm25 = [bm25.retrieve(q["text"], top_k=config.bm25_top_k) for q in queries]
    train_passages_bm25 = [[doc for doc, _ in passages] for passages in train_passages_bm25]
    X_bm25 = fe_bm25.extract_batch(query_texts, train_passages_bm25)

    for epoch in range(config.num_epochs):
        loss = clf_bm25.train_step(X_bm25, y_true)

    y_pred_bm25 = clf_bm25.predict_proba(X_bm25)
    metrics_bm25 = compute_binary_metrics(y_true, y_pred_bm25, threshold=config.classification_threshold)
    regime_metrics_bm25 = compute_regime_metrics(y_true, y_pred_bm25, regimes, threshold=config.classification_threshold)
    results["baseline_1_bm25"] = {"metrics": metrics_bm25, "regime_metrics": regime_metrics_bm25}

    # ------------------------------------------------------------------
    # Baseline 2: Dense RAG + Logistic Classifier
    # ------------------------------------------------------------------
    dense = DenseRetriever(corpus, shared_vectorizer=shared_vec)
    fe_dense = RAGFeatureExtractor(shared_vectorizer=shared_vec)
    clf_dense = LogisticClassifier(
        input_dim=fe_dense.feature_dim,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    train_passages_dense = [dense.retrieve(q["text"], top_k=config.dense_top_k) for q in queries]
    train_passages_dense = [[doc for doc, _ in passages] for passages in train_passages_dense]
    X_dense = fe_dense.extract_batch(query_texts, train_passages_dense)

    for epoch in range(config.num_epochs):
        loss = clf_dense.train_step(X_dense, y_true)

    y_pred_dense = clf_dense.predict_proba(X_dense)
    metrics_dense = compute_binary_metrics(y_true, y_pred_dense, threshold=config.classification_threshold)
    regime_metrics_dense = compute_regime_metrics(y_true, y_pred_dense, regimes, threshold=config.classification_threshold)
    results["baseline_2_dense"] = {"metrics": metrics_dense, "regime_metrics": regime_metrics_dense}

    # ------------------------------------------------------------------
    # Method 1: Recall-Optimized Asymmetric Safety RAG
    # ------------------------------------------------------------------
    recall_ret = RecallOptimizedRetriever(
        corpus=corpus,
        cosine_threshold_base=config.recall_cosine_threshold_base,
        high_stakes_reduction=config.recall_high_stakes_reduction,
        top_k_max=config.recall_top_k_max,
        shared_vectorizer=shared_vec,
    )
    fe_recall = RAGFeatureExtractor(shared_vectorizer=shared_vec)
    clf_recall = AsymmetricSafetyClassifier(
        input_dim=fe_recall.feature_dim,
        lr=config.lr,
        weight_decay=config.weight_decay,
        fn_penalty_weight=config.recall_fn_penalty_weight,
    )

    train_passages_recall = [recall_ret.retrieve(q["text"], stakes=q["stakes"]) for q in queries]
    train_passages_recall = [[doc for doc, _ in passages] for passages in train_passages_recall]
    X_recall = fe_recall.extract_batch(query_texts, train_passages_recall)

    for epoch in range(config.num_epochs):
        loss = clf_recall.train_step(X_recall, y_true, alpha=config.recall_fn_penalty_weight)

    y_pred_recall = clf_recall.predict_proba(X_recall)
    metrics_recall = compute_binary_metrics(y_true, y_pred_recall, threshold=config.recall_decision_threshold)
    regime_metrics_recall = compute_regime_metrics(y_true, y_pred_recall, regimes, threshold=config.recall_decision_threshold)
    results["method_1_recall"] = {"metrics": metrics_recall, "regime_metrics": regime_metrics_recall}

    # ------------------------------------------------------------------
    # Method 2: Temporal Provenance Decay RAG
    # ------------------------------------------------------------------
    temporal_ret = TemporalDecayRetriever(
        corpus=corpus,
        cosine_weight=config.temporal_cosine_weight,
        recency_weight=config.temporal_recency_weight,
        combined_threshold=config.temporal_combined_threshold,
        decay_halflife_days=config.temporal_decay_halflife_days,
        top_k=config.temporal_top_k,
        shared_vectorizer=shared_vec,
    )
    fe_temporal = RAGFeatureExtractor(shared_vectorizer=shared_vec)
    clf_temporal = LogisticClassifier(
        input_dim=fe_temporal.feature_dim,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    train_passages_temporal = [temporal_ret.retrieve(q["text"], recency_filter=q["recency"]) for q in queries]
    train_passages_temporal = [[doc for doc, _ in passages] for passages in train_passages_temporal]
    X_temporal = fe_temporal.extract_batch(query_texts, train_passages_temporal)

    for epoch in range(config.num_epochs):
        loss = clf_temporal.train_step(X_temporal, y_true)

    y_pred_temporal = clf_temporal.predict_proba(X_temporal)
    metrics_temporal = compute_binary_metrics(y_true, y_pred_temporal, threshold=config.classification_threshold)
    regime_metrics_temporal = compute_regime_metrics(y_true, y_pred_temporal, regimes, threshold=config.classification_threshold)
    results["method_2_temporal"] = {"metrics": metrics_temporal, "regime_metrics": regime_metrics_temporal}

    return results

def run_experiment():
    """Run experiment across all seeds and aggregate results."""
    config = Config()

    all_results = defaultdict(list)

    for seed in config.seed_list:
        print(f"\n{'='*65}")
        print(f"Running seed {seed}...")
        seed_results = run_single_seed(seed, config)
        for method_name, res in seed_results.items():
            all_results[method_name].append(res["metrics"])

    print(f"\n\n{'='*65}")
    print("AGGREGATED RESULTS ACROSS SEEDS")
    print(f"{'='*65}")

    # Print per-method aggregated metrics
    for method_name, metrics_list in all_results.items():
        agg = {}
        all_keys = metrics_list[0].keys()
        for key in all_keys:
            vals = [m[key] for m in metrics_list]
            arr = np.array(vals, dtype=float)
            agg[key] = float(np.mean(arr))
        print_results_table(method_name, agg)

    # Run one final seed for regime breakdown display
    print(f"\n\n{'='*65}")
    print("REGIME BREAKDOWN (seed=0)")
    print(f"{'='*65}")
    final_results = run_single_seed(seed=0, config=config)
    for method_name, res in final_results.items():
        print_results_table(method_name, res["metrics"], regime_metrics=res["regime_metrics"])

if __name__ == '__main__':
    run_experiment()