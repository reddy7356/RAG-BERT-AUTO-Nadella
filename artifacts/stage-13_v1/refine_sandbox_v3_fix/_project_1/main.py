"""
Main experiment runner for comorbidity detection RAG experiments.
"""

import numpy as np
import time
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
    print_results_table,
)

def run_experiment():
    config = Config()
    start_time = time.time()

    all_results = {}

    for seed in config.seed_list:
        print(f"\n{'='*65}")
        print(f"Running seed {seed}")
        print(f"{'='*65}")

        np.random.seed(seed)

        # Load corpus and generate queries
        corpus = load_medqa_corpus(config)
        queries = generate_synthetic_comorbidity_queries(corpus, config, seed=seed)
        train_queries, test_queries = train_test_split_queries(
            queries, test_fraction=0.3, seed=seed
        )

        # Build shared vocabulary from corpus + queries
        all_texts = [d["text"] for d in corpus]
        all_texts += [q["query_text"] for q in queries]

        shared_vectorizer = TFIDFVectorizer()
        shared_vectorizer.fit(all_texts)

        # --- Baseline 1: BM25 + Logistic Classifier ---
        bm25_retriever = BM25Retriever(corpus, k1=config.bm25_k1, b=config.bm25_b)
        feature_extractor_bm25 = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

        input_dim = feature_extractor_bm25.feature_dim
        bm25_classifier = LogisticClassifier(
            input_dim=input_dim, lr=config.classification_lr, weight_decay=config.weight_decay
        )

        # Train BM25 classifier
        for epoch in range(config.num_epochs):
            epoch_losses = []
            for q in train_queries:
                retrieved = bm25_retriever.retrieve(q["query_text"], top_k=config.bm25_top_k)
                passages = [doc for doc, _ in retrieved]
                feat = feature_extractor_bm25.extract(q["query_text"], passages)
                X = feat.reshape(1, -1)
                y = np.array([q["ground_truth_label"]], dtype=np.float32)
                loss = bm25_classifier.train_step(X, y, alpha=0.3)
                epoch_losses.append(loss)
            print(f"  [BM25] Epoch {epoch+1} loss: {np.mean(epoch_losses):.4f}")

        # Evaluate BM25
        bm25_preds, bm25_labels, bm25_regimes, bm25_stakes = [], [], [], []
        for q in test_queries:
            retrieved = bm25_retriever.retrieve(q["query_text"], top_k=config.bm25_top_k)
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_bm25.extract(q["query_text"], passages)
            prob = bm25_classifier.predict_proba(feat.reshape(1, -1))[0]
            bm25_preds.append(prob)
            bm25_labels.append(q["ground_truth_label"])
            bm25_regimes.append(q["regime"])
            bm25_stakes.append(q["stakes_level"])

        bm25_metrics = compute_binary_metrics(
            np.array(bm25_labels), np.array(bm25_preds),
            threshold=config.classification_threshold
        )
        bm25_regime_metrics = compute_regime_metrics(
            np.array(bm25_labels), np.array(bm25_preds),
            bm25_regimes, threshold=config.classification_threshold
        )
        print_results_table(f"Baseline1_BM25 (seed={seed})", bm25_metrics, bm25_regime_metrics)

        # --- Baseline 2: Dense RAG + Logistic Classifier ---
        dense_retriever = DenseRetriever(corpus, shared_vectorizer=shared_vectorizer)
        feature_extractor_dense = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

        dense_classifier = LogisticClassifier(
            input_dim=input_dim, lr=config.classification_lr, weight_decay=config.weight_decay
        )

        for epoch in range(config.num_epochs):
            epoch_losses = []
            for q in train_queries:
                retrieved = dense_retriever.retrieve(
                    q["query_text"], top_k=config.dense_top_k,
                    threshold=config.dense_cosine_threshold
                )
                passages = [doc for doc, _ in retrieved]
                feat = feature_extractor_dense.extract(q["query_text"], passages)
                X = feat.reshape(1, -1)
                y = np.array([q["ground_truth_label"]], dtype=np.float32)
                loss = dense_classifier.train_step(X, y, alpha=0.3)
                epoch_losses.append(loss)
            print(f"  [Dense] Epoch {epoch+1} loss: {np.mean(epoch_losses):.4f}")

        dense_preds, dense_labels, dense_regimes, dense_stakes = [], [], [], []
        for q in test_queries:
            retrieved = dense_retriever.retrieve(
                q["query_text"], top_k=config.dense_top_k,
                threshold=config.dense_cosine_threshold
            )
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_dense.extract(q["query_text"], passages)
            prob = dense_classifier.predict_proba(feat.reshape(1, -1))[0]
            dense_preds.append(prob)
            dense_labels.append(q["ground_truth_label"])
            dense_regimes.append(q["regime"])
            dense_stakes.append(q["stakes_level"])

        dense_metrics = compute_binary_metrics(
            np.array(dense_labels), np.array(dense_preds),
            threshold=config.classification_threshold
        )
        dense_regime_metrics = compute_regime_metrics(
            np.array(dense_labels), np.array(dense_preds),
            dense_regimes, threshold=config.classification_threshold
        )
        print_results_table(f"Baseline2_Dense (seed={seed})", dense_metrics, dense_regime_metrics)

        # --- Method 1: Recall-Optimized Asymmetric Safety RAG ---
        recall_retriever = RecallOptimizedRetriever(corpus, config, shared_vectorizer=shared_vectorizer)
        feature_extractor_recall = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)

        recall_classifier = AsymmetricSafetyClassifier(
            input_dim=input_dim,
            lr=config.classification_lr,
            weight_decay=config.weight_decay,
            fn_penalty_weight=config.recall_fn_penalty_weight,
        )

        for epoch in range(config.num_epochs):
            epoch_losses = []
            for q in train_queries:
                retrieved = recall_retriever.retrieve(
                    q["query_text"], stakes_level=q["stakes_level"],
                    top_k=config.recall_top_k_max
                )
                passages = [doc for doc, _ in retrieved]
                feat = feature_extractor_recall.extract(q["query_text"], passages)
                X = feat.reshape(1, -1)
                y = np.array([q["ground_truth_label"]], dtype=np.float32)
                loss = recall_classifier.train_step(X, y, alpha=config.recall_asymmetric_loss_alpha)
                epoch_losses.append(loss)
            print(f"  [Recall-Opt] Epoch {epoch+1} loss: {np.mean(epoch_losses):.4f}")

        recall_preds, recall_labels, recall_regimes, recall_stakes = [], [], [], []
        for q in test_queries:
            retrieved = recall_retriever.retrieve(
                q["query_text"], stakes_level=q["stakes_level"],
                top_k=config.recall_top_k_max
            )
            passages = [doc for doc, _ in retrieved]
            feat = feature_extractor_recall.extract(q["query_text"], passages)
            prob = recall_classifier.predict_proba(feat.reshape(1, -1))[0]
            recall_preds.append(prob)
            recall_labels.append(q["ground_truth_label"])
            recall_regimes.append(q["regime"])
            recall_stakes.append(q["stakes_level"])

        recall_metrics = compute_binary_metrics(
            np.array(recall_labels), np.array(recall_preds),
            threshold=config.recall_decision_threshold
        )
        recall_regime_metrics = compute_regime_metrics(
            np.array(recall_labels), np.array(recall_preds),
            recall_regimes, threshold=config.recall_decision_threshold
        )
        print_results_table(f"Method1_RecallOpt (seed={seed})", recall_metrics, recall_regime_metrics)

        # --- Method 2: Temporal Provenance Decay RAG ---
        temporal_retriever = TemporalDecayRetriever(corpus, config, shared_vectorizer=shared_vectorizer)
        feature_extractor_temporal = RAGFeatureExtractor(shared_vectorizer=shared_vectorizer)
        feature_extractor_temporal.enable_temporal_features(n_features=2)

        temporal_input_dim = feature_extractor_temporal.feature_dim
        temporal_classifier = AsymmetricSafetyClassifier(
            input_dim=temporal_input_dim,
            lr=config.classification_lr,
            weight_decay=config.weight_decay,
            fn_penalty_weight=config.recall_fn_penalty_weight,
        )

        reference_date = "2024-01-01"

        for epoch in range(config.num_epochs):
            epoch_losses = []
            for q in train_queries:
                retrieved, avg_recency = temporal_retriever.retrieve_with_recency(
                    q["query_text"], reference_date=reference_date,
                    top_k=config.temporal_top_k
                )
                passages = [doc for doc, _ in retrieved]
                temporal_feats = np.array([avg_recency, float(q["is_recent"])], dtype=np.float32)
                feat = feature_extractor_temporal.extract(
                    q["query_text"], passages, temporal_features=temporal_feats
                )
                X = feat.reshape(1, -1)
                y = np.array([q["ground_truth_label"]], dtype=np.float32)
                loss = temporal_classifier.train_step(X, y, alpha=config.recall_asymmetric_loss_alpha)
                epoch_losses.append(loss)
            print(f"  [Temporal] Epoch {epoch+1} loss: {np.mean(epoch_losses):.4f}")

        temporal_preds, temporal_labels, temporal_regimes, temporal_stakes = [], [], [], []
        for q in test_queries:
            retrieved, avg_recency = temporal_retriever.retrieve_with_recency(
                q["query_text"], reference_date=reference_date,
                top_k=config.temporal_top_k
            )
            passages = [doc for doc, _ in retrieved]
            temporal_feats = np.array([avg_recency, float(q["is_recent"])], dtype=np.float32)
            feat = feature_extractor_temporal.extract(
                q["query_text"], passages, temporal_features=temporal_feats
            )
            prob = temporal_classifier.predict_proba(feat.reshape(1, -1))[0]
            temporal_preds.append(prob)
            temporal_labels.append(q["ground_truth_label"])
            temporal_regimes.append(q["regime"])
            temporal_stakes.append(q["stakes_level"])

        temporal_metrics = compute_binary_metrics(
            np.array(temporal_labels), np.array(temporal_preds),
            threshold=config.classification_threshold
        )
        temporal_regime_metrics = compute_regime_metrics(
            np.array(temporal_labels), np.array(temporal_preds),
            temporal_regimes, threshold=config.classification_threshold
        )
        print_results_table(f"Method2_Temporal (seed={seed})", temporal_metrics, temporal_regime_metrics)

        # Store results for this seed
        all_results[seed] = {
            "bm25": bm25_metrics,
            "dense": dense_metrics,
            "recall_opt": recall_metrics,
            "temporal": temporal_metrics,
        }

        elapsed = time.time() - start_time
        print(f"\nElapsed time: {elapsed:.1f}s / {config.total_time_budget_seconds}s budget")
        if elapsed > config.total_time_budget_seconds:
            print("Time budget exceeded, stopping early.")
            break

    # Summary across seeds
    print(f"\n{'='*65}")
    print("SUMMARY ACROSS SEEDS")
    print(f"{'='*65}")
    method_names = ["bm25", "dense", "recall_opt", "temporal"]
    for method in method_names:
        seed_f1s = [all_results[s][method]["f1"] for s in all_results if method in all_results[s]]
        seed_cors = [all_results[s][method]["commission_omission_ratio"] for s in all_results if method in all_results[s]]
        if seed_f1s:
            print(f"  {method:<15s} F1: {np.mean(seed_f1s):.4f} +/- {np.std(seed_f1s):.4f} | "
                  f"C:O ratio: {np.mean(seed_cors):.3f} +/- {np.std(seed_cors):.3f}")

    return all_results

if __name__ == '__main__':
    run_experiment()