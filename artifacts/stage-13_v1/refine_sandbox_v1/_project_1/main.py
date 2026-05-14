"""
Centralized hyperparameter configuration for all experiment conditions.
"""

class Config:
    # Seeds
    seed_list = [0, 1, 2]

    # Dataset / corpus
    num_synthetic_queries = 75
    num_corpus_documents = 200

    # BM25 (baseline_1)
    bm25_k1 = 1.5
    bm25_b = 0.75
    bm25_top_k = 5

    # Dense RAG (baseline_2)
    dense_cosine_threshold = 0.70
    dense_top_k = 5

    # Method 1 — Recall-Optimized Asymmetric Safety RAG
    recall_cosine_threshold_base = 0.50
    recall_high_stakes_reduction = 0.10
    recall_decision_threshold = 0.35
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0

    # Method 2 — Temporal Provenance Decay RAG
    temporal_combined_threshold = 0.40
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
    recent_window_days = 180
    stale_threshold_days = 730


if __name__ == '__main__':
    run_experiment()