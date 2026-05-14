"""Centralized configuration."""
import math

class Config:
    seed_list = [0, 1, 2]
    top_k_passages = 5
    bm25_k1 = 1.5
    bm25_b = 0.75
    dense_cosine_threshold = 0.70
    dense_top_k = 5
    recall_cosine_threshold_base = 0.55
    recall_high_stakes_reduction = 0.10
    recall_decision_threshold = 0.35
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0
    temporal_combined_threshold = 0.50
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_top_k = 5
    high_stakes_categories = ["malignant_hyperthermia","anticoagulation","renal_impairment","cardiac_disease"]
    low_stakes_categories = ["mild_allergy","resolved_infection","musculoskeletal","other_low_stakes"]
    num_synthetic_queries = 120
    classification_threshold = 0.50
    recent_window_days = 180
    stale_threshold_days = 730


if __name__ == '__main__':
    run_experiment()