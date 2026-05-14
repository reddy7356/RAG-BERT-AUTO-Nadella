"""Centralized hyperparameter configuration."""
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


if __name__ == '__main__':
    run_experiment()