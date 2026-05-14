"""
Centralized hyperparameter configuration for all experiment conditions.
"""

import torch


class Config:
    # Hardware
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_list = [0, 1, 2]
    total_time_budget_seconds = 1800

    # Dataset paths
    medqa_path = "/workspace/data/medqa"
    pubmedqa_path = "/workspace/data/pubmedqa"
    medqa_hf_name = "bigbio/med_qa"
    pubmedqa_hf_name = "pubmed_qa"
    pubmedqa_subset = "pqa_labeled"

    # Corpus / retrieval shared
    max_seq_length = 128  # reduced for speed
    top_k_passages = 5

    # BM25 (baseline_1)
    bm25_k1 = 1.5
    bm25_b = 0.75
    biobert_model = "dmis-lab/biobert-base-cased-v1.2"
    classification_lr = 2.0e-5
    bm25_top_k = 5

    # Dense RAG (baseline_2)
    dense_encoder_model = "sentence-transformers/all-MiniLM-L6-v2"
    dense_cosine_threshold = 0.70
    faiss_index_type = "IndexFlatIP"
    dense_top_k = 5

    # Method 1 — Recall-Optimized Asymmetric Safety RAG
    recall_chunk_size = 512
    recall_chunk_overlap = 64
    recall_cosine_threshold_base = 0.60
    recall_high_stakes_reduction = 0.05
    recall_decision_threshold = 0.40
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0
    recall_asymmetric_loss_alpha = 0.3

    # Method 2 — Temporal Provenance Decay RAG
    temporal_chunk_size = 256
    temporal_chunk_overlap = 32
    temporal_combined_threshold = 0.65
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_top_k = 5
    temporal_date_patterns = [
        r"\d{4}-\d{2}-\d{2}",
        r"(\d+)\s+(months?|years?)\s+ago",
        r"history\s+of",
        r"previously\s+diagnosed",
    ]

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
    num_synthetic_queries = 75

    # Training
    num_epochs = 2
    train_batch_size = 8
    eval_batch_size = 16
    warmup_steps = 50
    weight_decay = 0.01
    max_grad_norm = 1.0

    # Factorial regime labels
    regimes = [
        "recent_high_stakes",
        "recent_low_stakes",
        "stale_high_stakes",
        "stale_low_stakes",
    ]
    recent_window_days = 180
    stale_threshold_days = 730