"""
Configuration for Flask RAG Server experiment.
All hyperparameters, index configs, and evaluation settings.
"""


class Config:
    # Flask server (simulation only - no actual server in experiment)
    FLASK_PORT = 5557
    FLASK_HOST = "0.0.0.0"
    GUNICORN_WORKERS = 4
    GUNICORN_TIMEOUT = 120

    # ClinicalBERT (use Bio_ClinicalBERT or fallback)
    CLINICALBERT_MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
    EMBEDDING_DIM_FULL = 768
    EMBEDDING_DIM_PCA = 256
    MAX_SEQ_LEN = 128  # Reduced for speed
    EMBEDDING_BATCH_SIZE = 16

    # pgvector simulation parameters
    PGVECTOR_TABLE = "mimic_embeddings"
    PGVECTOR_TOP_K = 10
    HNSW_M = 16
    HNSW_EF_CONSTRUCTION = 64
    HNSW_EF_SEARCH = 40
    IVFFLAT_LISTS = 20   # Scaled to dataset size
    IVFFLAT_PROBES = 5

    # Retrieval / RAG
    RECALL_K_VALUES = [5, 10]
    SIMILARITY_THRESHOLD = 0.70
    MAX_RETRIEVED_CHARS = 4000

    # Experiment conditions
    SEEDS = [0, 1, 2]
    TIME_BUDGET_SECONDS = 1800

    # Metrics
    # PRIMARY_METRIC matches the actual result dict key used in experiment.py
    # and the aggregated key is PRIMARY_METRIC + '_mean' in analysis.py.
    PRIMARY_METRIC = "semantic_recall_at_10"
    LATENCY_P95_TARGET_MS = 200.0
    UPTIME_TARGET_PCT = 99.9
    CONCURRENT_USERS = 50

    # PCA
    PCA_N_COMPONENTS = 256
    PCA_RANDOM_STATE = 42

    # Synthetic dataset parameters (no network access)
    N_TRAIN_NOTES = 500
    N_TEST_QUERIES = 100
    N_ICD9_CODES = 30

    # Index simulation parameters
    HNSW_RECALL_FACTOR = 0.92   # HNSW approximate recall
    IVFFLAT_RECALL_FACTOR = 0.88  # IVFFlat approximate recall

    # Evaluation
    LOAD_TEST_USERS = 50
    LOAD_TEST_DURATION_SECONDS = 60

    # Ablation flags
    INDEX_TYPES = ["hnsw", "ivfflat"]
    USE_PCA_OPTIONS = [False, True]


class MetricDef:
    METRIC_DEF = (
        "PRIMARY_METRIC=semantic_recall_at_10 | measures fraction of relevant "
        "MIMIC-III comorbidity cases retrieved in top-10 pgvector results "
        "averaged over all test queries, range [0,1], higher is better."
    )
    REGISTERED_CONDITIONS = [
        "HNSWFullDim: HNSW index + 768-dim ClinicalBERT embeddings (baseline)",
        "IVFFlatFullDim: IVFFlat index + 768-dim ClinicalBERT embeddings",
        "HNSWPCADim: HNSW index + PCA-256-dim ClinicalBERT embeddings",
        "IVFFlatPCADim: IVFFlat index + PCA-256-dim ClinicalBERT embeddings",
    ]