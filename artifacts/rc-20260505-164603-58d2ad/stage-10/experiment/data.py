"""
Synthetic MIMIC-III-style data generation, embedding extraction (via random
projection standing in for ClinicalBERT), PCA reduction, and dataset
preparation for the RAG retrieval experiment.
"""

import numpy as np
from experiment_config import Config

class MIMICNoteLoader:
    """
    Generates synthetic MIMIC-III-style clinical notes with ICD-9 labels.
    In a real deployment this would load from disk JSONL; here we generate
    reproducible synthetic data so the experiment runs without network access.
    """

    def __init__(self, seed: int = 42):
        self.config = Config()
        self.rng = np.random.default_rng(seed)
        self.notes = []
        self.icd9_labels = {}

    # ------------------------------------------------------------------
    # Synthetic text templates
    # ------------------------------------------------------------------
    _TEMPLATES = [
        "Patient presents with {cond1} and {cond2}. History of {cond3}.",
        "Admitted for {cond1}. Secondary diagnosis {cond2}. Prior {cond3}.",
        "Chronic {cond1} managed alongside {cond2}. Noted {cond3} on exam.",
        "Chief complaint {cond1}. Comorbidities include {cond2} and {cond3}.",
        "Follow-up for {cond1}. Labs consistent with {cond2}. Rule out {cond3}.",
    ]
    _CONDITIONS = [
        "hypertension", "diabetes mellitus", "congestive heart failure",
        "chronic kidney disease", "atrial fibrillation", "COPD",
        "pneumonia", "sepsis", "acute MI", "stroke", "anemia",
        "obesity", "hyperlipidemia", "liver cirrhosis", "asthma",
        "deep vein thrombosis", "pulmonary embolism", "urinary tract infection",
        "gastrointestinal bleeding", "acute renal failure",
    ]

    def _make_note_text(self) -> str:
        conds = self.rng.choice(self._CONDITIONS, size=3, replace=False)
        template = self._TEMPLATES[int(self.rng.integers(len(self._TEMPLATES)))]
        return template.format(cond1=conds[0], cond2=conds[1], cond3=conds[2])

    def load_notes(self, n: int) -> list:
        """Generate n synthetic clinical notes."""
        icd9_pool = [f"4{i:02d}.{j}" for i in range(self.config.N_ICD9_CODES)
                     for j in range(3)][:self.config.N_ICD9_CODES]

        self.notes = []
        for note_idx in range(n):
            note_id = f"note_{note_idx:05d}"
            hadm_id = f"hadm_{note_idx // 3:05d}"
            text = self._make_note_text()
            n_codes = int(self.rng.integers(1, 6))
            codes = list(self.rng.choice(icd9_pool, size=n_codes, replace=False))
            record = {
                "note_id": note_id,
                "hadm_id": hadm_id,
                "text": text,
                "icd9_codes": codes,
            }
            self.notes.append(record)
            self.icd9_labels[note_id] = codes

        return self.notes

    def get_icd9_labels(self) -> dict:
        return self.icd9_labels

class EmbeddingExtractor:
    """
    Produces deterministic pseudo-ClinicalBERT embeddings via a fixed random
    projection of TF-IDF-style bag-of-words features.  This gives real
    geometric structure (notes sharing vocabulary cluster together) without
    requiring network access or GPU.
    """

    # Shared vocabulary across all instances so projections are consistent.
    _CONDITIONS_LIST = [
        "hypertension", "diabetes mellitus", "congestive heart failure",
        "chronic kidney disease", "atrial fibrillation", "COPD",
        "pneumonia", "sepsis", "acute MI", "stroke", "anemia",
        "obesity", "hyperlipidemia", "liver cirrhosis", "asthma",
        "deep vein thrombosis", "pulmonary embolism", "urinary tract infection",
        "gastrointestinal bleeding", "acute renal failure",
    ]
    _EXTRA_WORDS = [
        "patient", "presents", "history", "admitted", "chronic",
        "managed", "noted", "exam", "chief", "complaint",
        "comorbidities", "include", "follow", "labs", "consistent",
        "rule", "out", "secondary", "diagnosis", "prior", "and",
        "for", "with", "of", "on",
    ]
    _ALL_WORDS = _CONDITIONS_LIST + _EXTRA_WORDS
    _VOCAB = {w: i for i, w in enumerate(_ALL_WORDS)}
    _VOCAB_SIZE = len(_VOCAB)

    def __init__(self, dim: int = 768, seed: int = 42):
        self.dim = dim
        self.seed = seed
        rng = np.random.default_rng(seed)
        vocab_size = self._VOCAB_SIZE
        projection = rng.standard_normal((vocab_size, dim)).astype(np.float32)
        norms = np.linalg.norm(projection, axis=0, keepdims=True) + 1e-8
        self._projection = projection / norms

    def _text_to_bow(self, text: str) -> np.ndarray:
        vec = np.zeros(self._VOCAB_SIZE, dtype=np.float32)
        for token in text.lower().split():
            token = token.strip(".,;:")
            if token in self._VOCAB:
                vec[self._VOCAB[token]] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def embed_texts(self, texts: list) -> np.ndarray:
        """Return (N, dim) float32 embedding matrix."""
        bows = np.stack([self._text_to_bow(t) for t in texts], axis=0)
        embeddings = bows @ self._projection   # (N, dim)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        embeddings = embeddings / norms
        return embeddings.astype(np.float32)

class PCAReducer:
    """
    Incremental PCA implemented from scratch with numpy SVD.
    Fits on training embeddings, transforms train and test sets.
    """

    def __init__(self, n_components: int = 256, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.components_ = None   # (n_components, original_dim)
        self.mean_ = None

    def fit(self, X: np.ndarray) -> "PCAReducer":
        """Fit PCA on X (N, D)."""
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        self.components_ = Vt[: self.n_components]  # (n_components, D)
        self.explained_variance_ = (S[: self.n_components] ** 2) / (len(X) - 1)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_centered = X - self.mean_
        reduced = X_centered @ self.components_.T  # (N, n_components)
        norms = np.linalg.norm(reduced, axis=1, keepdims=True) + 1e-8
        return (reduced / norms).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)

class DatasetBuilder:
    """
    Orchestrates note loading, embedding extraction, optional PCA,
    and train/test split preparation.
    """

    def __init__(self, seed: int = 42):
        self.config = Config()
        self.seed = seed
        self.loader = MIMICNoteLoader(seed=seed)
        self.extractor = EmbeddingExtractor(
            dim=self.config.EMBEDDING_DIM_FULL, seed=seed
        )
        self.pca = PCAReducer(
            n_components=self.config.PCA_N_COMPONENTS,
            random_state=self.config.PCA_RANDOM_STATE,
        )

    def build(self, use_pca: bool = False):
        """
        Returns dict with keys:
          train_embeddings, test_embeddings,
          train_notes, test_notes,
          train_labels, test_labels,
          embedding_dim
        """
        n_total = self.config.N_TRAIN_NOTES + self.config.N_TEST_QUERIES
        notes = self.loader.load_notes(n_total)
        icd9_labels = self.loader.get_icd9_labels()

        texts = [n["text"] for n in notes]
        embeddings = self.extractor.embed_texts(texts)  # (N, 768)

        train_emb = embeddings[: self.config.N_TRAIN_NOTES]
        test_emb = embeddings[self.config.N_TRAIN_NOTES :]
        train_notes = notes[: self.config.N_TRAIN_NOTES]
        test_notes = notes[self.config.N_TRAIN_NOTES :]

        embedding_dim = self.config.EMBEDDING_DIM_FULL

        if use_pca:
            train_emb = self.pca.fit_transform(train_emb)
            test_emb = self.pca.transform(test_emb)
            embedding_dim = self.config.EMBEDDING_DIM_PCA

        train_labels = {n["note_id"]: icd9_labels[n["note_id"]] for n in train_notes}
        test_labels = {n["note_id"]: icd9_labels[n["note_id"]] for n in test_notes}

        return {
            "train_embeddings": train_emb,
            "test_embeddings": test_emb,
            "train_notes": train_notes,
            "test_notes": test_notes,
            "train_labels": train_labels,
            "test_labels": test_labels,
            "embedding_dim": embedding_dim,
        }