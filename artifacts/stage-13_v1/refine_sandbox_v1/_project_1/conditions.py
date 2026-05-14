"""
All experimental conditions from the experiment plan.

Conditions:
  - BM25_sparse_retrieval_no_temporal_scoring  (baseline_1)
  - DenseRetrievalRAGClassifier                 (baseline_2)
  - RecallOptimizedAsymmetricSafetyRAG          (method_1)
  - TemporalProvenanceDecayRAG                  (method_2)

Primary metric: omission_commission_ratio = FN/FP (minimize → fewer missed dangers)
"""

import math
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

from experiment_config import Config
from tfidf_engine import TFIDFVectorizer, BM25Engine
from corpus_builder import ALL_COMORBIDITIES, HIGH_STAKES, REFERENCE_DATE

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _safe_div(num: float, denom: float, default: float = 0.0) -> float:
    return num / denom if denom != 0 else default

def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute binary classification metrics including primary metric."""
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    # Primary metric: omission:commission ratio = FN/FP (minimize)
    omission_commission_ratio = _safe_div(float(fn), float(fp), default=float(fn) * 10.0 + 1.0)
    commission_omission_ratio = _safe_div(float(fp), float(fn), default=0.0)
    return {
        "tp": float(tp), "fp": float(fp), "tn": float(tn), "fn": float(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "omission_commission_ratio": omission_commission_ratio,
        "commission_omission_ratio": commission_omission_ratio,
        "n": float(len(y_true)),
    }

# ---------------------------------------------------------------------------
# Baseline 1: BM25SparseRetrievalClassifier
# ---------------------------------------------------------------------------

class BM25SparseRetrievalClassifier:
    """
    BM25_sparse_retrieval_no_temporal_scoring (baseline_1)
    Pure lexical retrieval + keyword-based comorbidity detection.
    No temporal scoring, no dense retrieval.
    """
    CONDITION_NAME = "BM25_sparse_retrieval_no_temporal_scoring"

    def __init__(self, config: Config):
        self.config = config
        self.corpus: List[Dict] = []
        self.bm25: Optional[BM25Engine] = None

    def index_corpus(self, corpus: List[Dict]):
        self.corpus = corpus
        texts = [d["text"] for d in corpus]
        self.bm25 = BM25Engine(texts, k1=self.config.bm25_k1, b=self.config.bm25_b)

    def _keyword_score(self, retrieved_texts: List[str], category: str) -> float:
        """Score based on keyword presence in retrieved passages."""
        if not retrieved_texts:
            return 0.0
        keywords = ALL_COMORBIDITIES.get(category, [])
        if not keywords:
            return 0.0
        combined = " ".join(retrieved_texts).lower()
        hits = sum(1 for kw in keywords if kw.lower() in combined)
        return hits / len(keywords)

    def predict(self, query: Dict, seed: int = 0) -> int:
        """Predict comorbidity presence (1) or absence (0)."""
        query_text = query["text"]
        category = query["category"]
        top_k_indices = self.bm25.score(query_text, self.config.bm25_top_k)
        retrieved = [self.corpus[i]["text"] for i, _ in top_k_indices]
        score = self._keyword_score(retrieved, category)
        # Fixed threshold
        threshold = 0.15
        return 1 if score >= threshold else 0

# ---------------------------------------------------------------------------
# Baseline 2: DenseRetrievalRAGClassifier
# ---------------------------------------------------------------------------

class DenseRetrievalRAGClassifier:
    """
    DenseRetrievalRAGClassifier (baseline_2)
    Dense TF-IDF cosine retrieval with fixed threshold 0.70.
    No temporal weighting.
    """
    CONDITION_NAME = "DenseRetrievalRAGClassifier"

    def __init__(self, config: Config):
        self.config = config
        self.corpus: List[Dict] = []
        self.vectorizer = TFIDFVectorizer()
        self.corpus_embeddings: Optional[np.ndarray] = None

    def index_corpus(self, corpus: List[Dict]):
        self.corpus = corpus
        texts = [d["text"] for d in corpus]
        self.corpus_embeddings = self.vectorizer.fit_transform(texts)

    def _retrieve(self, query_text: str, top_k: int, threshold: float) -> List[Dict]:
        q_emb = self.vectorizer.transform([query_text])
        scores = (self.corpus_embeddings @ q_emb.T).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_indices:
            if float(scores[i]) >= threshold:
                results.append(self.corpus[i])
        # Fallback: return top-1 if nothing exceeds threshold
        if not results:
            results = [self.corpus[int(top_indices[0])]]
        return results

    def _keyword_score(self, retrieved: List[Dict], category: str) -> float:
        keywords = ALL_COMORBIDITIES.get(category, [])
        if not keywords:
            return 0.0
        combined = " ".join(d["text"] for d in retrieved).lower()
        hits = sum(1 for kw in keywords if kw.lower() in combined)
        return hits / len(keywords)

    def predict(self, query: Dict, seed: int = 0) -> int:
        query_text = query["text"]
        category = query["category"]
        retrieved = self._retrieve(query_text, self.config.dense_top_k,
                                   self.config.dense_cosine_threshold)
        score = self._keyword_score(retrieved, category)
        threshold = 0.15
        return 1 if score >= threshold else 0

# ---------------------------------------------------------------------------
# Method 1: RecallOptimizedAsymmetricSafetyRAG
# ---------------------------------------------------------------------------

class RecallOptimizedAsymmetricSafetyRAG:
    """
    RecallOptimizedAsymmetricSafetyRAG (method_1)
    Lowers cosine threshold for high-stakes queries to maximize recall.
    Uses asymmetric decision threshold to reduce false negatives.
    """
    CONDITION_NAME = "RecallOptimizedAsymmetricSafetyRAG"

    def __init__(self, config: Config):
        self.config = config
        self.corpus: List[Dict] = []
        self.vectorizer = TFIDFVectorizer()
        self.corpus_embeddings: Optional[np.ndarray] = None

    def index_corpus(self, corpus: List[Dict]):
        self.corpus = corpus
        texts = [d["text"] for d in corpus]
        self.corpus_embeddings = self.vectorizer.fit_transform(texts)

    def _get_threshold(self, stakes: str) -> float:
        base = self.config.recall_cosine_threshold_base
        if stakes == "high":
            return max(0.0, base - self.config.recall_high_stakes_reduction)
        return base

    def _retrieve(self, query_text: str, stakes: str) -> List[Dict]:
        threshold = self._get_threshold(stakes)
        top_k = self.config.recall_top_k_max
        q_emb = self.vectorizer.transform([query_text])
        scores = (self.corpus_embeddings @ q_emb.T).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_indices:
            if float(scores[i]) >= threshold:
                results.append(self.corpus[i])
        if not results:
            results = [self.corpus[int(top_indices[0])]]
        return results

    def _keyword_score(self, retrieved: List[Dict], category: str) -> float:
        keywords = ALL_COMORBIDITIES.get(category, [])
        if not keywords:
            return 0.0
        combined = " ".join(d["text"] for d in retrieved).lower()
        hits = sum(1 for kw in keywords if kw.lower() in combined)
        return hits / len(keywords)

    def predict(self, query: Dict, seed: int = 0) -> int:
        query_text = query["text"]
        category = query["category"]
        stakes = query["stakes"]
        retrieved = self._retrieve(query_text, stakes)
        score = self._keyword_score(retrieved, category)
        # Asymmetric threshold: lower for high-stakes to maximize recall
        threshold = self.config.recall_decision_threshold if stakes == "high" else 0.20
        return 1 if score >= threshold else 0

# ---------------------------------------------------------------------------
# Method 2: TemporalProvenanceDecayRAG
# ---------------------------------------------------------------------------

class TemporalProvenanceDecayRAG:
    """
    TemporalProvenanceDecayRAG (method_2)
    Combines cosine similarity with temporal recency decay.
    Recent documents get higher combined scores.
    """
    CONDITION_NAME = "TemporalProvenanceDecayRAG"

    def __init__(self, config: Config):
        self.config = config
        self.corpus: List[Dict] = []
        self.vectorizer = TFIDFVectorizer()
        self.corpus_embeddings: Optional[np.ndarray] = None
        self._recency_cache: Optional[np.ndarray] = None

    def index_corpus(self, corpus: List[Dict]):
        self.corpus = corpus
        texts = [d["text"] for d in corpus]
        self.corpus_embeddings = self.vectorizer.fit_transform(texts)
        self._recency_cache = self._compute_recency_scores()

    def _recency_score(self, doc_date_str: str) -> float:
        try:
            doc_date = datetime.strptime(doc_date_str, "%Y-%m-%d")
            age_days = max(0.0, (REFERENCE_DATE - doc_date).days)
            halflife = self.config.temporal_decay_halflife_days
            return float(math.exp(-math.log(2) * age_days / halflife))
        except (ValueError, TypeError):
            return 0.5

    def _compute_recency_scores(self) -> np.ndarray:
        return np.array([
            self._recency_score(d.get("doc_date", "2024-01-01"))
            for d in self.corpus
        ], dtype=np.float32)

    def _retrieve(self, query_text: str, query_recency: str) -> List[Dict]:
        q_emb = self.vectorizer.transform([query_text])
        cosine_scores = (self.corpus_embeddings @ q_emb.T).flatten()
        recency_scores = self._recency_cache

        # For stale queries, invert recency (prefer older documents)
        if query_recency == "stale":
            adjusted_recency = 1.0 - recency_scores
        else:
            adjusted_recency = recency_scores

        combined = (
            self.config.temporal_cosine_weight * cosine_scores
            + self.config.temporal_recency_weight * adjusted_recency
        )
        top_k = self.config.temporal_top_k
        top_indices = np.argsort(combined)[::-1][:top_k]
        results = []
        for i in top_indices:
            if float(combined[i]) >= self.config.temporal_combined_threshold:
                results.append(self.corpus[i])
        if not results:
            results = [self.corpus[int(top_indices[0])]]
        return results

    def _keyword_score(self, retrieved: List[Dict], category: str) -> float:
        keywords = ALL_COMORBIDITIES.get(category, [])
        if not keywords:
            return 0.0
        combined = " ".join(d["text"] for d in retrieved).lower()
        hits = sum(1 for kw in keywords if kw.lower() in combined)
        return hits / len(keywords)

    def predict(self, query: Dict, seed: int = 0) -> int:
        query_text = query["text"]
        category = query["category"]
        recency = query.get("recency", "recent")
        retrieved = self._retrieve(query_text, recency)
        score = self._keyword_score(retrieved, category)
        threshold = 0.15
        return 1 if score >= threshold else 0