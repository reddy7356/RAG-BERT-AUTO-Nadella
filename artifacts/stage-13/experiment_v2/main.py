Looking at the error, the issue is clear: `main.py` calls `run_experiment()` in the `if __name__ == '__main__':` block, but `run_experiment` is never defined. I need to implement the full experiment logic in `main.py`.

```python
"""Centralized configuration and experiment runner."""
import math
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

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
    recall_chunk_size = 512
    recall_chunk_overlap = 64
    temporal_combined_threshold = 0.50
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_top_k = 5
    temporal_chunk_size = 256
    temporal_chunk_overlap = 32
    high_stakes_categories = ["malignant_hyperthermia", "anticoagulation", "renal_impairment", "cardiac_disease"]
    low_stakes_categories = ["mild_allergy", "resolved_infection", "musculoskeletal", "other_low_stakes"]
    num_synthetic_queries = 120
    classification_threshold = 0.50
    recent_window_days = 180
    stale_threshold_days = 730

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    return text.lower().split()

# ---------------------------------------------------------------------------
# TF-IDF Vectorizer
# ---------------------------------------------------------------------------

class TFIDFVectorizer:
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf = None
        self._fitted = False

    def fit(self, texts: List[str]):
        tokenized = [_tokenize(t) for t in texts]
        N = len(tokenized)
        df: Dict[str, int] = defaultdict(int)
        for tokens in tokenized:
            for tok in set(tokens):
                df[tok] += 1
        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        idf_vals = np.zeros(len(self.vocab), dtype=np.float32)
        for term, idx in self.vocab.items():
            idf_vals[idx] = math.log((N + 1) / (df[term] + 1)) + 1.0
        self.idf = idf_vals
        self._fitted = True

    def transform(self, texts: List[str]) -> np.ndarray:
        assert self._fitted, "Must call fit() first"
        V = len(self.vocab)
        mat = np.zeros((len(texts), V), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = _tokenize(text)
            tf: Dict[str, int] = defaultdict(int)
            for tok in tokens:
                tf[tok] += 1
            for tok, count in tf.items():
                if tok in self.vocab:
                    j = self.vocab[tok]
                    mat[i, j] = (count / max(len(tokens), 1)) * self.idf[j]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)

# ---------------------------------------------------------------------------
# BM25 Retriever
# ---------------------------------------------------------------------------

class BM25Retriever:
    def __init__(self, corpus: List[Dict], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self._build_index()

    def _build_index(self):
        self.doc_tokens = [_tokenize(d["text"]) for d in self.corpus]
        self.doc_lengths = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(np.mean(self.doc_lengths)) if len(self.doc_lengths) > 0 else 1.0
        N = len(self.corpus)
        inverted: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        df: Dict[str, int] = defaultdict(int)
        for doc_idx, tokens in enumerate(self.doc_tokens):
            tf_map: Dict[str, int] = defaultdict(int)
            for tok in tokens:
                tf_map[tok] += 1
            for tok, tf in tf_map.items():
                inverted[tok].append((doc_idx, tf))
                df[tok] += 1
        self.inverted_index = dict(inverted)
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)

    def retrieve(self, query: str, top_k: int) -> List[Tuple[Dict, float]]:
        q_tokens = _tokenize(query)
        scores: Dict[int, float] = defaultdict(float)
        for tok in q_tokens:
            if tok not in self.idf or tok not in self.inverted_index:
                continue
            idf_val = self.idf[tok]
            for doc_idx, tf in self.inverted_index[tok]:
                dl = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * ((1.0 - self.b) + self.b * dl / self.avgdl)
                scores[doc_idx] += idf_val * (tf * (self.k1 + 1.0)) / denom
        if not scores:
            return [(self.corpus[i], 0.0) for i in range(min(top_k, len(self.corpus)))]
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(self.corpus[doc_idx], float(score)) for doc_idx, score in sorted_docs[:top_k]]

# ---------------------------------------------------------------------------
# Dense Retriever
# ---------------------------------------------------------------------------

class DenseRetriever:
    def __init__(self, corpus: List[Dict], vectorizer: TFIDFVectorizer):
        self.corpus = corpus
        self.vectorizer = vectorizer
        self.embeddings = vectorizer.transform([d["text"] for d in corpus])

    def retrieve(self, query: str, top_k: int, threshold: float = 0.0) -> List[Tuple[Dict, float]]:
        q_emb = self.vectorizer.transform([query])
        scores = (self.embeddings @ q_emb.T).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.corpus[i], float(scores[i])) for i in top_idx if scores[i] >= threshold]

# ---------------------------------------------------------------------------
# Recall-Optimized Retriever (Method 1)
# ---------------------------------------------------------------------------

def _chunk_corpus(corpus: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    chunks = []
    for passage in corpus:
        tokens = passage["text"].split()
        if not tokens:
            continue
        start = 0
        chunk_idx = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_text = " ".join(tokens[start:end])
            chunks.append({
                "chunk_id": f"{passage['id']}_chunk{chunk_idx}",
                "passage_id": passage["id"],
                "text": chunk_text,
                "simulated_doc_date": passage.get("simulated_doc_date", "2024-01-01"),
                "comorbidity_category": passage.get("comorbidity_category", "other_low_stakes"),
                "stakes_level": passage.get("stakes_level", "low"),
                "temporal_regime": passage.get("temporal_regime", "recent"),
            })
            if end == len(tokens):
                break
            start += max(1, chunk_size - overlap)
            chunk_idx += 1
    return chunks

class RecallOptimizedRetriever:
    def __init__(self, corpus: List[Dict], config: Config, vectorizer: TFIDFVectorizer):
        self.config = config
        self.chunks = _chunk_corpus(corpus, config.recall_chunk_size, config.recall_chunk_overlap)
        self.vectorizer = vectorizer
        self.chunk_embeddings = vectorizer.transform([c["text"] for c in self.chunks])

    def _get_threshold(self, stakes_level: str) -> float:
        base = self.config.recall_cosine_threshold_base
        if stakes_level == "high":
            return max(0.0, base - self.config.recall_high_stakes_reduction)
        return base

    def retrieve(self, query: str, stakes_level: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        effective_top_k = top_k if top_k is not None else self.config.recall_top_k_max
        threshold = self._get_threshold(stakes_level)
        q_emb = self.vectorizer.transform([query])
        scores = (self.chunk_embeddings @ q_emb.T).flatten()
        top_indices = np.argsort(scores)[::-1][:effective_top_k]
        results = []
        for i in top_indices:
            score = float(scores[i])
            if score >= threshold:
                results.append((self.chunks[i], score))
        return results

# ---------------------------------------------------------------------------
# Temporal Decay Retriever (Method 2)
# ---------------------------------------------------------------------------

class TemporalDecayRetriever:
    def __init__(self, corpus: List[Dict], config: Config, vectorizer: TFIDFVectorizer):
        self.config = config
        self.chunks = _chunk_corpus(corpus, config.temporal_chunk_size, config.temporal_chunk_overlap)
        self.vectorizer = vectorizer
        self.chunk_embeddings = vectorizer.transform([c["text"] for c in self.chunks])
        self._cached_ref = None
        self._cached_recency = None

    def _recency_score(self, doc_date_str: str, ref_str: str) -> float:
        try:
            from datetime import datetime as dt
            doc_date = dt.strptime(doc_date_str, "%Y-%m-%d")
            ref_date = dt.strptime(ref_str, "%Y-%m-%d")
            age_days = max(0.0, (ref_date - doc_date).days)
            halflife = self.config.temporal_decay_halflife_days
            return float(math.exp(-math.log(2) * age_days / halflife))
        except Exception:
            return 0.5

    def _get_recency_scores(self, reference_date: str) -> np.ndarray:
        if self._cached_ref == reference_date and self._cached_recency is not None:
            return self._cached_recency
        scores = np.array([
            self._recency_score(c.get("simulated_doc_date", "2024-01-01"), reference_date)
            for c in self.chunks
        ], dtype=np.float32)
        self._cached_ref = reference_date
        self._cached_recency = scores
        return scores

    def retrieve(self, query: str, reference_date: str = "2024-01-01", top_k: int = None) -> List[Tuple[Dict, float]]:
        effective_top_k = top_k if top_k is not None else self.config.temporal_top_k
        q_emb = self.vectorizer.transform([query])
        cosine = (self.chunk_embeddings @ q_emb.T).flatten()
        recency = self._get_recency_scores(reference_date)
        combined = self.config.temporal_cosine_weight * cosine + self.config.temporal_recency_weight * recency
        top_indices = np.argsort(combined)[::-1][:effective_top_k]
        results = []
        for i in top_indices:
            score = float(combined[i])
            if score >= self.config.temporal_combined_threshold:
                results.append((self.chunks[i], score))
        return results

    def retrieve_with_recency(self, query: str, reference_date: str = "2024-01-01", top_k: int = None) -> Tuple[List[Tuple[Dict, float]], float]:
        effective_top_k = top_k if top_k is not None else self.config.temporal_top_k
        q_emb = self.vectorizer.transform([query])
        cosine = (self.chunk_embeddings @ q_emb.T).flatten()
        recency = self._get_recency_scores(reference_date)
        combined = self.config.temporal_cosine_weight * cosine + self.config.temporal_recency_weight * recency
        top_indices = np.argsort(combined)[::-1][:effective_top_k]
        results = []
        result_indices = []
        for i in top_indices:
            score = float(combined[i])
            if score >= self.config.temporal_combined_threshold:
                results.append((self.chunks[i], score))
                result_indices.append(i)
        avg_rec = float(np.mean([recency[i] for i in result_indices])) if result_indices else 0.0
        return results, avg_rec

# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

# ---------------------------------------------------------------------------
# Logistic Classifier
# ---------------------------------------------------------------------------

class LogisticClassifier:
    def __init__(self, input_dim: int, lr: float = 0.05, weight_decay: float = 0.01):
        self.input_dim = input_dim
        self.lr = lr
        self.weight_decay = weight_decay
        rng = np.random.RandomState(42)
        self.weights = rng.randn(input_dim).astype(np.float32) * 0.01
        self.bias = np.float32(0.0)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(X @ self.weights + self.bias)

    def compute_loss(self, probs: np.ndarray, labels: np.ndarray, alpha: float = 0.5) -> float:
        eps = 1e-7
        probs = np.clip(probs, eps, 1 - eps)
        bce = -(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))
        fn_mask = (labels == 1).astype(float)
        weights = 1.0 + alpha * fn_mask
        return float(np.mean(weights * bce))

    def train_step(self, X: np.ndarray, labels: np.ndarray, alpha: float = 0.5) -> float:
        probs = self.forward(X)
        loss = self.compute_loss(probs, labels, alpha)
        eps = 1e-7
        probs