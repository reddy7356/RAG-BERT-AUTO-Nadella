"""Retrieval engines: BM25 and TF-IDF dense retrieval."""
import math
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
from datetime import datetime

def _tokenize(text: str) -> List[str]:
    return text.lower().split()

class TFIDFVectorizer:
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, texts: List[str]):
        tokenized = [_tokenize(t) for t in texts]
        N = len(tokenized)
        df: Dict[str, int] = defaultdict(int)
        for tokens in tokenized:
            for tok in set(tokens):
                df[tok] += 1
        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        idf_vals = np.zeros(len(self.vocab))
        for term, idx in self.vocab.items():
            idf_vals[idx] = math.log((N + 1) / (df[term] + 1)) + 1.0
        self.idf = idf_vals
        self._fitted = True

    def transform(self, texts: List[str]) -> np.ndarray:
        assert self._fitted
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

class DenseRetriever:
    def __init__(self, corpus: List[Dict], vectorizer: TFIDFVectorizer):
        self.corpus = corpus
        self.vectorizer = vectorizer
        self.corpus_embeddings = self.vectorizer.transform([d["text"] for d in corpus])

    def retrieve(self, query: str, top_k: int, threshold: float = 0.0) -> List[Tuple[Dict, float]]:
        q_emb = self.vectorizer.transform([query])
        scores = (self.corpus_embeddings @ q_emb.T).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_indices:
            score = float(scores[i])
            if score >= threshold:
                results.append((self.corpus[i], score))
        return results

class TemporalDecayRetriever:
    def __init__(self, corpus: List[Dict], vectorizer: TFIDFVectorizer,
                 cosine_weight: float = 0.7, recency_weight: float = 0.3,
                 decay_halflife_days: float = 365, threshold: float = 0.50,
                 top_k: int = 5):
        self.corpus = corpus
        self.vectorizer = vectorizer
        self.cosine_weight = cosine_weight
        self.recency_weight = recency_weight
        self.decay_halflife = decay_halflife_days
        self.threshold = threshold
        self.top_k = top_k
        self.corpus_embeddings = self.vectorizer.transform([d["text"] for d in corpus])
        self.reference_date = datetime(2024, 6, 1)
        self._precompute_recency()

    def _precompute_recency(self):
        scores = []
        for doc in self.corpus:
            try:
                doc_date = datetime.strptime(doc.get('date', '2024-01-01'), '%Y-%m-%d')
                age_days = max(0.0, (self.reference_date - doc_date).days)
                score = math.exp(-math.log(2) * age_days / self.decay_halflife)
            except Exception:
                score = 0.5
            scores.append(score)
        self.recency_scores = np.array(scores, dtype=np.float32)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Tuple[Dict, float]]:
        k = top_k if top_k is not None else self.top_k
        q_emb = self.vectorizer.transform([query])
        cosine_scores = (self.corpus_embeddings @ q_emb.T).flatten()
        combined = self.cosine_weight * cosine_scores + self.recency_weight * self.recency_scores
        top_indices = np.argsort(combined)[::-1][:k]
        results = []
        for i in top_indices:
            score = float(combined[i])
            if score >= self.threshold:
                results.append((self.corpus[i], score))
        return results