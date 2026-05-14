"""
Retrieval engines: BM25, Dense (TF-IDF cosine),
Recall-Optimized Asymmetric Safety RAG, and Temporal Provenance Decay RAG.

All retrievers share a single TFIDFVectorizer instance when used alongside
RAGFeatureExtractor to ensure consistent vocabulary and IDF weights.

Fixes:
- BM25Retriever: uses inverted index for O(|query_tokens| * avg_postings) retrieval
- TemporalDecayRetriever.retrieve(): returns List[Tuple[Dict, float]] only
- TemporalDecayRetriever.retrieve_with_recency(): reuses retrieve() results,
  no redundant second pass
"""

import math
import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

from config import Config
from data import chunk_corpus


# ---------------------------------------------------------------------------
# Utility: tokenizer
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    return text.lower().split()


# ---------------------------------------------------------------------------
# TF-IDF Vectorizer (shared across retrievers and feature extractor)
# ---------------------------------------------------------------------------

class TFIDFVectorizer:
    """Lightweight TF-IDF vectorizer for dense-style retrieval."""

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
# BM25 Retriever with inverted index
# ---------------------------------------------------------------------------

class BM25Retriever:
    """
    BM25 retrieval over a corpus of text passages.
    Uses an inverted index for efficient retrieval.

    Standard Okapi BM25 formula:
      score(D, Q) = sum_t idf(t) * tf(t,D) * (k1+1) / (tf(t,D) + k1*((1-b) + b*|D|/avgdl))

    Inverted index maps term -> list of (doc_idx, term_frequency) pairs,
    avoiding O(N*V) nested loops. Only documents containing at least one
    query term are scored.
    """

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

        # Build inverted index: term -> list of (doc_idx, tf)
        # Also accumulate df for IDF computation
        inverted: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        df: Dict[str, int] = defaultdict(int)

        for doc_idx, tokens in enumerate(self.doc_tokens):
            # Count term frequencies for this document
            tf_map: Dict[str, int] = defaultdict(int)
            for tok in tokens:
                tf_map[tok] += 1
            # Add to inverted index and df
            for tok, tf in tf_map.items():
                inverted[tok].append((doc_idx, tf))
                df[tok] += 1

        self.inverted_index: Dict[str, List[Tuple[int, int]]] = dict(inverted)

        # Compute IDF for all terms
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            # Standard BM25 IDF: log((N - df + 0.5) / (df + 0.5) + 1)
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)

    def retrieve(self, query: str, top_k: int) -> List[Tuple[Dict, float]]:
        """
        Retrieve top_k documents using BM25 scoring via inverted index.
        Only documents containing at least one query term are scored.
        """
        q_tokens = _tokenize(query)
        # Use dict for sparse accumulation — only touched docs get scores
        scores: Dict[int, float] = defaultdict(float)

        for tok in q_tokens:
            if tok not in self.idf:
                continue
            idf_val = self.idf[tok]
            if tok not in self.inverted_index:
                continue
            for doc_idx, tf in self.inverted_index[tok]:
                dl = self.doc_lengths[doc_idx]
                # Standard Okapi BM25 denominator: always > 0 for valid params
                denom = tf + self.k1 * ((1.0 - self.b) + self.b * dl / self.avgdl)
                scores[doc_idx] += idf_val * (tf * (self.k1 + 1.0)) / denom

        if not scores:
            # No matching terms: return top_k with zero scores
            return [(self.corpus[i], 0.0) for i in range(min(top_k, len(self.corpus)))]

        # Sort by score descending
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top = sorted_docs[:top_k]
        return [(self.corpus[doc_idx], float(score)) for doc_idx, score in top]


# ---------------------------------------------------------------------------
# Dense Retriever
# ---------------------------------------------------------------------------

class DenseRetriever:
    """
    Dense retrieval using a shared TF-IDF vectorizer.
    The vectorizer must be pre-fitted on corpus + query texts to ensure
    vocabulary consistency with the feature extractor.
    """

    def __init__(self, corpus: List[Dict], shared_vectorizer: TFIDFVectorizer):
        self.corpus = corpus
        self.vectorizer = shared_vectorizer
        corpus_texts = [d["text"] for d in corpus]
        self.corpus_embeddings = self.vectorizer.transform(corpus_texts)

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


# ---------------------------------------------------------------------------
# Method 1: Recall-Optimized Asymmetric Safety RAG
# ---------------------------------------------------------------------------

class RecallOptimizedRetriever:
    """
    Asymmetric safety RAG: lowers cosine threshold for high-stakes queries
    to maximize recall (reduce false negatives), at the cost of precision.
    Uses a shared vectorizer for vocabulary consistency.
    """

    def __init__(self, corpus: List[Dict], config: Config, shared_vectorizer: TFIDFVectorizer):
        self.config = config
        chunks = chunk_corpus(corpus, config.recall_chunk_size, config.recall_chunk_overlap)
        self.chunks = chunks
        self.vectorizer = shared_vectorizer
        chunk_texts = [c["text"] for c in chunks]
        self.chunk_embeddings = self.vectorizer.transform(chunk_texts)

    def _get_threshold(self, stakes_level: str) -> float:
        base = self.config.recall_cosine_threshold_base
        if stakes_level == "high":
            return max(0.0, base - self.config.recall_high_stakes_reduction)
        return base

    def retrieve(
        self,
        query: str,
        stakes_level: str,
        top_k: Optional[int] = None,
    ) -> List[Tuple[Dict, float]]:
        effective_top_k: int = top_k if top_k is not None else self.config.recall_top_k_max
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
# Method 2: Temporal Provenance Decay RAG
# ---------------------------------------------------------------------------

class TemporalDecayRetriever:
    """
    Temporal provenance decay RAG: combines cosine similarity with a
    recency score computed via exponential decay from document date.
    Uses a shared vectorizer for vocabulary consistency.

    retrieve() returns List[Tuple[Dict, float]] — standard retrieval interface.
    retrieve_with_recency() returns (results, avg_recency) and reuses
    the internal scores computed by retrieve() to avoid redundant computation.
    """

    def __init__(self, corpus: List[Dict], config: Config, shared_vectorizer: TFIDFVectorizer):
        self.config = config
        chunks = chunk_corpus(corpus, config.temporal_chunk_size, config.temporal_chunk_overlap)
        self.chunks = chunks
        self.vectorizer = shared_vectorizer
        chunk_texts = [c["text"] for c in chunks]
        self.chunk_embeddings = self.vectorizer.transform(chunk_texts)

        # Precompute recency scores for a fixed reference date to avoid
        # repeated date parsing. These are recomputed per-call when reference_date
        # differs, but cached for the common case.
        self._cached_reference_date: Optional[str] = None
        self._cached_recency_scores: Optional[np.ndarray] = None

    def _recency_score(self, doc_date_str: str, reference_date_str: str) -> float:
        """Exponential decay recency score in [0, 1]."""
        try:
            doc_date = datetime.strptime(doc_date_str, "%Y-%m-%d")
            ref_date = datetime.strptime(reference_date_str, "%Y-%m-%d")
            age_days = max(0.0, (ref_date - doc_date).days)
            halflife = self.config.temporal_decay_halflife_days
            return float(math.exp(-math.log(2) * age_days / halflife))
        except (ValueError, TypeError):
            return 0.5

    def _get_recency_scores(self, reference_date: str) -> np.ndarray:
        """
        Return recency scores for all chunks, using cache when reference_date
        is unchanged.
        """
        if self._cached_reference_date == reference_date and self._cached_recency_scores is not None:
            return self._cached_recency_scores
        scores = np.array([
            self._recency_score(chunk.get("simulated_doc_date", "2024-01-01"), reference_date)
            for chunk in self.chunks
        ], dtype=np.float64)
        self._cached_reference_date = reference_date
        self._cached_recency_scores = scores
        return scores

    def _compute_scores(
        self,
        query: str,
        reference_date: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute cosine_scores, recency_scores, and combined_scores for all chunks.
        Returns (cosine_scores, recency_scores, combined_scores).
        Single pass — results reused by both retrieve() and retrieve_with_recency().
        """
        q_emb = self.vectorizer.transform([query])
        cosine_scores = (self.chunk_embeddings @ q_emb.T).flatten().astype(np.float64)
        recency_scores = self._get_recency_scores(reference_date)
        combined_scores = (
            self.config.temporal_cosine_weight * cosine_scores
            + self.config.temporal_recency_weight * recency_scores
        )
        return cosine_scores, recency_scores, combined_scores

    def retrieve(
        self,
        query: str,
        reference_date: str = "2024-01-01",
        top_k: Optional[int] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Standard retrieval interface. Returns List[Tuple[Dict, float]].
        Ranks by combined (cosine + recency decay) score.
        """
        effective_top_k: int = top_k if top_k is not None else self.config.temporal_top_k
        _, _, combined_scores = self._compute_scores(query, reference_date)

        top_indices = np.argsort(combined_scores)[::-1][:effective_top_k]
        results = []
        for i in top_indices:
            score = float(combined_scores[i])
            if score >= self.config.temporal_combined_threshold:
                results.append((self.chunks[i], score))
        return results

    def retrieve_with_recency(
        self,
        query: str,
        reference_date: str = "2024-01-01",
        top_k: Optional[int] = None,
    ) -> Tuple[List[Tuple[Dict, float]], float]:
        """
        Returns (results, avg_recency_of_top_results).
        avg_recency is used as a temporal feature for the classifier.

        Reuses _compute_scores() — no redundant second pass.
        The recency average is computed over the SAME top_indices as results,
        ensuring consistency between returned documents and reported recency.
        """
        effective_top_k: int = top_k if top_k is not None else self.config.temporal_top_k
        _, recency_scores, combined_scores = self._compute_scores(query, reference_date)

        top_indices = np.argsort(combined_scores)[::-1][:effective_top_k]

        results = []
        result_indices = []
        for i in top_indices:
            score = float(combined_scores[i])
            if score >= self.config.temporal_combined_threshold:
                results.append((self.chunks[i], score))
                result_indices.append(i)

        # avg_recency computed over the SAME indices as results
        avg_rec = None
        if result_indices:
            avg_rec = float(np.mean([recency_scores[i] for i in result_indices]))
        else:
            avg_rec = 0.0

        return results, avg_rec