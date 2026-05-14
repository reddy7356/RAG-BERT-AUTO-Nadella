"""
Retrieval engine implementing multiple strategies for comorbidity extraction:
1. Keyword/BM25 sparse retrieval
2. TF-IDF dense retrieval (semantic proxy)
3. Hybrid BM25 + TF-IDF
4. Rule-based extraction (baseline)
"""

import numpy as np
from collections import defaultdict
import math
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from clinical_data import COMORBIDITY_SYNONYMS, COMORBIDITY_CATEGORIES, ICD10_CODES

class BM25Retriever:
    """BM25 sparse retrieval for comorbidity-relevant text segments."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus = []
        self.tokenized_corpus = []
        self.doc_lengths = []
        self.idf = {}
        self.avgdl = 0
        self.N = 0

    def _tokenize(self, text):
        text = text.lower()
        return re.findall(r'[a-z0-9]+', text)

    def fit(self, corpus):
        self.corpus = corpus
        self.N = len(corpus)
        tokenized_corpus = [self._tokenize(doc) for doc in corpus]
        self.tokenized_corpus = tokenized_corpus
        doc_lengths = [len(tokens) for tokens in tokenized_corpus]
        self.avgdl = float(np.mean(doc_lengths)) if doc_lengths else 1.0
        self.doc_lengths = doc_lengths
        df = defaultdict(int)
        for tokens in tokenized_corpus:
            for token in set(tokens):
                df[token] += 1
        self.idf = {}
        for term, freq in df.items():
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1)
        return self

    def score(self, query, doc_idx):
        query_tokens = self._tokenize(query)
        doc_tokens = self.tokenized_corpus[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        tf = defaultdict(int)
        for token in doc_tokens:
            tf[token] += 1
        score = 0.0
        for term in query_tokens:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            tf_val = tf.get(term, 0)
            numerator = tf_val * (self.k1 + 1)
            denominator = tf_val + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            score += idf_val * (numerator / denominator)
        return score

    def retrieve(self, query, top_k=5):
        scores = [self.score(query, i) for i in range(self.N)]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), scores[i]) for i in top_indices]

class TFIDFDenseRetriever:
    """TF-IDF based dense retrieval as a semantic search proxy."""

    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english',
            lowercase=True,
            sublinear_tf=True
        )
        self.doc_matrix = None
        self.corpus = []

    def fit(self, corpus):
        self.corpus = corpus
        self.doc_matrix = self.vectorizer.fit_transform(corpus)
        return self

    def retrieve(self, query, top_k=5):
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(int(i), float(similarities[i])) for i in top_indices]

class HybridRetriever:
    """Hybrid retrieval combining BM25 and TF-IDF scores via RRF."""

    def __init__(self, bm25_weight=0.5, tfidf_weight=0.5, rrf_k=60):
        self.bm25 = BM25Retriever()
        self.tfidf = TFIDFDenseRetriever()
        self.bm25_weight = bm25_weight
        self.tfidf_weight = tfidf_weight
        self.rrf_k = rrf_k
        self.N = 0

    def fit(self, corpus):
        self.bm25.fit(corpus)
        self.tfidf.fit(corpus)
        self.N = len(corpus)
        return self

    def retrieve(self, query, top_k=5):
        bm25_results = self.bm25.retrieve(query, top_k=self.N)
        tfidf_results = self.tfidf.retrieve(query, top_k=self.N)
        bm25_ranks = {doc_id: rank + 1 for rank, (doc_id, _) in enumerate(bm25_results)}
        tfidf_ranks = {doc_id: rank + 1 for rank, (doc_id, _) in enumerate(tfidf_results)}
        rrf_scores = {}
        for doc_id in range(self.N):
            bm25_rank = bm25_ranks.get(doc_id, self.N)
            tfidf_rank = tfidf_ranks.get(doc_id, self.N)
            rrf_scores[doc_id] = (
                self.bm25_weight / (self.rrf_k + bm25_rank) +
                self.tfidf_weight / (self.rrf_k + tfidf_rank)
            )
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]

class RuleBasedExtractor:
    """Rule-based comorbidity extractor using keyword matching."""

    def __init__(self):
        self.patterns = {}
        for comorb, synonyms in COMORBIDITY_SYNONYMS.items():
            escaped = [re.escape(s) for s in synonyms]
            pattern = r'\b(' + '|'.join(escaped) + r')\b'
            self.patterns[comorb] = re.compile(pattern, re.IGNORECASE)

    def extract(self, note_text):
        found = []
        evidence = {}
        for comorb, pattern in self.patterns.items():
            matches = pattern.findall(note_text)
            if matches:
                found.append(comorb)
                evidence[comorb] = list(set(matches))
        return found, evidence

class ComorbidityQueryBuilder:
    """Builds structured queries for each comorbidity category."""

    def __init__(self):
        self.queries = {}
        for comorb, synonyms in COMORBIDITY_SYNONYMS.items():
            icd_terms = ICD10_CODES.get(comorb, [])
            query_terms = synonyms[:5] + icd_terms[:2]
            self.queries[comorb] = " ".join(query_terms)

    def get_query(self, comorbidity):
        return self.queries.get(comorbidity, comorbidity)

    def get_all_queries(self):
        return self.queries

class ComorbidityExtractor:
    """
    Main extraction pipeline that uses retrieval + rule-based matching.
    Segments notes and retrieves relevant sections for each comorbidity.
    """

    def __init__(self, retriever_type="hybrid"):
        self.retriever_type = retriever_type
        self.rule_extractor = RuleBasedExtractor()
        self.query_builder = ComorbidityQueryBuilder()

        if retriever_type == "bm25":
            self.retriever = BM25Retriever()
        elif retriever_type == "tfidf":
            self.retriever = TFIDFDenseRetriever()
        elif retriever_type == "hybrid":
            self.retriever = HybridRetriever()
        else:
            self.retriever = None  # rule-based only

    def _segment_note(self, note_text, window_size=80):
        """Segment note into overlapping windows of tokens."""
        words = note_text.split()
        segments = []
        step = max(1, window_size // 2)
        for i in range(0, max(1, len(words) - window_size + 1), step):
            segment = " ".join(words[i:i + window_size])
            segments.append(segment)
        # Always include full note as a segment
        if note_text not in segments:
            segments.append(note_text)
        return segments

    def extract_comorbidities(self, note_text):
        """Extract comorbidities from a single patient note."""
        if self.retriever_type == "rule_based":
            found, evidence = self.rule_extractor.extract(note_text)
            return found, evidence

        segments = self._segment_note(note_text)

        # Rebuild retriever for each note
        if self.retriever_type == "bm25":
            retriever = BM25Retriever()
        elif self.retriever_type == "tfidf":
            retriever = TFIDFDenseRetriever()
        else:
            retriever = HybridRetriever()
        retriever.fit(segments)

        found = []
        evidence = {}

        for comorb in COMORBIDITY_CATEGORIES:
            query = self.query_builder.get_query(comorb)
            top_results = retriever.retrieve(query, top_k=min(3, len(segments)))
            retrieved_text = " ".join([segments[idx] for idx, _ in top_results])
            comorb_found, comorb_evidence = self.rule_extractor.extract(retrieved_text)
            if comorb in comorb_found:
                found.append(comorb)
                evidence[comorb] = comorb_evidence.get(comorb, [])

        return found, evidence

    def extract_batch(self, notes):
        results = []
        for note in notes:
            found, evidence = self.extract_comorbidities(note)
            results.append({"predicted": found, "evidence": evidence})
        return results