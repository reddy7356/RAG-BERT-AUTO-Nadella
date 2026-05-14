"""
Evaluation metrics: recall@K, precision@K, MRR, latency statistics,
and load-test simulation.
"""

import time
import numpy as np
from config import Config


class RecallEvaluator:
    """
    Computes recall@K for a vector index against ICD-9-code ground truth.

    Relevance definition: a retrieved note is relevant to a query note if
    they share at least one ICD-9 code (comorbidity overlap).

    _get_embedding requires the caller to supply an explicit embedding lookup
    dict (note_id -> embedding vector) via set_embedding_lookup() before
    calling evaluate().  This eliminates the silent-wrong-result fallback
    that previously occurred when test note_ids were absent from the index.
    """

    def __init__(self):
        self.cfg = Config()
        # Embedding lookup: note_id -> np.ndarray.  Must be set before
        # evaluate() is called via set_embedding_lookup().
        self._embedding_lookup: dict = {}

    def set_embedding_lookup(self, note_ids: list,
                              embeddings: np.ndarray) -> None:
        """
        Register a mapping from note_id to embedding vector.

        Parameters
        ----------
        note_ids   : list of str, length N
        embeddings : np.ndarray of shape (N, dim)
        """
        self._embedding_lookup = {
            nid: embeddings[i] for i, nid in enumerate(note_ids)
        }

    def _relevant_set(self, query_note: dict, train_notes: list,
                       train_labels: dict) -> set:
        """Return set of note_ids in train that share >= 1 ICD-9 code with query."""
        query_codes = set(query_note["icd9_codes"])
        relevant = set()
        for tn in train_notes:
            if query_codes & set(train_labels.get(tn["note_id"], [])):
                relevant.add(tn["note_id"])
        return relevant

    def evaluate(self, index, test_notes: list, train_notes: list,
                 train_labels: dict, k_values: list = None) -> dict:
        """
        Run retrieval for all test queries, compute recall@K and latency.

        Returns dict with recall@K for each K, plus latency percentiles.

        k_values is resolved to a concrete list before any use — it is
        never left unbound regardless of whether the caller passes None
        or an explicit list.
        """
        # Resolve k_values unconditionally at the very top of the function.
        resolved_k_values = None
        if k_values is None:
            resolved_k_values = list(self.cfg.RECALL_K_VALUES)
        else:
            resolved_k_values = list(k_values)

        max_k = max(resolved_k_values)
        recall_scores = {k: [] for k in resolved_k_values}
        latencies_ms = []

        for qnote in test_notes:
            q_emb = self._get_embedding(qnote)
            if q_emb is None:
                continue

            relevant = self._relevant_set(qnote, train_notes, train_labels)
            if not relevant:
                continue

            t0 = time.perf_counter()
            results = index.search(q_emb, k=max_k)
            latency = (time.perf_counter() - t0) * 1000
            latencies_ms.append(latency)

            retrieved_ids = [nid for nid, _ in results]
            for k in resolved_k_values:
                top_k_ids = set(retrieved_ids[:k])
                hit = len(top_k_ids & relevant)
                recall_scores[k].append(hit / len(relevant))

        metrics = {}
        for k in resolved_k_values:
            scores = recall_scores[k]
            metrics[f"recall_at_{k}"] = float(np.mean(scores)) if scores else 0.0

        if latencies_ms:
            metrics["latency_mean_ms"] = float(np.mean(latencies_ms))
            metrics["latency_p50_ms"] = float(np.percentile(latencies_ms, 50))
            metrics["latency_p95_ms"] = float(np.percentile(latencies_ms, 95))
            metrics["latency_p99_ms"] = float(np.percentile(latencies_ms, 99))
        else:
            metrics["latency_mean_ms"] = 0.0
            metrics["latency_p95_ms"] = 0.0
            metrics["latency_p99_ms"] = 0.0
            metrics["latency_p50_ms"] = 0.0

        return metrics

    def _get_embedding(self, note: dict) -> np.ndarray:
        """
        Retrieve the stored embedding for a note from the lookup dict.

        Returns None if the note_id is not present so the caller can skip
        the query rather than silently using a wrong embedding.
        """
        return self._embedding_lookup.get(note["note_id"], None)


class MRREvaluator:
    """
    Mean Reciprocal Rank evaluator.

    Like RecallEvaluator, requires set_embedding_lookup() to be called
    before evaluate() so that test embeddings are looked up correctly.
    """

    def __init__(self):
        self._embedding_lookup: dict = {}

    def set_embedding_lookup(self, note_ids: list,
                              embeddings: np.ndarray) -> None:
        """Register note_id -> embedding mapping for query lookup."""
        self._embedding_lookup = {
            nid: embeddings[i] for i, nid in enumerate(note_ids)
        }

    def evaluate(self, index, test_notes: list, train_notes: list,
                 train_labels: dict) -> float:
        rr_scores = []
        for qnote in test_notes:
            q_emb = self._get_embedding(qnote)
            if q_emb is None:
                continue
            relevant = self._relevant_set(qnote, train_notes, train_labels)
            if not relevant:
                continue
            results = index.search(q_emb, k=10)
            rr = 0.0
            for rank, (nid, _) in enumerate(results, start=1):
                if nid in relevant:
                    rr = 1.0 / rank
                    break
            rr_scores.append(rr)
        return float(np.mean(rr_scores)) if rr_scores else 0.0

    def _relevant_set(self, query_note, train_notes, train_labels):
        query_codes = set(query_note["icd9_codes"])
        return {tn["note_id"] for tn in train_notes
                if query_codes & set(train_labels.get(tn["note_id"], []))}

    def _get_embedding(self, note: dict):
        """
        Return embedding for note from lookup dict, or None if not found.
        None causes the caller to skip the query rather than use wrong data.
        """
        return self._embedding_lookup.get(note["note_id"], None)


class LatencySimulator:
    """
    Simulates concurrent load by running repeated queries and measuring
    realistic latency distributions under concurrency pressure.

    Uses numpy to model queuing delay (M/M/1 queue approximation).
    """

    def __init__(self, n_users: int = 50, duration_s: int = 60, seed: int = 42):
        self.n_users = n_users
        self.duration_s = duration_s
        self.rng = np.random.default_rng(seed)

    def simulate(self, index, sample_queries: np.ndarray,
                 k: int = 10) -> dict:
        """
        Run simulated concurrent load test.
        Models inter-arrival times as Poisson, service time as measured.
        """
        # Measure base service time per query
        n_warmup = min(10, len(sample_queries))
        service_times = []
        for i in range(n_warmup):
            t0 = time.perf_counter()
            index.search(sample_queries[i], k=k)
            service_times.append((time.perf_counter() - t0) * 1000)

        mean_service_ms = float(np.mean(service_times))
        # Arrival rate: n_users queries per second total
        arrival_rate = self.n_users / 1000.0  # queries per ms

        # M/M/1 queue: rho = lambda / mu
        mu = 1.0 / mean_service_ms  # service rate per ms
        rho = arrival_rate / mu
        rho = min(rho, 0.95)  # cap utilisation

        # Simulate n_requests requests
        n_requests = int(self.n_users * self.duration_s)
        inter_arrivals = self.rng.exponential(1.0 / arrival_rate, n_requests)
        arrival_times = np.cumsum(inter_arrivals)

        # Service times with variability
        svc = self.rng.exponential(mean_service_ms, n_requests)

        # Simple queuing simulation
        finish_times = np.zeros(n_requests)
        server_free_at = 0.0
        for i in range(n_requests):
            start = max(arrival_times[i], server_free_at)
            finish_times[i] = start + svc[i]
            server_free_at = finish_times[i]

        response_times = finish_times - arrival_times
        # Clip negative (shouldn't occur)
        response_times = np.maximum(response_times, svc)

        return {
            "load_mean_ms": float(np.mean(response_times)),
            "load_p50_ms": float(np.percentile(response_times, 50)),
            "load_p95_ms": float(np.percentile(response_times, 95)),
            "load_p99_ms": float(np.percentile(response_times, 99)),
            "throughput_qps": float(n_requests / (arrival_times[-1] / 1000.0)),
            "utilisation": float(rho),
            "n_requests_simulated": n_requests,
        }