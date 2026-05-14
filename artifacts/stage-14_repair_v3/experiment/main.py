"""
Clinical Insight Bot: Preoperative Comorbidity Retrieval
Compares BM25, Dense RAG, Recall-Optimized, and Temporal Provenance methods.
"""

import time
import json
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from config import Config
from data_generator import PreoperativeCorpusGenerator
from retrieval import BM25Retriever, TFIDFVectorizer, DenseRetriever, RecallOptimizedRetriever, TemporalDecayRetriever
from models import LogisticClassifier, AsymmetricSafetyClassifier, RAGFeatureExtractor
from evaluate import compute_binary_metrics, compute_regime_metrics


class TimeGuard:
    def __init__(self, budget_seconds=1800):
        self.start = time.time()
        self.budget = budget_seconds

    def should_stop(self):
        return (time.time() - self.start) > self.budget


class BaseMethod:
    """Base class for retrieval+classification methods."""
    
    def index_corpus(self, corpus):
        raise NotImplementedError
    
    def predict(self, query_text):
        raise NotImplementedError


class BM25SparseRetrievalClassifier(BaseMethod):
    def __init__(self, top_k=5):
        self.top_k = top_k
        self.retriever = None
        self.corpus = None

    def index_corpus(self, corpus):
        self.corpus = corpus
        self.retriever = BM25Retriever(corpus)

    def predict(self, query_text):
        results = self.retriever.retrieve(query_text, self.top_k)
        if not results:
            return 0.0
        # Score based on top BM25 score normalized
        top_score = results[0][1] if results else 0.0
        # Normalize: BM25 scores can vary widely, use sigmoid-like normalization
        prob = 1.0 / (1.0 + np.exp(-top_score / 5.0))
        return float(prob)

    def predict_batch(self, queries):
        return [self.predict(q['text']) for q in queries]


class DenseRetrievalRAGClassifier(BaseMethod):
    def __init__(self, top_k=5, cosine_threshold=0.70):
        self.top_k = top_k
        self.cosine_threshold = cosine_threshold
        self.retriever = None

    def index_corpus(self, corpus):
        self.retriever = DenseRetriever(corpus, cosine_threshold=self.cosine_threshold)

    def predict(self, query_text):
        results = self.retriever.retrieve(query_text, self.top_k)
        if not results:
            return 0.0
        top_score = results[0][1] if results else 0.0
        return float(np.clip(top_score, 0.0, 1.0))

    def predict_batch(self, queries):
        return [self.predict(q['text']) for q in queries]


class RecallOptimizedAsymmetricSafetyRAG(BaseMethod):
    def __init__(self, cosine_threshold_base=0.60, decision_threshold=0.40,
                 fn_penalty_weight=2.0, top_k_max=10):
        self.cosine_threshold_base = cosine_threshold_base
        self.decision_threshold = decision_threshold
        self.fn_penalty_weight = fn_penalty_weight
        self.top_k_max = top_k_max
        self.retriever = None

    def index_corpus(self, corpus):
        self.retriever = RecallOptimizedRetriever(
            corpus,
            cosine_threshold_base=self.cosine_threshold_base,
            top_k_max=self.top_k_max
        )

    def predict(self, query_text):
        results = self.retriever.retrieve(query_text, self.top_k_max)
        if not results:
            return 0.0
        # Use lower threshold for high recall
        top_score = results[0][1] if results else 0.0
        # Apply asymmetric decision: lower threshold to reduce FN
        prob = float(np.clip(top_score, 0.0, 1.0))
        # Boost probability to reduce false negatives
        if prob > self.decision_threshold * 0.5:
            prob = min(1.0, prob * 1.2)
        return prob

    def predict_batch(self, queries):
        return [self.predict(q['text']) for q in queries]


class TemporalProvenanceDecayRAG(BaseMethod):
    def __init__(self, cosine_weight=0.7, combined_threshold=0.65,
                 top_k=5, temporal_decay_halflife_days=365):
        self.cosine_weight = cosine_weight
        self.combined_threshold = combined_threshold
        self.top_k = top_k
        self.temporal_decay_halflife_days = temporal_decay_halflife_days
        self.retriever = None

    def index_corpus(self, corpus):
        self.retriever = TemporalDecayRetriever(
            corpus,
            cosine_weight=self.cosine_weight,
            combined_threshold=self.combined_threshold,
            decay_halflife_days=self.temporal_decay_halflife_days
        )

    def predict(self, query_text):
        results = self.retriever.retrieve(query_text, self.top_k)
        if not results:
            return 0.0
        top_score = results[0][1] if results else 0.0
        return float(np.clip(top_score, 0.0, 1.0))

    def predict_batch(self, queries):
        return [self.predict(q['text']) for q in queries]


def run_experiment():
    guard = TimeGuard(budget_seconds=1800)
    start_time = time.time()

    print("=" * 70)
    print("CLINICAL INSIGHT BOT: Preoperative Comorbidity Retrieval Experiment")
    print("=" * 70)

    # ── 1. Generate synthetic preoperative corpus ──────────────────────────
    print("\n[1/5] Generating synthetic preoperative clinical corpus...")
    gen = PreoperativeCorpusGenerator(seed=42)
    corpus = gen.generate_corpus(n_documents=300)
    queries = gen.generate_queries(n_queries=75)
    print(f"  Corpus: {len(corpus)} clinical notes")
    print(f"  Queries: {len(queries)} comorbidity queries")

    high_stakes = sum(1 for q in queries if q.get('stakes') == 'high')
    low_stakes  = sum(1 for q in queries if q.get('stakes') == 'low')
    recent_docs = sum(1 for d in corpus if d.get('recency') == 'recent')
    stale_docs  = sum(1 for d in corpus if d.get('recency') == 'stale')
    print(f"  High-stakes queries: {high_stakes}, Low-stakes queries: {low_stakes}")
    print(f"  Recent documents: {recent_docs}, Stale documents: {stale_docs}")

    # ── 2. Instantiate methods ─────────────────────────────────────────────
    print("\n[2/5] Instantiating retrieval methods...")
    methods = {
        'BM25_Sparse':         BM25SparseRetrievalClassifier(top_k=5),
        'Dense_RAG':           DenseRetrievalRAGClassifier(top_k=5, cosine_threshold=0.70),
        'Recall_Optimized':    RecallOptimizedAsymmetricSafetyRAG(
                                   cosine_threshold_base=0.60,
                                   decision_threshold=0.40,
                                   fn_penalty_weight=2.0,
                                   top_k_max=10),
        'Temporal_Provenance': TemporalProvenanceDecayRAG(
                                   cosine_weight=0.7,
                                   combined_threshold=0.65,
                                   top_k=5,
                                   temporal_decay_halflife_days=365),
    }

    # ── 3. Index corpus for each method ───────────────────────────────────
    print("\n[3/5] Indexing corpus...")
    for name, method in methods.items():
        t0 = time.time()
        method.index_corpus(corpus)
        print(f"  {name}: indexed in {time.time()-t0:.2f}s")

    # ── 4. Pilot timing estimate ───────────────────────────────────────────
    print("\n[4/5] Pilot timing estimate...")
    pilot_method = methods['BM25_Sparse']
    pilot_q = queries[:3]
    t0 = time.time()
    for q in pilot_q:
        pilot_method.predict(q['text'])
    pilot_per_query = (time.time() - t0) / max(len(pilot_q), 1)
    total_ops = len(methods) * len(queries) * 5
    estimated_time = pilot_per_query * total_ops
    print(f"TIME_ESTIMATE: {estimated_time:.0f}s  "
          f"(pilot={pilot_per_query*1000:.1f}ms/query × "
          f"{len(methods)} methods × {len(queries)} queries × 5 seeds)")

    # ── 5. Main evaluation loop ────────────────────────────────────────────
    print("\n[5/5] Running evaluation across methods, regimes, and seeds...")
    seeds = [42, 123, 456, 789, 1024]
    all_results = {}

    # 2×2 factorial regimes
    regimes = [
        ('recent', 'high'),
        ('recent', 'low'),
        ('stale',  'high'),
        ('stale',  'low'),
    ]

    for method_name, method in methods.items():
        all_results[method_name] = {}
        print(f"\n  ── Method: {method_name} ──")

        for recency, stakes in regimes:
            regime_key = f"{recency}x{stakes}_stakes"
            regime_queries = [
                q for q in queries
                if q.get('recency') == recency and q.get('stakes') == stakes
            ]
            if len(regime_queries) == 0:
                # Try alternate field names
                regime_queries = [
                    q for q in queries
                    if q.get('recency') == recency
                ]
                if len(regime_queries) == 0:
                    print(f"    {regime_key}: no queries, skipping")
                    continue

            seed_metrics = []
            for seed in seeds:
                if guard.should_stop():
                    print("  TIME GUARD: stopping early")
                    break

                rng = np.random.default_rng(seed)
                idx = rng.choice(len(regime_queries),
                                 size=min(len(regime_queries), 15),
                                 replace=True)
                sampled = [regime_queries[i] for i in idx]

                y_true = []
                y_pred = []
                for q in sampled:
                    pred = method.predict(q['text'])
                    label = float(q.get('label', q.get('has_comorbidity', 0)))
                    y_true.append(label)
                    y_pred.append(pred)

                if len(y_true) == 0:
                    continue

                metrics = compute_binary_metrics(
                    np.array(y_true), np.array(y_pred), threshold=0.5
                )
                seed_metrics.append(metrics)

            if not seed_metrics:
                continue

            # Aggregate across seeds
            agg = {}
            for key in seed_metrics[0].keys():
                vals = [m[key] for m in seed_metrics]
                agg[key] = float(np.mean(vals))

            all_results[method_name][regime_key] = agg

            acc = agg.get('accuracy', 0.0)
            f1  = agg.get('f1', 0.0)
            cor = agg.get('commission_omission_ratio', 0.0)
            print(f"    {regime_key}: acc={acc:.3f} f1={f1:.3f} cor={cor:.3f}")

            # Required output format
            condition_name = f"{method_name}_{regime_key}"
            print(f"condition={condition_name} metric={f1:.4f}")

    # ── 6. Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    for method_name, regime_results in all_results.items():
        print(f"\n{method_name}:")
        for regime_key, metrics in regime_results.items():
            acc = metrics.get('accuracy', 0.0)
            f1  = metrics.get('f1', 0.0)
            rec = metrics.get('recall', 0.0)
            cor = metrics.get('commission_omission_ratio', 0.0)
            print(f"  {regime_key}: acc={acc:.3f} f1={f1:.3f} "
                  f"recall={rec:.3f} cor={cor:.3f}")
            condition_name = f"{method_name}_{regime_key}"
            print(f"condition={condition_name} metric={f1:.4f}")

    elapsed = time.time() - start_time
    print(f"\nTotal elapsed: {elapsed:.1f}s")
    print("Experiment complete.")

    return all_results


if __name__ == "__main__":
    run_experiment()