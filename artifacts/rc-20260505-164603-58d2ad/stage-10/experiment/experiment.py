"""
Experiment runner: iterates over all (index_type, use_pca, seed) conditions,
builds indices, evaluates recall and latency, and collects results.
"""

import time
import numpy as np
from config import Config, MetricDef
from data import DatasetBuilder
from index import build_index, ExactIndex
from metrics import RecallEvaluator, MRREvaluator, LatencySimulator


class ExperimentRunner:
    """
    Runs the full ablation grid:
      - index_type in {hnsw, ivfflat}
      - use_pca in {False, True}
      - seed in Config.SEEDS

    For each condition computes:
      - recall@5, recall@10 (vs exact ground truth)
      - latency percentiles (single-user)
      - simulated load-test latency
      - MRR
      - index build time
    """

    def __init__(self):
        self.cfg = Config()
        self.results = []

    # ------------------------------------------------------------------
    # Ground-truth recall: compare ANN results to exact results
    # ------------------------------------------------------------------
    def _compute_ann_vs_exact_recall(self, ann_index, exact_index,
                                      test_embeddings: np.ndarray,
                                      k: int) -> float:
        """
        Fraction of exact top-K neighbours that appear in ANN top-K results,
        averaged over all test queries.  This is a pure geometric recall
        independent of ICD-9 labels.
        """
        recalls = []
        for q_emb in test_embeddings:
            exact_results = exact_index.search(q_emb, k=k)
            ann_results = ann_index.search(q_emb, k=k)
            exact_ids = {nid for nid, _ in exact_results}
            ann_ids = {nid for nid, _ in ann_results}
            if exact_ids:
                recalls.append(len(exact_ids & ann_ids) / len(exact_ids))
        return float(np.mean(recalls)) if recalls else 0.0

    # ------------------------------------------------------------------
    # Single condition run
    # ------------------------------------------------------------------
    def run_condition(self, index_type: str, use_pca: bool,
                      seed: int) -> dict:
        condition_name = (
            f"{'HNSW' if index_type == 'hnsw' else 'IVFFlat'}"
            f"{'PCADim' if use_pca else 'FullDim'}"
        )
        print(f"\n  Condition: {condition_name} | seed={seed}")

        # Build dataset
        t_data = time.perf_counter()
        builder = DatasetBuilder(seed=seed)
        dataset = builder.build(use_pca=use_pca)
        data_time = time.perf_counter() - t_data

        train_emb = dataset["train_embeddings"]
        test_emb = dataset["test_embeddings"]
        train_notes = dataset["train_notes"]
        test_notes = dataset["test_notes"]
        train_labels = dataset["train_labels"]
        test_labels = dataset["test_labels"]
        emb_dim = dataset["embedding_dim"]

        train_ids = [n["note_id"] for n in train_notes]
        test_ids = [n["note_id"] for n in test_notes]

        print(f"    Data built: {len(train_notes)} train, {len(test_notes)} test "
              f"| dim={emb_dim} | {data_time:.2f}s")

        # Build exact index (ground truth for ANN recall)
        exact_idx = ExactIndex(dim=emb_dim, seed=seed)
        exact_idx.build(train_emb, train_ids)

        # Build ANN index
        ann_idx = build_index(index_type, train_emb, train_ids, seed=seed)
        print(f"    Index built in {ann_idx.build_time_ms:.1f} ms")

        # ------------------------------------------------------------------
        # Semantic (ICD-9) recall — use RecallEvaluator with explicit lookup.
        # We register the test embeddings so _get_embedding finds each test
        # note_id directly without any fallback to training data.
        # ------------------------------------------------------------------
        semantic_eval = RecallEvaluator()
        semantic_eval.set_embedding_lookup(test_ids, test_emb)
        semantic_metrics = semantic_eval.evaluate(
            ann_idx, test_notes, train_notes, train_labels,
            k_values=self.cfg.RECALL_K_VALUES
        )

        # ANN vs Exact geometric recall
        ann_recall_at_10 = self._compute_ann_vs_exact_recall(
            ann_idx, exact_idx, test_emb, k=10
        )
        ann_recall_at_5 = self._compute_ann_vs_exact_recall(
            ann_idx, exact_idx, test_emb, k=5
        )

        # MRR — same explicit embedding lookup for test notes
        mrr_eval = MRREvaluator()
        mrr_eval.set_embedding_lookup(test_ids, test_emb)
        mrr_val = mrr_eval.evaluate(
            ann_idx, test_notes, train_notes, train_labels
        )

        # Load test simulation
        load_sim = LatencySimulator(
            n_users=self.cfg.LOAD_TEST_USERS,
            duration_s=self.cfg.LOAD_TEST_DURATION_SECONDS,
            seed=seed
        )
        load_metrics = load_sim.simulate(ann_idx, test_emb, k=10)

        result = {
            "condition": condition_name,
            "index_type": index_type,
            "use_pca": use_pca,
            "seed": seed,
            "embedding_dim": emb_dim,
            "n_train": len(train_notes),
            "n_test": len(test_notes),
            # Semantic (ICD-9) recall — key matches Config.PRIMARY_METRIC
            "semantic_recall_at_5": semantic_metrics.get("recall_at_5", 0.0),
            "semantic_recall_at_10": semantic_metrics.get("recall_at_10", 0.0),
            # ANN geometric recall vs exact
            "ann_recall_at_5": ann_recall_at_5,
            "ann_recall_at_10": ann_recall_at_10,
            # Latency (single user)
            "latency_mean_ms": semantic_metrics.get("latency_mean_ms", 0.0),
            "latency_p50_ms": semantic_metrics.get("latency_p50_ms", 0.0),
            "latency_p95_ms": semantic_metrics.get("latency_p95_ms", 0.0),
            "latency_p99_ms": semantic_metrics.get("latency_p99_ms", 0.0),
            # Load test
            "load_p95_ms": load_metrics["load_p95_ms"],
            "load_p99_ms": load_metrics["load_p99_ms"],
            "throughput_qps": load_metrics["throughput_qps"],
            "utilisation": load_metrics["utilisation"],
            # Build time
            "build_time_ms": ann_idx.build_time_ms,
            # MRR
            "mrr": mrr_val,
            # Target met?
            "latency_target_met": semantic_metrics.get("latency_p95_ms", 0.0)
                                  <= self.cfg.LATENCY_P95_TARGET_MS,
        }

        print(f"    semantic_recall@10={result['semantic_recall_at_10']:.4f} "
              f"| ann_recall@10={result['ann_recall_at_10']:.4f} "
              f"| MRR={result['mrr']:.4f} "
              f"| p95_lat={result['latency_p95_ms']:.2f}ms")

        return result

    # ------------------------------------------------------------------
    # Full grid
    # ------------------------------------------------------------------
    def run_all(self) -> list:
        print("=" * 70)
        print("Flask RAG Server — Vector Index Ablation Experiment")
        print(MetricDef.METRIC_DEF)
        print("=" * 70)

        t_start = time.perf_counter()

        for index_type in self.cfg.INDEX_TYPES:
            for use_pca in self.cfg.USE_PCA_OPTIONS:
                for seed in self.cfg.SEEDS:
                    elapsed = time.perf_counter() - t_start
                    if elapsed > self.cfg.TIME_BUDGET_SECONDS:
                        print(f"\nTime budget exhausted ({elapsed:.0f}s). Stopping.")
                        return self.results
                    result = self.run_condition(index_type, use_pca, seed)
                    self.results.append(result)

        total_time = time.perf_counter() - t_start
        print(f"\nAll conditions completed in {total_time:.1f}s")
        return self.results