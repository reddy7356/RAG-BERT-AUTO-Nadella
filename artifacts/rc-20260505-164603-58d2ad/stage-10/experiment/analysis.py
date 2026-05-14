"""
Statistical analysis and reporting of experiment results.
Computes means/stds across seeds, ranks conditions, prints summary table.
"""

import numpy as np
from config import Config, MetricDef


class ResultsAnalyzer:
    """
    Aggregates per-seed results, computes statistics, ranks conditions,
    and prints a formatted summary.
    """

    def __init__(self, results: list):
        self.results = results
        self.cfg = Config()

    def _group_by_condition(self) -> dict:
        """Group results by (index_type, use_pca) condition."""
        groups = {}
        for r in self.results:
            key = (r["index_type"], r["use_pca"])
            groups.setdefault(key, []).append(r)
        return groups

    def aggregate(self) -> list:
        """
        For each condition, compute mean ± std across seeds for all metrics.
        Returns list of aggregated dicts sorted by primary metric (desc).

        The primary metric key is cfg.PRIMARY_METRIC ('semantic_recall_at_10'),
        and the aggregated sort key is cfg.PRIMARY_METRIC + '_mean'
        ('semantic_recall_at_10_mean'), matching the result dict keys set in
        experiment.py.
        """
        groups = self._group_by_condition()
        aggregated = []

        metric_keys = [
            "semantic_recall_at_5", "semantic_recall_at_10",
            "ann_recall_at_5", "ann_recall_at_10",
            "latency_mean_ms", "latency_p50_ms", "latency_p95_ms",
            "load_p95_ms", "throughput_qps", "build_time_ms", "mrr",
        ]

        primary_mean_key = f"{self.cfg.PRIMARY_METRIC}_mean"

        for (index_type, use_pca), runs in groups.items():
            agg = {
                "condition": runs[0]["condition"],
                "index_type": index_type,
                "use_pca": use_pca,
                "n_seeds": len(runs),
                "embedding_dim": runs[0]["embedding_dim"],
            }
            for mk in metric_keys:
                vals = [r[mk] for r in runs if mk in r]
                if vals:
                    agg[f"{mk}_mean"] = float(np.mean(vals))
                    agg[f"{mk}_std"] = float(np.std(vals))
                else:
                    agg[f"{mk}_mean"] = 0.0
                    agg[f"{mk}_std"] = 0.0

            agg["latency_target_met_pct"] = float(
                np.mean([r["latency_target_met"] for r in runs]) * 100
            )
            aggregated.append(agg)

        # Sort by primary metric using the computed aggregated key
        aggregated.sort(key=lambda x: x[primary_mean_key], reverse=True)
        return aggregated

    def print_summary(self, aggregated: list) -> None:
        primary_mean_key = f"{self.cfg.PRIMARY_METRIC}_mean"
        primary_std_key = f"{self.cfg.PRIMARY_METRIC}_std"

        print("\n" + "=" * 70)
        print("EXPERIMENT RESULTS SUMMARY")
        print(f"Primary metric: {self.cfg.PRIMARY_METRIC}")
        print(MetricDef.METRIC_DEF)
        print("=" * 70)

        header = (
            f"{'Condition':<20} {'Dim':>4} "
            f"{'sem_R@10':>10} {'ann_R@10':>10} "
            f"{'MRR':>8} "
            f"{'p95_lat':>9} {'load_p95':>9} "
            f"{'build_ms':>10}"
        )
        print(header)
        print("-" * 90)

        for agg in aggregated:
            row = (
                f"{agg['condition']:<20} "
                f"{agg['embedding_dim']:>4} "
                f"{agg['semantic_recall_at_10_mean']:>9.4f}±{agg['semantic_recall_at_10_std']:.3f} "
                f"{agg['ann_recall_at_10_mean']:>9.4f}±{agg['ann_recall_at_10_std']:.3f} "
                f"{agg['mrr_mean']:>7.4f} "
                f"{agg['latency_p95_ms_mean']:>8.2f}ms "
                f"{agg['load_p95_ms_mean']:>8.2f}ms "
                f"{agg['build_time_ms_mean']:>9.1f}ms"
            )
            print(row)

        print("=" * 70)
        print("\nDetailed per-condition statistics:")
        for agg in aggregated:
            print(f"\n  [{agg['condition']}]")
            print(f"    Embedding dim       : {agg['embedding_dim']}")
            print(f"    Seeds evaluated     : {agg['n_seeds']}")
            print(f"    semantic recall@5   : {agg['semantic_recall_at_5_mean']:.4f} "
                  f"± {agg['semantic_recall_at_5_std']:.4f}")
            print(f"    semantic recall@10  : {agg['semantic_recall_at_10_mean']:.4f} "
                  f"± {agg['semantic_recall_at_10_std']:.4f}")
            print(f"    ANN recall@5        : {agg['ann_recall_at_5_mean']:.4f} "
                  f"± {agg['ann_recall_at_5_std']:.4f}")
            print(f"    ANN recall@10       : {agg['ann_recall_at_10_mean']:.4f} "
                  f"± {agg['ann_recall_at_10_std']:.4f}")
            print(f"    MRR                 : {agg['mrr_mean']:.4f} "
                  f"± {agg['mrr_std']:.4f}")
            print(f"    Latency p95 (1usr)  : {agg['latency_p95_ms_mean']:.2f} ms")
            print(f"    Load p95 latency    : {agg['load_p95_ms_mean']:.2f} ms")
            print(f"    Throughput          : {agg['throughput_qps_mean']:.1f} QPS")
            print(f"    Index build time    : {agg['build_time_ms_mean']:.1f} ms")
            print(f"    Latency target met  : {agg['latency_target_met_pct']:.0f}%")

        # Best condition
        best = aggregated[0]
        print(f"\n{'='*70}")
        print(f"WINNER (highest {self.cfg.PRIMARY_METRIC}): {best['condition']}")
        print(f"  {self.cfg.PRIMARY_METRIC} = {best[primary_mean_key]:.4f} "
              f"± {best[primary_std_key]:.4f}")
        print(f"  MRR                = {best['mrr_mean']:.4f}")
        print(f"  p95 latency        = {best['latency_p95_ms_mean']:.2f} ms")
        print(f"{'='*70}")

    def compute_pairwise_improvements(self, aggregated: list) -> None:
        """Print pairwise recall improvements between conditions."""
        primary_mean_key = f"{self.cfg.PRIMARY_METRIC}_mean"
        print(f"\nPairwise {self.cfg.PRIMARY_METRIC} improvements (row vs column):")
        names = [a["condition"] for a in aggregated]
        vals = [a[primary_mean_key] for a in aggregated]

        print(f"{'':>20}", end="")
        for n in names:
            print(f"  {n[:12]:>12}", end="")
        print()

        for i, (ni, vi) in enumerate(zip(names, vals)):
            print(f"{ni:>20}", end="")
            for j, (nj, vj) in enumerate(zip(names, vals)):
                delta = vi - vj
                print(f"  {delta:>+12.4f}", end="")
            print()