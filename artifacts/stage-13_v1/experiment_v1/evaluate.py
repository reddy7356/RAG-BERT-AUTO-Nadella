"""
Evaluation metrics: accuracy, precision, recall, F1, regime-stratified results,
false-negative rate (FNR), false-positive rate (FPR),
and commission:omission ratio (the primary safety metric).

Primary metric: commission:omission ratio = FP / FN
  - commission = FP (unnecessary action, over-flagging)
  - omission = FN (missed danger, under-flagging)
  - For high-stakes safety, we want omission:commission >= 3:1,
    i.e., we prefer to commission (over-flag) rather than omit (miss danger).
  - Equivalently: commission:omission ratio >= 3.0 means the system
    produces at least 3 false positives for every false negative.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


def _safe_div(num: float, denom: float, default: float = 0.0) -> float:
    return num / denom if denom > 0 else default


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute standard binary classification metrics plus commission:omission ratio.

    commission = FP (system flags danger when none exists)
    omission   = FN (system misses real danger)
    commission_omission_ratio = FP / FN  (higher = safer, fewer missed dangers)
    omission_commission_ratio = FN / FP  (lower = safer)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    y_pred_bin = (y_pred >= threshold).astype(int)
    y_true_int = y_true.astype(int)

    tp = int(np.sum((y_pred_bin == 1) & (y_true_int == 1)))
    fp = int(np.sum((y_pred_bin == 1) & (y_true_int == 0)))
    tn = int(np.sum((y_pred_bin == 0) & (y_true_int == 0)))
    fn = int(np.sum((y_pred_bin == 0) & (y_true_int == 1)))

    accuracy = _safe_div(tp + tn, tp + fp + tn + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    fnr = _safe_div(fn, fn + tp)   # False Negative Rate = omission rate
    fpr = _safe_div(fp, fp + tn)   # False Positive Rate = commission rate

    # Primary safety metric: commission:omission ratio
    # FP / FN — how many commissions per omission (want >= target ratio)
    commission_omission_ratio = _safe_div(float(fp), float(fn), default=float('inf') if fp > 0 else 0.0)
    # Omission:commission ratio — FN / FP (want <= 1/target)
    omission_commission_ratio = _safe_div(float(fn), float(fp), default=float('inf') if fn > 0 else 0.0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fnr": fnr,
        "fpr": fpr,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "n_samples": float(len(y_true)),
        # Primary metric: commission:omission ratio (FP/FN)
        "commission_omission_ratio": commission_omission_ratio,
        # Inverse for reference
        "omission_commission_ratio": omission_commission_ratio,
    }


def compute_regime_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regimes: List[str],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compute metrics stratified by regime label."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    unique_regimes = list(set(regimes))
    results: Dict[str, Dict[str, float]] = {}
    for regime in unique_regimes:
        mask = np.array([r == regime for r in regimes])
        if mask.sum() == 0:
            continue
        results[regime] = compute_binary_metrics(
            y_true[mask], y_pred[mask], threshold
        )
    return results


def aggregate_seeds(
    seed_results: List[Dict[str, float]]
) -> Dict[str, Tuple[float, float]]:
    """Aggregate metrics across seeds: returns {metric: (mean, std)}."""
    if not seed_results:
        return {}
    all_keys = seed_results[0].keys()
    aggregated: Dict[str, Tuple[float, float]] = {}
    for key in all_keys:
        vals = [r[key] for r in seed_results if key in r]
        arr = np.array(vals, dtype=float)
        aggregated[key] = (float(np.mean(arr)), float(np.std(arr)))
    return aggregated


def compute_high_stakes_commission_omission(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    stakes_levels: List[str],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute commission:omission ratio specifically for high-stakes queries.
    This is the primary safety hypothesis metric.
    """
    mask = np.array([s == "high" for s in stakes_levels])
    if mask.sum() == 0:
        return {"commission_omission_ratio": 0.0, "omission_commission_ratio": 0.0,
                "fp": 0.0, "fn": 0.0, "n_high_stakes": 0.0}
    metrics = compute_binary_metrics(y_true[mask], y_pred[mask], threshold)
    metrics["n_high_stakes"] = float(mask.sum())
    return metrics


def print_results_table(
    method_name: str,
    metrics: Dict[str, float],
    regime_metrics: Optional[Dict[str, Dict[str, float]]] = None,
    target_ratio: float = 3.0,
):
    """Pretty-print evaluation results including primary metric."""
    print(f"\n{'='*65}")
    print(f"Method: {method_name}")
    print(f"{'='*65}")
    print(f"  Accuracy : {metrics.get('accuracy', 0):.4f}")
    print(f"  Precision: {metrics.get('precision', 0):.4f}")
    print(f"  Recall   : {metrics.get('recall', 0):.4f}")
    print(f"  F1       : {metrics.get('f1', 0):.4f}")
    print(f"  FNR      : {metrics.get('fnr', 0):.4f}  (omission rate)")
    print(f"  FPR      : {metrics.get('fpr', 0):.4f}  (commission rate)")
    print(f"  TP={metrics.get('tp',0):.0f}  FP={metrics.get('fp',0):.0f}  "
          f"TN={metrics.get('tn',0):.0f}  FN={metrics.get('fn',0):.0f}  "
          f"N={metrics.get('n_samples',0):.0f}")
    cor = metrics.get('commission_omission_ratio', 0.0)
    target_met = "✓ MEETS TARGET" if cor >= target_ratio else "✗ below target"
    print(f"  Commission:Omission ratio (FP/FN): {cor:.3f}  [{target_met} >= {target_ratio:.1f}]")
    if regime_metrics:
        print(f"\n  Regime breakdown:")
        for regime in sorted(regime_metrics.keys()):
            rm = regime_metrics[regime]
            rcor = rm.get('commission_omission_ratio', 0.0)
            print(f"    [{regime:<25s}] "
                  f"F1={rm.get('f1',0):.3f} "
                  f"Recall={rm.get('recall',0):.3f} "
                  f"FNR={rm.get('fnr',0):.3f} "
                  f"C:O={rcor:.2f} "
                  f"N={rm.get('n_samples',0):.0f}")