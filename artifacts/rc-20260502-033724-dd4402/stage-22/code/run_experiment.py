"""
Experiment runner: evaluates comorbidity extraction strategies on synthetic
preoperative notes and writes results.json for the ResearchClaw pipeline.
"""

import json
import sys
import time

sys.path.insert(0, ".")

from experiment_harness import ExperimentHarness
from retrieval_engine import ComorbidityExtractor
from main import generate_synthetic_notes

RETRIEVER_TYPES = ["rule_based", "bm25", "tfidf", "hybrid"]


def precision_recall_f1(y_true: list, y_pred: list):
    tp = len(set(y_pred) & set(y_true))
    fp = len(set(y_pred) - set(y_true))
    fn = len(set(y_true) - set(y_pred))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate(patients: list, retriever_type: str):
    extractor = ComorbidityExtractor(retriever_type=retriever_type)
    precisions, recalls, f1s = [], [], []
    for p in patients:
        pred, _ = extractor.extract_comorbidities(p["note"])
        prec, rec, f1 = precision_recall_f1(
            p["ground_truth_comorbidities"], pred
        )
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    return (
        sum(precisions) / len(precisions),
        sum(recalls)   / len(recalls),
        sum(f1s)       / len(f1s),
    )


def main():
    harness = ExperimentHarness(time_budget=1800)

    patients = generate_synthetic_notes(n_patients=200, seed=42)
    train, test = patients[:150], patients[150:]

    partial = []
    best_f1 = 0.0
    best_retriever = "hybrid"

    for rtype in RETRIEVER_TYPES:
        if harness.should_stop():
            break
        print(f"Evaluating {rtype}...", flush=True)
        t0 = time.time()
        prec, rec, f1 = evaluate(test, rtype)
        elapsed = round(time.time() - t0, 2)

        harness.report_metric(f"{rtype}_precision", prec)
        harness.report_metric(f"{rtype}_recall",    rec)
        harness.report_metric(f"{rtype}_f1",        f1)

        partial.append({
            "condition": rtype,
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
            "elapsed_sec": elapsed,
        })

        if f1 > best_f1:
            best_f1 = f1
            best_retriever = rtype

        harness.step()

    harness.report_metric("primary_metric", best_f1)
    harness.report_metric("best_f1",        best_f1)

    for r in partial:
        harness.log_result(r)

    harness.finalize()

    print(f"\nBest retriever: {best_retriever}  F1={best_f1:.4f}")
    print("results.json written.")


if __name__ == "__main__":
    main()
