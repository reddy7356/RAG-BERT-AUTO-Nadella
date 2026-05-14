---
created: '2026-05-04T00:34:01+00:00'
evidence:
- stage-15/decision.md
- stage-15/decision_structured.json
id: research_decision-rc-20260503-231132-dd4402
run_id: rc-20260503-231132-dd4402
stage: 15-research_decision
tags:
- research_decision
- stage-15
- run-rc-20260
title: 'Stage 15: Research Decision'
---

# Stage 15: Research Decision

## Decision
REFINE

## Justification
The experiment fails every single one of the five minimum quality criteria required for PROCEED. The run crashed at import time due to a missing `retrievers` module, producing zero valid empirical results. All reported metrics (1.0 across accuracy, precision, recall, F1) are confirmed artifacts of a failed process, not experimental findings. No baselines were run, no multi-seed results exist, the primary metric is mismatched to the research question, and the analysis quality rating is 2/10 — well below the threshold of 4/10. PIVOT is unwarranted because the research hypotheses themselves are scientifically sound and untested; the failure is entirely infrastructural, not conceptual.

## Evidence

| Criterion | Required | Actual | Pass? |
|---|---|---|---|
| ≥2 baselines + proposed method have results | Yes | 0 conditions ran | ❌ |
| Primary metric defined | Yes | Metrics mismatched to clinical safety framing | ❌ |
| ≥3 seeds per condition | Yes | n=1, single crashed run | ❌ |
| No identical per-seed values across conditions | Yes | No conditions to compare | ❌ |
| Analysis quality ≥4/10 | Yes | 2/10 | ❌ |

- `ModuleNotFoundError: No module named 'retrievers'` caused crash at t=0.067s — no inference occurred
- All metrics locked at 1.0 with n=1: physically implausible, confirmed as uninitialized placeholders
- Evaluation harness returned perfect scores from a failed run — an active safety-relevant bug
- Zero baselines implemented (BM25-only, BERT-without-RAG, clinical NLP tools, human annotator)
- IRB/data governance status undocumented at stage-12

## Next Actions

**Priority 1 — Unblock execution (immediate)**
1. Implement `retrievers/` package: create `retrievers/__init__.py`, `bm25_retriever.py` (`BM25Retriever`), `dense_retriever.py` (`DenseRetriever`); verify with `python -c "from retrievers import BM25Retriever, DenseRetriever"` before touching the full pipeline
2. Run a single synthetic end-to-end case to confirm the pipeline executes without further import errors

**Priority 2 — Fix evaluation harness (before any real data runs)**
3. Patch harness to return explicit `null`/error state when inference pipeline fails; add assertion that predictions list is non-empty before computing any metric
4. Separate run-time logging from evaluation scoring to eliminate the artifact-generation code path

**Priority 3 — Regulatory prerequisites**
5. Confirm IRB approval and data use agreements are documented before any EHR/MIMIC data is loaded

**Priority 4 — Redesign evaluation framework**
6. Annotate a frozen test set of ≥100 cases (≥50 for McNemar's test per the proposal's own power analysis)
7. Replace symmetric scalar metrics with: omission rate, commission rate, sensitivity at fixed specificity thresholds, clinical safety ROC curve, NDCG@k and MRR for retrieval quality, NLI-based faithfulness score
8. Define ≥3 random seeds per condition for reproducibility

**Priority 5 — Implement baselines before full system runs**
9. Implement and run: (a) BM25-only retrieval, (b) dense retrieval without graph re-ranking, (c) BERT classifier without RAG, (d) human annotator baseline with Cohen's κ
10. Validate ablation integrity: confirm per-seed values differ meaningfully across conditions before aggregating

> **Note:** Per the decision rules, if the same blocking issues (missing dependency, crash, no conditions) persist after 2 REFINE cycles, escalate to PROCEED with explicit quality caveats rather than continuing to iterate.

{
  "decision": "refine",
  "raw_text_excerpt": "## Decision\nREFINE\n\n## Justification\nThe experiment fails every single one of the five minimum quality criteria required for PROCEED. The run crashed at import time due to a missing `retrievers` module, producing zero valid empirical results. All reported metrics (1.0 across accuracy, precision, recall, F1) are confirmed artifacts of a failed process, not experimental findings. No baselines were run, no multi-seed results exist, the primary metric is mismatched to the research question, and the ",
  "quality_warnings": [],
  "generated": "2026-05-04T00:34:01+00:00"
}