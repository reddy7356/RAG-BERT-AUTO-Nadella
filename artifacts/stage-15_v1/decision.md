## Decision
REFINE

## Justification
The analysis is unambiguous: zero experimental results were produced due to a deterministic pre-execution failure (`ModuleNotFoundError: No module named 'retrievers'`). None of the five minimum quality criteria for PROCEED are satisfied. The research direction and architectural hypotheses remain coherent and scientifically sound, ruling out PIVOT. However, the experiment requires both immediate engineering fixes and deeper methodological repairs before any scientific claims can be evaluated.

## Evidence

| Criterion | Status | Detail |
|---|---|---|
| ≥2 baselines + proposed method have results | ❌ FAIL | 0 baselines implemented; 0 conditions executed |
| Primary metric defined | ❌ FAIL | Aggregate F1 mentioned but not formalized; no direction/units established |
| ≥3 seeds per condition | ❌ FAIL | 0 cases processed across all conditions |
| No identical per-seed values (ablation integrity) | ❌ FAIL | No data exists to evaluate |
| Analysis quality rating ≥4/10 | ❌ FAIL | Rated **2/10** — orchestration works, no science executed |

Additional critical blockers confirmed by analysis:
- Pipeline crashes at import boundary; elapsed time 0.067s with `metrics = {}`
- No evaluation dataset named; no temporal annotation schema defined
- Comorbidity graph leakage risk unmitigated
- No IRB/data use agreement documented
- Hallucination metric entirely unoperationalized

## Next Actions

**Step 1 — Immediate (This Week): Unblock Execution**
- Create `retrievers.py` with functional (not stub) `BM25Retriever` and `DenseRetriever` implementations
- Produce `requirements.txt` or `environment.yml` for deterministic environment reproduction
- Verify end-to-end pipeline execution on synthetic data with ≥3 random seeds
- Reconcile Stage 01 vs. Stage 12 labeling inconsistency in documentation

**Step 2 — Before Data Collection: Define the Science**
- Name the evaluation dataset explicitly (recommend MIMIC-IV; document PhysioNet credentialing)
- Define temporal annotation schema: encode `active_at_surgery` / `resolved` / `historical` with dates as gold standard
- Conduct formal power analysis; revise sample size beyond 50–100 for rare comorbidity subgroups
- Establish IRB approval and data use agreement documentation

**Step 3 — Before Model Evaluation: Establish Baselines and Controls**
- Implement minimum baseline suite: (a) BM25 + ClinicalBERT reader, (b) fine-tuned ClinicalBERT classifier without retrieval, (c) structured ICD-code lookup, (d) human expert ceiling
- Enforce programmatic separation of comorbidity graph construction from evaluation population
- Establish inter-annotator agreement ≥ κ 0.80 on annotation task before labeling begins

**Step 4 — Evaluation Design: Fix Metrics and Ablation**
- Replace aggregate F1 with severity-weighted per-class recall as primary metric
- Operationalize hallucination metric as structured triple extraction (condition, severity, temporal status)
- Implement 8-condition (2³) factorial ablation across graph re-ranking, temporal scoping, and hallucination filtering

**Step 5 — Validity Check**
- Design retrospective outcome correlation (system comorbidity profiles vs. documented perioperative complications)
- Explicitly scope all claims to NLP benchmarks if clinical utility measurements are deferred

> **Note:** The `repair_prompt.txt` file contains structured fixes for the identified issues (`missing_dep`, `code_crash`, `no_conditions`). Apply those fixes in Step 1 before proceeding. If the same issues persist after this REFINE cycle, escalate to PROCEED with explicit quality caveats rather than cycling indefinitely.