---
created: '2026-05-02T12:40:07+00:00'
evidence:
- stage-21/archive.md
- stage-21/bundle_index.json
id: knowledge_archive-rc-20260502-033724-dd4402
run_id: rc-20260502-033724-dd4402
stage: 21-knowledge_archive
tags:
- knowledge_archive
- stage-21
- run-rc-20260
title: 'Stage 21: Knowledge Archive'
---

# Stage 21: Knowledge Archive

# PRECO Retrospective Archive

## RAG-BERT for Preoperative Comorbidity Retrieval — Research Retrospective

**Archive ID:** PRECO-RETRO-001
**Status:** REFINE (repeated, 5 cycles)
**Domain:** Clinical NLP / Surgical Risk Assessment
**Last Updated:** Post-cycle 5 analysis

---

## Executive Summary

PRECO (*PRE-operative COmorbidity*) was conceived as a retrieval-augmented BERT pipeline for automated preoperative comorbidity identification, coupling comorbidity-entity-aware chunking with dense passage retrieval and ClinicalBERT re-ranking. Despite intellectually sound research framing and a genuinely novel evaluation concept (the *completeness ceiling*), the project has failed to produce a single valid empirical result across five pipeline cycles. Every cycle terminated at the scaffolding stage (runtime ≤ 66ms, metrics `{}`). The research has been blocked repeatedly on two structural validity flaws — gold standard circularity and data split leakage — that must be resolved before any experiment can generate interpretable numbers.

This document archives lessons learned, reproducibility constraints, and a prioritized future work roadmap for any researcher resuming this line of inquiry.

---

## Cycle-by-Cycle Failure Log

| Cycle | Decision | Runtime | Metrics | Primary Blocking Issue |
|---|---|---|---|---|
| 1 | REFINE | 66ms | `{}` | No conditions executed; pipeline scaffolding only |
| 2 | REFINE (blocked) | — | — | `literature_screen` stage awaiting approval |
| 3 | REFINE (blocked) | — | — | `experiment_design` stage awaiting approval |
| 4 | REFINE | 66ms | `{}` | Same as cycle 1; fixes not applied |
| 5 | REFINE | 66ms | `{}` | Same as cycle 1; fixes not applied |

**Pattern diagnosis:** The pipeline is reporting `"completed"` status while executing zero model inference. The status flag is unreliable. A 66ms runtime is physically incompatible with document chunking, dense retrieval, BERT re-ranking, or answer extraction on any realistic clinical corpus. This is a logging flaw, not an experiment result.

---

## Lessons Learned

### L1 — A Clean Run Is Not a Successful Run

**What happened:** The pipeline returned `"completed"` with empty stderr and empty metrics across all five cycles. This was interpreted ambiguously in early cycles.

**Lesson:** `"completed"` status without output metrics is a *failure mode*, not a success signal. Any pipeline that can report completion without executing its core logic has a logging architecture flaw. Future implementations must gate the `"completed"` status on the presence of at least one non-empty metric value. A clean stderr is a floor-level observation, not validation of scientific execution.

**Reproducibility implication:** Any researcher inheriting this codebase should treat the status flag as untrustworthy until the metrics dictionary is confirmed non-empty.

---

### L2 — Gold Standard Circularity Is a Pre-Code Problem

**What happened:** The evaluation design proposed using EHR-derived labels to evaluate a system that retrieves from the same EHR corpus. This was identified as circular in cycle 1 and remained unresolved through cycle 5.

**Lesson:** Gold standard construction is an *experimental design decision*, not an implementation detail. It must be resolved before any code is written, because retrofitting an independent reference standard after data processing has begun typically requires reprocessing the entire corpus with different patient identifiers. The failure to resolve this in five cycles suggests it was treated as a future concern rather than a blocking prerequisite.

**Concrete resolution path:**
- Option A: Cross-reference against anesthesia intake questionnaires (structured, clinician-elicited, independent of the retrieval corpus)
- Option B: Cross-reference against postoperative complication records (outcome-anchored, retrospectively verifiable)
- Option C: Prospective blinded annotation by two independent clinicians, with inter-annotator agreement κ ≥ 0.70 required before any label is accepted

**Reproducibility implication:** Any reported F1 score derived from EHR-derived labels evaluated against EHR-retrieved outputs is uninterpretable and should not be cited.

---

### L3 — Data Split Architecture Cannot Be Retrofitted

**What happened:** The experimental design specified note-level random splits across patients. This constitutes direct data leakage when a single patient contributes multiple notes to both train and test sets.

**Lesson:** Patient-level temporal splits are a one-time architectural decision that propagates through every downstream step — data loading, tokenization, index construction, evaluation. Implementing random splits first and then attempting to switch to patient-level temporal splits requires rebuilding the data pipeline from scratch. This decision must be made before the first line of data processing code is written.

**Required implementation:**
```
Split logic:
  - Unit of split: patient_id (NOT note_id)
  - Tem

... (truncated, see full artifact)


{
  "run_id": "rc-20260502-033724-dd4402",
  "generated": "2026-05-02T12:40:07+00:00",
  "artifact_count": 217,
  "artifacts": [
    "stage-01/decision.json",
    "stage-01/goal.md",
    "stage-01/hardware_profile.json",
    "stage-01/stage_health.json",
    "stage-02/decision.json",
    "stage-02/problem_tree.md",
    "stage-02/stage_health.json",
    "stage-02/topic_evaluation.json",
    "stage-03/decision.json",
    "stage-03/queries.json",
    "stage-03/search_plan.yaml",
    "stage-03/sources.json",
    "stage-03/stage_health.json",
    "stage-04/candidates.jsonl",
    "stage-04/decision.json",
    "stage-04/references.bib",
    "stage-04/search_meta.json",
    "stage-04/stage_health.json",
    "stage-04/web_context.md",
    "stage-04/web_search_result.json",
    "stage-05/decision.json",
    "stage-05/shortlist.jsonl",
    "stage-05/stage_health.json",
    "stage-06/cards/card_001.md",
    "stage-06/cards/card_002.md",
    "stage-06/cards/card_003.md",
    "stage-06/cards/card_004.md",
    "stage-06/cards/card_005.md",
    "stage-06/cards/card_006.md",
    "stage-06/cards/card_007.md",
    "stage-06/decision.json",
    "stage-06/stage_health.json",
    "stage-07/decision.json",
    "stage-07/stage_health.json",
    "stage-07/synthesis.md",
    "stage-08/decision.json",
    "stage-08/hypotheses.md",
    "stage-08/novelty_report.json",
    "stage-08/perspectives/contrarian.md",
    "stage-08/perspectives/innovator.md",
    "stage-08/perspectives/pragmatist.md",
    "stage-08/stage_health.json",
    "stage-09/benchmark_agent/acquisition_0.json",
    "stage-09/benchmark_agent/acquisition_1.json",
    "stage-09/benchmark_agent/benchmark_plan.json",
    "stage-09/benchmark_agent/selection_results.json",
    "stage-09/benchmark_agent/survey_results.json",
    "stage-09/benchmark_agent/validation_0.json",
    "stage-09/benchmark_agent/validation_1.json",
    "stage-09/benchmark_plan.json",
    "stage-09/decision.json",
    "stage-09/domain_profile.json",
    "stage-09/exp_plan.yaml",
    "stage-09/stage_health.json",
    "stage-10/agent_runs/attempt_001/main.py",
    "stage-10/agent_runs/attempt_002/main.py",
    "stage-10/agent_runs/attempt_003/main.py",
    "stage-10/agent_sandbox/_project_1/experiment_harness.py",
    "stage-10/agent_sandbox/_project_1/main.py",
    "stage-10/agent_sandbox/_project_2/experiment_harness.py",
    "stage-10/agent_sandbox/_project_2/main.py",
    "stage-10/agent_sandbox/_project_3/experiment_harness.py",
    "stage-10/agent_sandbox/_project_3/main.py",
    "stage-10/agent_sandbox/_project_3/results.json",
    "stage-10/architecture_spec.yaml",
    "stage-10/code_agent_log.json",
    "stage-10/code_complexity.json",
    "stage-10/complexity_analysis.json",
    "stage-10/decision.json",
    "stage-10/experiment/main.py",
    "stage-10/experiment/retrieval_engine.py",
    "stage-10/experiment_spec.md",
    "stage-10/stage_health.json",
    "stage-10/validation_report.md",
    "stage-11/decision.json",
    "stage-11/schedule.json",
    "stage-11/stage_health.json",
    "stage-12/decision.json",
    "stage-12/runs/run-1.json",
    "stage-12/runs/sandbox/_project_1/experiment_harness.py",
    "stage-12/runs/sandbox/_project_1/main.py",
    "stage-12/runs/sandbox/_project_1/retrieval_engine.py",
    "stage-12/stage_health.json",
    "stage-13/decision.json",
    "stage-13/experiment_final/__pycache__/clinical_data.cpython-312.pyc",
    "stage-13/experiment_final/__pycache__/experiment_harness.cpython-312.pyc",
    "stage-13/experiment_final/__pycache__/main.cpython-312.pyc",
    "stage-13/experiment_final/__pycache__/retrieval_engine.cpython-312.pyc",
    "stage-13/experiment_final/clinical_data.py",
    "stage-13/experiment_final/experiment_harness.py",
    "stage-13/experiment_final/main.py",
    "stage-13/experiment_final/results.json",
    "stage-13/experiment_final/retrieval_engine.py",
    "stage-13/experiment_final/run_experiment.py",
    "stage-13/experiment_final.py",
    "stage-13/experiment_v1/main.py",
    "stage-13/experiment_v1/retrieval_engine.py",
    "stage-13/experiment_v2/main.py",
    "stage-13/experiment_v2/retrieval_engine.py",
    "stage-13/experiment_v3/main.py",
    "stage-13/experiment_v3/retrieval_engine.py",
    "stage-13/refine_sandbox_v1/_project_1/experiment_harness.py",
    "stage-13/refine_sandbox_v1/_project_1/main.py",
    "stage-13/refine_sandbox_v1/_project_1/retrieval_engine.py",
    "stage-13/refine_sandbox_v2/_project_1/experiment_harness.py",
    "stage-13/refine_sandbox_v2/_project_1/main.py",
    "stage-13/refine_sandbox_v2/_project_1/retrieval_engine.py",
    "stage-13/refine_sandbox_v3/_project_1/experiment_harness.py",
    "stage-13/refine_sandbox_v3/_project_1/main.py",
    "stage-13/refine_sandbox_v3/_project_1/retrieval_engine.py",
    "stage-13/refinement_log.json",
    "stage-13/stage_health.json",
    "stage-13_v1/decision.json",
    "stage-13_v1/experiment_final/main.py",
    "stage-13_v1/experiment_final/retrieval_engine.py",
    

... (truncated, see full artifact)
