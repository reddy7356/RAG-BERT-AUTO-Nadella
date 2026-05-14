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
  - Temporal ordering: train = earlier admission dates, test = later admission dates
  - No patient appears in both train and test
  - Temporal gap recommended (e.g., 6-month buffer) to prevent note-date leakage
```

**Reproducibility implication:** Any experiment using note-level random splits on multi-note patient corpora has inflated performance estimates of unknown magnitude. Results cannot be compared to systems using patient-level splits.

---

### L4 — The Convergence Finding Needs Architectural Explanation

**What happened:** The revised paper reports that all four retrieval strategies (rule-based, BM25, TF-IDF, hybrid) converge to identical F1 (0.9396) and identical recall (1.0). This was interpreted as evidence that entity-aware chunking dominates retrieval architecture.

**Lesson:** Identical metrics across all conditions on a synthetic corpus is a red flag, not a finding. Three alternative explanations must be ruled out before the chunking-dominance interpretation is accepted:

1. **Rule-based matching dominates and retrieval is irrelevant** — if the rule-based baseline achieves perfect recall, adding retrieval adds nothing. This is not evidence that chunking is the key variable; it is evidence that the task is solvable without retrieval.
2. **Synthetic data has insufficient variance** — if the 200 synthetic notes were generated with comorbidity mentions that are always lexically explicit and unambiguous, any retrieval strategy will find them. The finding does not generalize to real clinical notes with implicit, negated, or historically-qualified mentions.
3. **Evaluation metric ceiling effect** — recall of 1.0 means the system found every positive case. At ceiling, no architectural difference can be detected. The experiment needs harder cases.

**Reproducibility implication:** The F1 = 0.9396 result on synthetic data should not be reported as a performance benchmark. It is a ceiling-effect artifact.

---

### L5 — Aggregate F1 Is Clinically Misleading for This Task

**What happened:** The primary metric throughout all cycles was aggregate F1 across all 17 Charlson CCI categories. A target of F1 = 0.85 was stated without clinical derivation.

**Lesson:** Missing a recent myocardial infarction (false negative) before cardiac surgery is not equivalent to missing a mild dementia diagnosis (false negative) before elective hernia repair. Aggregate F1 treats these errors identically. For a safety-critical clinical task, the primary metric must be *sensitivity for high-risk comorbidities*, with the high-risk set defined a priori by clinical severity:

**High-risk comorbidity set (proposed, requires clinical validation):**
- Recent myocardial infarction (within 6 months)
- Severe/very severe COPD
- Active anticoagulation status
- Congestive heart failure (NYHA III/IV)
- End-stage renal disease
- Cirrhosis/severe liver disease

The F1 = 0.85 threshold should be dropped unless derived from a minimum clinically important difference analysis or prior literature.

**Reproducibility implication:** Any system reporting only aggregate F1 on this task is not evaluable for clinical deployment purposes.

---

### L6 — The Completeness Ceiling Is the Most Defensible Contribution

**What happened:** Across all analysis cycles, the *completeness ceiling* framework — treating EHR documentation completeness as a measurable dependent variable rather than an assumption — was consistently identified as the most intellectually novel and defensible contribution. It survived the skeptic's critique and the contrarian's challenge.

**Lesson:** When a research project has a genuine novel concept but cannot execute, the concept should be preserved and operationalized carefully. The completeness ceiling requires:

1. An independent reference standard from outside the EHR (see L2)
2. Per-comorbidity ceiling estimation: what fraction of positive cases have at least one supporting span in the available notes?
3. Ceiling-normalized recall: `recall_normalized = true_positives / (positive_cases_with_documentation)`

This metric, if properly operationalized, would be a publishable contribution independent of whether RAG-BERT outperforms BM25.

**Reproducibility implication:** The completeness ceiling calculation must be reported with its own uncertainty estimates (bootstrap CIs) and must clearly state the reference standard used. Without this, it is an assumption, not a measurement.

---

### L7 — Novelty Claims Require Literature Verification Before Experimental Design

**What happened:** The core novelty claim — that comorbidity-entity-aware chunking is unstudied — was flagged as unverified LLM-generated content in the original research goal document. The literature review stage was blocked in cycle 2 and never completed.

**Lesson:** Experimental design built around an unverified novelty claim is fragile. If section-aware chunking or problem-list extraction work already exists (and there is reason to believe it does in the i2b2 and clinical NLP communities), the contribution framing collapses. The literature review is not optional scaffolding — it is a prerequisite for knowing what experiment to run.

**Minimum literature search targets before resuming:**
- i2b2 2010 shared task (relations in clinical notes)
- Section-aware clinical NLP (Denny et al., Meystre et al.)
- Problem list extraction from EHR notes
- Charlson CCI automated computation from unstructured text
- RAG applications to clinical information extraction (2022–2025)

---

### L8 — Baseline Suite Omissions Will Cause Desk Rejection

**What happened:** cTAKES, MetaMap, and BM25 baselines were absent from all experimental designs across five cycles.

**Lesson:** Clinical NLP venues (ACL BioNLP, AMIA, JAMIA, Journal of the American Medical Informatics Association) treat cTAKES and MetaMap as mandatory baselines for any comorbidity extraction paper. Omitting them is a desk-rejection criterion, not a reviewer comment. These baselines must be implemented and reported before the proposed system is described.

**Required baseline ladder:**
```
Level 0: Regex + ICD-10 rule-based lookup
Level 1: MetaMap (UMLS-grounded concept extraction)
Level 2: cTAKES (clinical text analysis and knowledge extraction)
Level 3: BM25 + naive fixed-window chunking
Level 4: BM25 + comorbidity-entity-aware chunking (isolates chunking effect)
Level 5: Dense retrieval + naive chunking + ClinicalBERT (isolates retrieval effect)
Level 6: Dense retrieval + entity-aware chunking + ClinicalBERT (full PRECO)
Level 7: Prompt-only GPT-4 (no retrieval, parametric knowledge only)
Level 8: Human annotator — resident level
Level 9: Human annotator — attending anesthesiologist level
```

---

## Reproducibility Notes

### Dataset Requirements

| Requirement | Status | Notes |
|---|---|---|
| Named dataset | ❌ Unresolved | MIMIC-IV is the most accessible option; requires PhysioNet credentialing |
| IRB access confirmed | ❌ Unresolved | Institutional EHR requires separate IRB protocol |
| Preoperative note type identified | ❌ Unresolved | MIMIC-IV note types: `Physician`, `Nursing`, `Discharge summary` — preoperative subset requires filtering |
| Patient-level temporal split implemented | ❌ Unresolved | See L3 |
| Independent gold standard | ❌ Unresolved | See L2 |

### Software Environment

The pipeline scaffolding ran cleanly (zero stderr) but executed no model inference. Dependency management appears functional. The following components require implementation verification:

- [ ] Document chunker: entity-aware boundary detection (requires scispaCy or equivalent)
- [ ] Dense retriever: bi-encoder initialization (BioBERT or PubMedBERT base)
- [ ] FAISS index construction and query execution
- [ ] ClinicalBERT cross-encoder re-ranker
- [ ] Hallucination detector: span-grounding verification
- [ ] Completeness ceiling calculator: requires independent reference standard input

### Minimum Reproducibility Checklist for Future Runs

```
Before running any experiment:
□ Dataset named and IRB access confirmed
□ Patient-level temporal splits implemented and verified (no patient_id overlap)
□ Independent gold standard constructed (κ ≥ 0.70)
□ Primary metric defined: sensitivity for high-risk comorbidity set
□ Baseline suite (Levels 0–4) implemented and runnable
□ ≥3 random seeds specified per condition
□ Pre-registration on OSF completed
□ Runtime > 10 seconds on toy dataset (confirms model inference is occurring)

After running any experiment:
□ Metrics dictionary non-empty
□ Per-comorbidity results reported (not only aggregate)
□ Confidence intervals reported (bootstrap, n=1000)
□ Hallucination rate reported
□ Completeness ceiling reported with reference standard stated
```

### Known Failure Modes to Monitor

| Failure Mode | Detection Signal | Mitigation |
|---|---|---|
| Pipeline reports `"completed"` with empty metrics | Runtime < 1 second | Gate status flag on non-empty metrics dict |
| Retrieval ceiling effect (all strategies converge) | Identical F1 across conditions | Add harder evaluation cases; report per-difficulty-stratum results |
| Gold standard circularity | Labels derived from same corpus as retrieval | Verify reference standard is structurally independent before labeling |
| Data leakage via note-level splits | Patient appears in train and test | Assert `len(train_patients ∩ test_patients) == 0` before training |
| Synthetic data generalization overestimation | F1 >> human annotator performance | Always benchmark against human annotator ceiling |
| Aggregate F1 masking high-risk misses | High-risk sensitivity < aggregate F1 | Report high-risk sensitivity as primary metric |

---

## Statistical Design Requirements

### Power Analysis (Required Before Data Collection)

Target: the rarest clinically significant comorbidity in the Charlson CCI set.
- Estimated prevalence in preoperative population: ~3–5% for recent MI, ~8–12% for severe COPD
- Required sensitivity: 0.90 at 95% CI width ≤ 0.10
- Implied minimum positive cases per comorbidity: ~100 (for rarest category)
- Implied minimum patient cohort: ~2,000–3,000 patients (depending on prevalence)

MIMIC-IV contains approximately 40,000 hospital admissions with associated surgical procedures. The preoperative note subset requires filtering and is smaller. Power adequacy must be verified per-comorbidity before the experiment is finalized.

### Multiple Comparison Correction

17 comorbidity categories × 6 retrieval conditions × 3 metric types = 306 comparisons.
Required: Benjamini-Hochberg FDR correction at q = 0.05.
Report: adjusted p-values and effect sizes (Cohen's d or odds ratio) alongside raw F1.

### Calibration

Brier score and reliability diagrams required alongside F1. A well-calibrated system with F1 = 0.85 is safer for clinical deployment than an overconfident system with F1 = 0.88. Calibration is not optional for clinical decision support evaluation.

---

## Future Work Roadmap

### Priority 1 — Blocking Prerequisites (Must Complete Before Any Code)

1. **Resolve gold standard construction** — select one of the three options in L2, obtain access, and document the construction protocol
2. **Specify dataset and confirm IRB access** — MIMIC-IV is recommended; document the note-type filtering logic for preoperative notes
3. **Complete literature review** — target the eight search areas identified in L7; update novelty claims based on findings
4. **Pre-register on OSF** — primary metric (high-risk sensitivity), hypothesis ordering, and analysis plan must be locked before data is touched

### Priority 2 — Infrastructure Fixes (First Week of Implementation)

5. **Fix pipeline status logging** — gate `"completed"` on non-empty metrics
6. **Implement patient-level temporal splits with assertion** — `assert len(train_ids ∩ test_ids) == 0`
7. **Implement toy-dataset smoke test** — 50 synthetic notes, 10 patients, 3 comorbidity categories; runtime should exceed 5 seconds to confirm model inference is occurring
8. **Implement baseline suite Levels 0–4** — run and record results before touching the proposed system

### Priority 3 — Core System Development (Weeks 2–6)

9. **Implement comorbidity-entity-aware chunker** — anchor chunk boundaries to entity neighborhoods; preserve negation, temporality, and severity modifiers; document boundary expansion algorithm precisely
10. **Fine-tune bi-encoder retriever** — use biomedical pre-trained base; fine-tune on synthetic query-passage pairs derived from Charlson CCI definitions; evaluate on held-out retrieval benchmark before integration
11. **Implement ClinicalBERT re-ranker** — cross-encoder architecture; document training data source and fine-tuning procedure
12. **Implement hallucination detector** — span-grounding verification: flag any positive prediction without a supporting span in retrieved passages; report hallucination rate as tertiary metric

### Priority 4 — Evaluation Framework (Weeks 6–8)

13. **Operationalize completeness ceiling** — per-comorbidity ceiling estimation from independent reference standard; ceiling-normalized recall as secondary metric
14. **Per-comorbidity reporting** — stratified by prevalence and clinical severity; high-risk sensitivity as primary outcome
15. **Calibration evaluation** — Brier scores and reliability diagrams for all conditions
16. **Ablation ladder** — run all eight baseline levels before reporting PRECO results; attribute performance gains to specific architectural components

### Priority 5 — Generalizability and Deployment (Weeks 8–12)

17. **Cross-site validation** — if institutional EHR access is available, test on a second site with different EHR vendor (Epic vs. Cerner documentation culture differences are known to affect clinical NLP performance)
18. **Temporal distribution shift analysis** — compare performance on notes from different time periods to assess documentation norm drift
19. **Prospective component** — if resources permit, compare PRECO output against structured anesthesiologist elicitation on a prospective cohort to directly measure the information generation vs. information retrieval gap identified in the contrarian critique

---

## Preserved Intellectual Contributions

The following ideas from the PRECO research framing are worth preserving regardless of whether the full system is implemented, because they represent genuine conceptual advances:

**1. The Completeness Ceiling Framework**
Treating EHR documentation completeness as a measurable dependent variable rather than an assumption is a publishable methodological contribution independent of system performance. It provides a principled answer to the question "why does my recall ceiling out?" that the field currently lacks.

**2. The Retrieval-Reader Mismatch Failure Mode**
The characterization of a specific failure mode in sparse clinical corpora — where the retriever surfaces irrelevant passages that the reader then hallucinate-confirms — is a novel and testable hypothesis. It is distinct from general hallucination in LLMs and has a specific proposed measurement (hallucination rate metric).

**3. Per-Severity Evaluation Protocol**
The argument that aggregate F1 is clinically misleading for asymmetric-cost clinical tasks, and the proposed substitution of high-risk sensitivity as the primary metric, is a methodological contribution applicable beyond PRECO to any clinical information extraction system.

**4. The Chunking-Dominance Hypothesis**
The finding (even on synthetic data) that retrieval architecture matters less than chunking quality for closed-vocabulary clinical extraction is a hypothesis worth testing rigorously on real data. If confirmed, it has practical implications: teams building clinical retrieval systems should invest in chunking design before retrieval architecture.

---

## Citation Notes

> **Warning:** All benchmark names, SOTA claims, and citation keys in the revised paper draft are LLM-generated estimates and have not been verified against actual publications. The following citation keys appear in the draft and require manual verification before any submission:
> `benker2021impact`, `kooten2021preoperative`, `hofer2021retrospective`, `cavalli2022number`, `mchugh2022preoperative`, `pan2025assessing`, `rohanian2023lightweight`, `ke2025retrieval`, `owoyemi2025opensource`, `fang2025kirag`, `cheng2024unified`, `reichman2024dense`, `clusmann2023future`, `tian2023opportunities`, `harrer2023attention`, `dhole2025retrieve`, `drain2022high`, `laursen2021fatal`, `brydges2024testing`, `kitcharanant2022development`, `dimitri2024mining`, `remmel2024preoperative`, `wu2025impact`, `li2025association`, `mutinda2026health`, `schneider2023improving`, `lee2025clinical`

> Dates in the 2025–2026 range are particularly suspect as LLM confabulations.

---

## Archive Metadata

```
Project:          PRECO — Preoperative Comorbidity Retrieval
Cycles completed: 5
Valid results:    0
Decision history: REFINE × 5
Blocking issues:  Gold standard circularity, data split leakage (unresolved)
Novel concepts:   Completeness ceiling, retrieval-reader mismatch, 
                  per-severity evaluation protocol, chunking-dominance hypothesis
Recommended next: Resolve L2 (gold standard) and L3 (data splits) 
                  before any further implementation
Archive status:   OPEN — research resumable after blocking issues resolved
```