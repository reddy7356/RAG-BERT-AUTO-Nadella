# Experimental Methodology Audit: RAG-BERT for Preoperative Comorbidity Retrieval

---

## Executive Summary

The research proposal contains genuinely interesting hypotheses but has **not yet specified an experimental methodology** in any rigorous sense. What exists is a framing document with research goals and synthesized hypotheses. The audit below therefore operates on two levels: (1) critiquing the methodological commitments that *are* implied by the framing, and (2) identifying the critical gaps that must be resolved before any experiment can be considered valid. Several structural flaws would invalidate results even if the system performs well on chosen metrics.

---

## 1. Baseline Fairness and Completeness

### Current State
No baselines are specified. The proposal implies comparison against something but names no concrete systems.

### Critical Gaps

**Missing baselines that must be included:**

| Baseline Category | Specific System | Justification |
|---|---|---|
| Rule-based lower bound | Regex/dictionary lookup against Charlson CCI terms | Establishes whether ML adds value at all |
| Classical IR | BM25 retrieval + no re-ranker | Isolates retrieval contribution |
| Non-RAG BERT | Fine-tuned ClinicalBERT on full note (no retrieval) | Tests whether retrieval step helps or hurts |
| Prompt-only LLM | GPT-4 / clinical LLM with full note in context | Critical given current capabilities |
| Existing clinical NLP tools | cTAKES, MetaMap, MedSpaCy | Field-standard tools; omitting them is indefensible |
| Human baseline | Resident-level and attending-level clinician extraction | Required to contextualize any claimed performance |

**Specific fairness risks:**

- The proposal's novel contribution (comorbidity-aware chunking) will be compared against "naive chunking" — but naive chunking is not a published, reproducible baseline. The comparison must use a *specific, documented* chunking strategy (e.g., 512-token sliding window with 128-token overlap) to be replicable.
- If ClinicalBERT is used as the re-ranker but the baseline uses general BERT, the comparison conflates domain adaptation with architectural choice. These must be disentangled.

---

## 2. Metric Appropriateness

### Core Problem
The proposal conflates two fundamentally different tasks that require different metrics:

**Task A — Information Retrieval:** Did the system surface the right passages?
**Task B — Comorbidity Identification:** Did the system correctly identify which comorbidities are present?

These are not the same. A system can retrieve the correct passage but misclassify the comorbidity, or correctly identify a comorbidity from an incorrect passage (a faithfulness failure that happens to produce a right answer).

### Metric Recommendations

**For retrieval evaluation:**
- Mean Reciprocal Rank (MRR) and Recall@k (k=1,3,5) — standard IR metrics
- **Critically:** passage-level relevance must be annotated independently of comorbidity presence/absence; otherwise retrieval quality cannot be measured separately from extraction quality

**For comorbidity identification:**
- Per-comorbidity F1 across all Charlson/Elixhauser categories (not macro-averaged F1, which masks failures on rare but clinically critical comorbidities)
- Sensitivity and specificity reported separately — in preoperative risk assessment, **false negatives (missed comorbidities) have asymmetric clinical harm** compared to false positives; a single aggregate metric obscures this
- Positive Predictive Value at the note level, not just token/span level

**For the faithfulness problem (Hypothesis 3 in the proposal):**
- Hallucination rate: proportion of identified comorbidities with no supporting span in retrieved passages
- Retrieval-reader mismatch rate: cases where retrieved passage is irrelevant but system still outputs a comorbidity label
- These require a separate annotation layer and cannot be derived from standard NER evaluation

**Metrics to avoid or use cautiously:**
- Macro F1 across comorbidity categories without stratification by prevalence — rare comorbidities will be swamped
- ROUGE/BLEU scores — inappropriate for structured extraction tasks
- Accuracy — class imbalance in comorbidity presence makes accuracy misleading

---

## 3. Evaluation Protocol: Data Leakage and Contamination Risks

### Gold Standard Construction — High Risk Area

The proposal mentions "clinician-adjudicated EHR-based gold standard" without specifying how this is constructed. This is the single highest-risk methodological decision in the entire study.

**Contamination risk 1 — Circular annotation:**
If annotators review the same EHR that the system retrieves from, they are annotating the *source*, not an independent ground truth. The system can then achieve high scores by memorizing documentation patterns rather than performing genuine extraction.

**Mitigation required:** Gold standard must be constructed from an *independent* clinical assessment — either (a) structured preoperative intake forms completed by clinicians without access to prior notes, or (b) post-surgical outcome records cross-referenced against preoperative documentation, or (c) prospective adjudication where annotators are blinded to the specific note sections the system uses.

**Contamination risk 2 — BERT pre-training on clinical text:**
If ClinicalBERT (pre-trained on MIMIC-III) is evaluated on MIMIC-derived test data, there is a pre-training contamination risk. The model has seen statistical patterns from the same distribution as the test set.

**Mitigation required:** Either (a) use a held-out institution's data for final evaluation, or (b) explicitly characterize the pre-training corpus overlap and report performance on a subset with confirmed non-overlap.

**Contamination risk 3 — Prompt-based LLM baselines:**
If GPT-4 or similar is used as a baseline and evaluated on notes that may appear in web-accessible clinical NLP benchmarks, training data contamination cannot be ruled out. This must be acknowledged as a limitation and, where possible, tested using notes from non-public sources.

### Data Split Validity

**Critical unresolved question:** The proposal does not specify whether splits are patient-level or note-level. Splitting at the note level when a single patient has multiple notes means the model trains and tests on the same patient — a direct form of data leakage. **Splits must be patient-level.**

**Temporal validity:** Preoperative notes have temporal structure. A model trained on notes from 2018–2021 and tested on 2022–2023 notes faces distribution shift (coding practices change, new comorbidities emerge, documentation templates evolve). Random splitting masks this. A **temporal holdout** (train on earlier dates, test on later dates) is required to assess deployment validity.

---

## 4. Ablation Completeness

### Required Ablations (Currently Absent)

The proposal's core architectural claim is that comorbidity-entity-aware chunking + BERT re-ranking outperforms naive RAG. This claim requires a full ablation ladder:

```
Level 0: BM25 + naive chunking (no BERT)
Level 1: BM25 + comorbidity-aware chunking (no BERT)      ← isolates chunking contribution
Level 2: Dense retriever + naive chunking + BERT           ← isolates retrieval contribution
Level 3: Dense retriever + comorbidity-aware chunking + BERT  ← full proposed system
Level 4: Level 3 + reliability screening (if proposed)    ← isolates screening contribution
```

Without this ladder, any performance gain cannot be attributed to the claimed innovation.

**Additional ablations needed:**

- **Domain adaptation ablation:** ClinicalBERT vs. general BERT as re-ranker, holding everything else constant. The proposal implies domain adaptation matters but does not test it.
- **Chunking granularity ablation:** Comorbidity-aware chunking may have a tunable granularity (sentence-level vs. paragraph-level vs. section-level). At least three granularities should be tested.
- **Retrieval corpus size ablation:** Given the "sparse clinical corpora" problem identified in the novel angle, performance as a function of number of available notes per patient must be characterized. The system may degrade catastrophically with fewer than N notes — this threshold needs to be identified.
- **Absence-of-documentation ablation:** If the proposal pursues Hypothesis 1 (EHR completeness ceiling), there must be a controlled experiment where known comorbidities are synthetically withheld from notes to measure how performance degrades. This directly tests whether the system fails gracefully or confidently misses.

---

## 5. Reproducibility Assessment

### Current Reproducibility Score: Low

| Reproducibility Dimension | Current Status | Required Action |
|---|---|---|
| Dataset specification | Unspecified | Name dataset(s), version, access method, IRB protocol |
| Model checkpoints | Unspecified | Commit to specific HuggingFace model IDs with version hashes |
| Hyperparameters | Unspecified | Full grid or fixed values with justification |
| Chunking algorithm | Described conceptually only | Pseudocode or reference implementation required |
| Annotation protocol | Unspecified | Inter-annotator agreement (Cohen's κ) must be reported; κ < 0.7 invalidates the gold standard |
| Compute environment | Unspecified | GPU type, memory, training time — necessary for others to reproduce |
| Random seeds | Unspecified | All stochastic elements must use fixed, reported seeds |
| Statistical testing | Absent | All comparisons require significance testing with multiple comparison correction (e.g., Bonferroni or Benjamini-Hochberg given number of comorbidity categories) |

### Dataset Concerns

The proposal does not name a dataset. The most likely candidates (MIMIC-III, MIMIC-IV, i2b2) each carry specific constraints:

- **MIMIC:** Requires PhysioNet credentialing; preoperative notes are a subset that must be explicitly identified and extracted; the note type distribution is not representative of all surgical settings
- **i2b2 2010/2012:** De-identified; comorbidity annotations exist but were not designed for preoperative-specific retrieval
- **Institutional EHR:** If using proprietary data, reproducibility is inherently limited — a public replication dataset or synthetic equivalent must be provided

If no public dataset with preoperative notes and comorbidity annotations exists (which is likely), the proposal must include **dataset construction methodology** as a primary contribution, with full annotation guidelines, inter-annotator agreement statistics, and a data release plan.

---

## 6. Specific Methodology Improvements Required

### Priority 1 (Blocking — must be resolved before any experiment is valid)

1. **Define and construct the gold standard independently of the retrieval source.** The circularity risk is fatal to validity. Consider: prospective clinician annotation of a held-out note set, blinded to system outputs, with a second independent annotator for κ calculation.

2. **Specify patient-level temporal splits.** Random note-level splits will produce inflated, non-deployable performance estimates.

3. **Name the dataset and obtain IRB approval before designing experiments around it.** Experimental design must be constrained by what data is actually accessible.

### Priority 2 (Required for publishable contribution)

4. **Add cTAKES and MetaMap as baselines.** Reviewers in clinical NLP will reject work that does not compare against field-standard tools.

5. **Report per-comorbidity metrics with prevalence stratification.** Aggregate F1 is insufficient for clinical decision support claims.

6. **Implement the full ablation ladder.** Without it, the chunking innovation cannot be credited.

7. **Measure and report hallucination rate explicitly.** The proposal identifies retrieval-reader mismatch as a novel failure mode; it must be quantified, not just described.

### Priority 3 (Strengthens validity and impact)

8. **Include a prospective clinical validity check.** Have clinicians review a random sample of system outputs and rate clinical actionability, not just technical accuracy against a gold standard. This addresses the contrarian's concern that the system may be solving the wrong problem.

9. **Characterize the completeness ceiling empirically.** Hypothesis 1 is the most intellectually honest contribution in the proposal. Design an experiment that estimates what fraction of clinically significant comorbidities are *documentable* in the available EHR corpus. This requires a reference standard from a source other than the EHR (e.g., anesthesia intake questionnaires, postoperative complication records).

10. **Pre-register the hypotheses and primary metrics** before running experiments. Given the number of comorbidity categories and architectural variants, the risk of post-hoc metric selection is high. Pre-registration on OSF or a similar platform protects against this and strengthens credibility.

---

## Summary of Critical Risks

| Risk | Severity | Likelihood Without Mitigation |
|---|---|---|
| Circular gold standard construction | Fatal | High |
| Note-level rather than patient-level splits | Fatal | High |
| Missing field-standard baselines (cTAKES, MetaMap) | Major | High |
| Pre-training contamination (ClinicalBERT on MIMIC) | Major | Medium |
| Aggregate metrics masking rare comorbidity failures | Major | High |
| No ablation isolating chunking contribution | Major | High |
| Hallucination rate unmeasured | Moderate | High |
| No statistical significance testing | Moderate | Medium |
| Reproducibility blocked by unspecified dataset | Moderate | High |

The proposal has a sound intellectual foundation and identifies real gaps. The experimental methodology, however, does not yet exist in a form that could produce valid or reproducible results. The priority is to resolve the gold standard construction and data split problems before any other design decisions are finalized.