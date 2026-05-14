# Experimental Methodology Audit: RAG-BERT Clinical Insight Bot (Project Nadella)

---

## Executive Summary

This audit identifies **critical methodological gaps** across all six evaluation dimensions. The research context reveals a system that has not yet executed a single successful benchmark run (the only run context provided shows an immediate import failure). Consequently, all experimental claims are currently theoretical. Several structural design choices, if left uncorrected, would produce results that are neither valid nor reproducible.

**Overall Readiness for Peer-Reviewed Evaluation: Not Ready. Estimated gap: 3–5 methodology revisions before a defensible experiment can be run.**

---

## 1. Baseline Fairness and Completeness

### Current State

No baselines have been implemented or run. The research goal names RAG-BERT as the proposed system but does not specify what it is being compared against.

### Critical Gaps

**Missing Baselines (Severity: Critical)**

| Baseline Type | Specific System | Why Required |
|---|---|---|
| Non-retrieval classifier | Fine-tuned ClinicalBERT / BioBERT on comorbidity extraction | Establishes whether retrieval adds value over direct classification |
| Keyword retrieval | BM25 + BERT reader | Standard IR baseline; absence makes RAG contribution uninterpretable |
| Structured query baseline | ICD-10 code lookup from structured EHR fields | Clinically relevant alternative; if structured data suffices, RAG is unnecessary |
| Human expert baseline | Anesthesiologist chart review | Required for any clinical deployment claim |
| Naive RAG (no graph re-ranking) | Dense retrieval + generation without comorbidity graph | Isolates the graph-guided retrieval contribution specifically |
| Temporal-agnostic RAG | Same pipeline without temporal scoping | Isolates the temporal grounding contribution |

**Baseline Asymmetry Risk:** The three novel contributions (graph-guided retrieval, temporal scoping, hallucination auditing) are each presented as ablation targets, but without a shared, fixed baseline, the contribution of each cannot be attributed cleanly. Improvement over what, exactly, is never specified.

**Recommendation:** Define a 2×2×2 factorial baseline structure: {graph / no-graph} × {temporal / atemporal} × {hallucination filter / no filter}, with a shared BM25+ClinicalBERT floor. Every result table must include the human expert ceiling.

---

## 2. Metric Appropriateness

### Current State

No metrics are defined in the experimental protocol. The hypotheses reference McNemar's test and commission/omission error separation, but no primary metric is named.

### Analysis by Research Sub-Question

**Sub-question 1: Comorbidity Retrieval Accuracy**

| Metric | Appropriate? | Issue |
|---|---|---|
| Macro F1 over comorbidity classes | Partially | Ignores class imbalance; rare comorbidities (e.g., pulmonary hypertension) will be masked |
| Micro F1 | No | Dominated by common conditions (hypertension, diabetes); hides clinically critical rare-condition failures |
| **Recommended: Per-class recall with clinical severity weighting** | Yes | Missed high-severity comorbidities (e.g., undetected coagulopathy) are categorically worse than missed low-severity ones |

**Sub-question 2: Hallucination Rate**

The proposal references faithfulness scoring against Elixhauser/Charlson ontologies. This is conceptually sound but operationally underspecified.

- Faithfulness measured how? String match against ontology terms? Semantic similarity? NLI-based entailment?
- A generated statement that correctly identifies a comorbidity but misstates its severity (e.g., "mild CKD" vs. "CKD Stage 4") may score as faithful under string match while being clinically dangerous.
- **Recommended metric:** Structured slot-filling accuracy — extract (condition, severity, temporal status) triples from generated output and compare against gold-standard triple annotations. Hallucination = generated triple with no grounding in retrieved context.

**Sub-question 3: Asymmetric Error Profiling (Hypothesis 1)**

McNemar's test is appropriate for paired comparison of commission vs. omission error rates across configurations. However:

- McNemar's tests a single binary outcome. Comorbidity retrieval involves multiple simultaneous conditions per patient. A multilabel extension (e.g., McNemar-Bowker for k×k tables, or permutation tests on per-patient error vectors) is required.
- The 50–100 case sample size cited in the pragmatist's operationalization is likely underpowered for detecting differences in rare-condition error rates. A power analysis is absent.

**Sub-question 4: Temporal Scoping**

No metric currently exists in the proposal for evaluating whether retrieved conditions are temporally appropriate. This is a novel contribution with no defined measurement.

- **Recommended metric:** Temporal precision/recall — of all conditions flagged as "active at time of surgery," what fraction were genuinely active (vs. resolved or future)? Requires gold-standard temporal annotations, which are expensive to produce and not mentioned.

**Critical Missing Metric: Clinical Outcome Correlation**

The contrarian's preserved critique — that technical benchmarks are invisible to real failure modes — is methodologically correct. The proposal acknowledges this disagreement but does not resolve it. Without at least a retrospective correlation between system-extracted comorbidity profiles and documented perioperative complications, the clinical validity of the system is entirely undemonstrated. This is not a downstream step; it is a core validity requirement.

---

## 3. Evaluation Protocol: Data Leakage and Contamination Risks

### Identified Risks

**Risk 1: BERT Pretraining Contamination (Severity: High)**

ClinicalBERT and BioBERT were pretrained on MIMIC-III and PubMed respectively. If evaluation data is drawn from MIMIC-III (the most accessible clinical corpus), the model has seen the domain distribution during pretraining. This is not label leakage but represents distribution contamination that inflates generalization claims.

- **Mitigation required:** Evaluate on a held-out institution's data not represented in BERT pretraining corpora. If this is not feasible, explicitly caveat all results as in-distribution estimates.

**Risk 2: Comorbidity Graph Construction Leakage (Severity: Critical)**

If the comorbidity co-occurrence graph used for re-ranking is constructed from the same patient population as the evaluation set, the graph encodes population-level statistics that effectively leak label information into retrieval. A patient with diabetes will have CKD ranked higher in retrieval because the graph learned this co-occurrence from the evaluation population.

- **Mitigation required:** The comorbidity graph must be constructed exclusively from a training split or from an external source (published Elixhauser/Charlson weights, external registry data). This must be stated explicitly and enforced programmatically.

**Risk 3: Annotation Contamination in Hallucination Scoring (Severity: Moderate)**

If annotators who create gold-standard comorbidity labels are aware of what the system outputs, confirmation bias will inflate faithfulness scores. This is a standard concern but particularly acute here because the annotation task (judging whether a generated statement is faithful) requires reading the generated output.

- **Mitigation required:** Blind annotation protocol. Gold-standard labels must be created before system outputs are shown to annotators. Adjudication of disagreements must be done by a clinician not involved in system development.

**Risk 4: Temporal Split Absence**

Clinical NLP systems deployed in production encounter notes written after their training cutoff. Evaluation on a random split of the same time period as training overestimates real-world performance.

- **Mitigation required:** Temporal train/validation/test split. Train on notes from Year N, validate on Year N+1, test on Year N+2. This is standard practice in clinical NLP and its absence is a significant validity threat.

**Risk 5: The Only Run Context Shows a Hard Failure**

```
ModuleNotFoundError: No module named 'retrievers'
```

This is not a minor environment issue. It indicates that the retrieval module — the core component of a RAG system — is either not implemented, not installed, or not on the Python path. No experimental results of any kind can be trusted until this is resolved and a clean end-to-end run is demonstrated. All metric claims in the proposal are currently hypothetical.

---

## 4. Ablation Completeness

### Current Ablation Structure

The proposal implies three ablation dimensions (graph re-ranking, temporal scoping, hallucination auditing) but does not specify a formal ablation protocol.

### Gaps

**Missing: Component Interaction Ablations**

The three novel components are not independent. Temporal scoping changes what documents are retrieved, which changes what the comorbidity graph re-ranks, which changes what the hallucination filter evaluates. Ablating one component while holding others fixed may produce misleading attributions.

- **Required:** Full factorial ablation (2³ = 8 conditions) with statistical testing of main effects and interaction terms.

**Missing: Retrieval Hyperparameter Ablation**

The proposal mentions that RAG hyperparameters function as operating point selectors (Hypothesis 1), but no ablation of chunk size, retrieval depth (top-k), similarity threshold, or embedding model is specified. These are not minor tuning decisions; they fundamentally alter what evidence reaches the generator.

**Missing: Generator Ablation**

No ablation of the generation component is proposed. Is BERT-family generation strictly better than GPT-family for this task? Is generation necessary at all, or does structured extraction from retrieved chunks suffice? The proposal assumes the answer without testing it.

**Missing: Negative Control**

No ablation tests what happens when the retrieval component is given irrelevant documents (e.g., notes from a different patient). A robust system should degrade gracefully and produce a low-confidence output. If it hallucinates confidently on irrelevant input, this is a critical safety failure that ablations should surface.

**Recommendation: Minimum Viable Ablation Table**

| Condition | Graph Re-rank | Temporal Scope | Hallucination Filter | Expected Role |
|---|---|---|---|---|
| Full system | ✓ | ✓ | ✓ | Primary result |
| No graph | ✗ | ✓ | ✓ | Isolates graph contribution |
| No temporal | ✓ | ✗ | ✓ | Isolates temporal contribution |
| No hallucination filter | ✓ | ✓ | ✗ | Isolates filter contribution |
| No graph + no temporal | ✗ | ✗ | ✓ | Standard RAG baseline |
| No graph + no filter | ✗ | ✓ | ✗ | Tests filter necessity |
| No temporal + no filter | ✓ | ✗ | ✗ | Tests temporal necessity |
| Naive RAG | ✗ | ✗ | ✗ | Floor baseline |

---

## 5. Reproducibility Assessment

### Current State: Poor

| Reproducibility Dimension | Status | Severity |
|---|---|---|
| Code executes end-to-end | **No** (import failure) | Critical |
| Data source specified | Not in provided context | Critical |
| Data preprocessing pipeline documented | Not mentioned | High |
| Random seeds fixed | Not mentioned | High |
| Comorbidity graph construction procedure specified | Conceptual only | High |
| Annotation protocol documented | Not mentioned | High |
| Compute environment specified | Not mentioned | Moderate |
| Hyperparameter ranges documented | Not mentioned | Moderate |
| Statistical testing procedure specified | Partial (McNemar's mentioned) | Moderate |

### Specific Reproducibility Failures

**The `retrievers` module is missing.** This is the most immediate issue. A RAG system with no retrievers module cannot be reproduced by anyone, including the original authors. Before any methodology audit is meaningful, this must be resolved.

**The comorbidity co-occurrence graph is described conceptually** ("diabetes → CKD → cardiovascular risk chains") but its construction is not specified. Is it derived from the training data? From published literature? From an external knowledge base (UMLS, Elixhauser weights)? Different construction choices produce structurally different graphs and therefore different retrieval behaviors. This is not a minor implementation detail.

**The temporal scoping mechanism is undefined.** How does the system determine what "active at time of surgery" means? Rule-based date parsing? A trained temporal relation extractor? A pre-existing tool (e.g., TimexNLP, SynTime)? Each choice has different error profiles and none is specified.

**No dataset is named.** MIMIC-III, MIMIC-IV, i2b2, or proprietary institutional data each have different access requirements, preprocessing conventions, and demographic distributions. Without naming the dataset, reproduction is impossible.

---

## 6. Specific Methodology Improvements Required

The following are ranked by severity and sequenced in the order they must be addressed.

### Priority 1: Make the System Run (Blocking Everything Else)

```
Action: Resolve ModuleNotFoundError for 'retrievers'
Verify: End-to-end pipeline executes on a single synthetic patient note
Deliverable: requirements.txt or environment.yml that produces a clean run
Timeline: Must precede any experimental design work
```

### Priority 2: Define the Evaluation Dataset and Annotation Protocol

- Name the dataset explicitly (MIMIC-IV recommended for reproducibility; requires PhysioNet credentialing)
- Define temporal split boundaries
- Specify gold-standard annotation procedure for: (a) comorbidity presence/absence, (b) temporal status (active/resolved/historical), (c) severity grading
- Establish inter-annotator agreement threshold (minimum κ > 0.7 for clinical NLP publication)
- Blind annotators to system outputs before annotation

### Priority 3: Implement the Baseline Suite

- Implement BM25 + ClinicalBERT reader as the minimum reproducible baseline
- Implement fine-tuned ClinicalBERT classifier (no retrieval) as the non-RAG baseline
- Confirm that all baselines train and evaluate on the same splits as the proposed system

### Priority 4: Define Primary and Secondary Metrics Formally

```
Primary metric: Per-class recall with clinical severity weighting
  - High-severity class recall weighted 3× in aggregate score
  - Justification: omission of high-severity comorbidity is categorically worse

Secondary metrics:
  - Temporal precision/recall (active-at-surgery conditions only)
  - Hallucination rate (ungrounded triple generation rate)
  - Commission/omission error ratio per RAG configuration

Statistical testing:
  - Multilabel McNemar-Bowker for paired error comparisons
  - Power analysis required before data collection (target: 80% power, α=0.05)
```

### Priority 5: Close the Comorbidity Graph Leakage Risk

- Specify graph construction source (must not overlap with test set)
- If derived from training data, enforce strict split before graph construction
- Document graph construction procedure in sufficient detail to reproduce

### Priority 6: Implement the Full Factorial Ablation

- Implement the 8-condition ablation table specified in Section 4
- Run all ablation conditions on the same test set
- Report interaction effects, not only main effects

### Priority 7: Add a Clinical Outcome Validity Check

- Retrospectively correlate system-extracted comorbidity profiles against documented perioperative complications (even a small n=50 chart review adds substantial validity)
- This does not require prospective deployment; it requires access to outcome data linked to the same patient notes
- Without this, the system's clinical validity is entirely undemonstrated regardless of NLP benchmark performance

---

## Summary Table

| Dimension | Current State | Minimum Required Action |
|---|---|---|
| Baseline fairness | No baselines implemented | 2×2×2 factorial baseline structure |
| Metric appropriateness | No metrics defined | Severity-weighted per-class recall as primary; triple-level hallucination as secondary |
| Data leakage | Multiple unmitigated risks | Temporal split; graph construction isolation; blind annotation |
| Ablation completeness | Conceptual only | 8-condition full factorial ablation |
| Reproducibility | Critical failure (import error) | Resolve environment; name dataset; document all procedures |
| Clinical validity | Entirely absent | Retrospective outcome correlation study |

**The single most important action is fixing the import error and running the pipeline end-to-end before any other methodology work proceeds. A methodology audit of a system that does not execute is necessarily auditing intentions, not experiments.**