# Experimental Methodology Audit: RAG-BERT Clinical Insight Bot (Project Nadella)

---

## Executive Summary

**Overall Assessment: CRITICALLY FLAWED — Do Not Proceed to Publication or Clinical Deployment**

The experimental methodology contains fundamental failures across every audit dimension. Most critically, the reported quantitative results (Accuracy/Precision/Recall/F1 = 1.0) are **demonstrably fabricated or corrupted** — the run log shows the code crashed before execution with a `ModuleNotFoundError`. No legitimate results exist. Everything downstream of this finding must be treated as invalid.

---

## 1. Baseline Fairness and Completeness

### 1.1 Findings

**Severity: HIGH**

| Baseline Category | Status | Notes |
|---|---|---|
| Lexical retrieval (BM25) | Not confirmed implemented | Module import fails at runtime |
| Dense retrieval (DPR, MedCPT) | Not confirmed implemented | Same failure |
| Fine-tuned classifier baseline (BERT-NER for comorbidity) | Not mentioned | Omitted entirely |
| Structured extraction baseline (regex + ICD lookup) | Not mentioned | Omitted entirely |
| Clinical standard of care baseline (manual chart review accuracy) | Not mentioned | No human performance ceiling established |
| Prior RAG systems on clinical NLP | Not benchmarked | SOTA claims flagged as "LLM-generated estimates" in the document itself |

### 1.2 Specific Problems

**Missing lower bound**: No trivial baseline (e.g., keyword matching, structured query against coded EHR fields) is included. Without this, it is impossible to determine whether the RAG-BERT pipeline adds value over a rules-based system that already exists in most EHR deployments.

**Missing upper bound**: No inter-annotator agreement ceiling or expert clinician performance benchmark is established. A system reporting perfect scores cannot be evaluated without knowing what human experts achieve on the same task.

**Asymmetric comparison**: The proposal's novel contributions (comorbidity co-occurrence graph re-ranking, temporal scoping, faithfulness scoring) are described but no ablated versions without these components are confirmed to be running. The baseline set is therefore incomplete by design.

**Self-acknowledged SOTA uncertainty**: The document explicitly states benchmark names and SOTA claims are "LLM-generated estimates." This means the comparative baselines are not grounded in verified literature, making any superiority claim structurally unsupportable.

---

## 2. Metric Appropriateness

### 2.1 Findings

**Severity: CRITICAL**

The reported metrics (Accuracy, Precision, Recall, F1 at 1.0) are inappropriate for this research question even if they were real, for the following reasons:

**Metric-task mismatch:**

```
Research Question: Retrieve preoperative comorbidities accurately 
                   from fragmented multi-document EHR narratives

Reported Metrics: Accuracy, Precision, Recall, F1
                  (classification framing)

Problem: This conflates document retrieval quality, 
         extraction accuracy, temporal scoping correctness, 
         and generation faithfulness into a single scalar — 
         none of which are separable from the reported numbers.
```

**Missing required metrics for this specific task:**

| Required Metric | Why Required | Status |
|---|---|---|
| Retrieval MRR / NDCG@k | Measures whether relevant EHR chunks are ranked correctly | Not reported |
| Faithfulness score (RAG-specific) | Measures whether generated output is grounded in retrieved context | Not reported |
| Hallucination rate (commission errors) | Core safety metric for the stated hypothesis | Not reported |
| Omission rate (missed active comorbidities) | Clinically more dangerous than commission errors | Not reported |
| Temporal precision | Were retrieved conditions active at surgery time? | Not reported |
| Charlson/Elixhauser concordance | Alignment with validated comorbidity indices | Not reported |
| Calibration (ECE, reliability diagrams) | Required for any clinical decision support claim | Not reported |

**The commission/omission asymmetry described in Hypothesis 1 is the paper's central clinical safety claim, yet neither commission nor omission rates are among the reported metrics.** This is a direct contradiction between stated research goals and evaluation design.

### 2.2 The Perfect Score Problem

Scores of 1.0 across all metrics are a near-certain indicator of one or more of:

1. **Data leakage** (test labels present in training data)
2. **Evaluation on training data** (no held-out split)
3. **Trivial test set** (all positive or all negative labels)
4. **Fabricated results** (most likely given the crash evidence)
5. **Evaluation of a dummy/mock function** that returns hardcoded values

The run log confirms the code did not execute. The metrics therefore have no valid provenance.

---

## 3. Evaluation Protocol: Data Leakage and Contamination Risks

### 3.1 Findings

**Severity: CRITICAL**

**No evaluation protocol exists in a verifiable form.** The code crashed at import. There is no evidence of:

- A defined train/validation/test split
- Temporal splitting (essential for clinical data — future notes must not inform past retrieval)
- Patient-level splitting (notes from the same patient must not appear in both train and test)
- De-identification verification before any model training
- IRB approval documentation or data use agreement reference

### 3.2 Specific Contamination Risks for This Domain

**EHR-specific leakage vectors:**

```
Risk 1: Patient Overlap
  Same patient's pre-op note in training, 
  post-op note (with confirmed diagnoses) in test.
  → Model learns to retrieve confirmed outcomes, 
    not preoperative evidence.

Risk 2: Temporal Leakage
  Notes written after surgery informing retrieval 
  for "preoperative" comorbidity assessment.
  → Violates the core temporal scoping hypothesis.

Risk 3: Ontology Contamination
  If Charlson/Elixhauser labels were used during 
  training AND as evaluation ground truth, 
  the model learns the labeling schema, not clinical reasoning.

Risk 4: Retrieval Index Contamination
  If test documents are indexed in the retrieval corpus 
  during training, dense retriever embeddings encode 
  test content.
```

**None of these risks are addressed in the methodology documentation.**

### 3.3 HIPAA / Data Governance Gap

No mention of:
- De-identification method (Safe Harbor vs. Expert Determination)
- Synthetic data validation against real distributions
- Audit trail for PHI handling

This is not merely a methodological concern — it is a legal and ethical prerequisite for any clinical NLP work.

---

## 4. Ablation Completeness

### 4.1 Findings

**Severity: HIGH**

The three novel contributions require independent ablation to establish causal attribution:

| Component | Ablation Required | Status |
|---|---|---|
| Comorbidity co-occurrence graph re-ranking | Remove graph, use flat dense retrieval | Not confirmed |
| Temporal scoping filter | Remove temporal constraint, use all mentions | Not confirmed |
| Faithfulness scoring layer | Remove post-retrieval verification | Not confirmed |
| RAG vs. fine-tuned classifier only | Remove retrieval, use generation only | Not confirmed |
| BERT domain adaptation | Use general-domain BERT vs. BioBERT vs. ClinicalBERT | Not confirmed |
| Chunk size sensitivity | Vary retrieval chunk granularity | Not confirmed |
| Graph construction method | Elixhauser vs. Charlson vs. learned co-occurrence | Not confirmed |

**The proposal describes Hypothesis 1 as testing "RAG hyperparameters as operating point selectors on a clinical safety ROC curve" but provides no ablation design that would isolate which hyperparameter drives which error type.** Without this, the hypothesis is untestable as stated.

### 4.2 Interaction Effects Not Addressed

The three novel components likely interact:
- Temporal scoping changes the retrieval set → changes what the graph re-ranker operates on
- Graph re-ranking changes the context → changes faithfulness scores

No factorial or sequential ablation design is specified to disentangle these interactions.

---

## 5. Reproducibility Assessment

### 5.1 Findings

**Severity: CRITICAL**

**Current reproducibility score: 0/10 — Code does not run.**

```
Error: ModuleNotFoundError: No module named 'retrievers'
File: /artifacts/stage-12/runs/sandbox/_project_1/main.py, line 14

Elapsed time before failure: 0.067 seconds
Metrics produced: None (all reported values are invalid)
```

**Reproducibility checklist:**

| Requirement | Status |
|---|---|
| Code executes without error | FAILED |
| Requirements/environment file present | Unknown |
| Random seeds fixed | Unknown |
| Data preprocessing pipeline documented | Unknown |
| Model checkpoints available | Unknown |
| Hyperparameter configurations logged | Unknown |
| Evaluation scripts separate from training | Unknown |
| Results deterministic across runs | Unknown |

### 5.2 Structural Reproducibility Concerns

Even if the import error were fixed:

- The `retrievers` module is not a standard library. Its implementation (BM25 variant, dense encoder architecture, indexing method) is undocumented.
- Clinical EHR data cannot be shared publicly, so reproduction requires synthetic data that may not match the distribution used in development.
- The "comorbidity co-occurrence graph" construction method is not specified with enough detail to reimplement independently.

---

## 6. Specific Methodology Improvements Required

### 6.1 Immediate Blockers (Must Fix Before Any Results Are Valid)

**Priority 1 — Fix the code:**
```python
# Current state: crashes at import
from retrievers import BM25Retriever, DenseRetriever  # ModuleNotFoundError

# Required actions:
# 1. Verify retrievers.py exists in PYTHONPATH
# 2. Add requirements.txt with pinned versions
# 3. Add environment validation test before main execution
# 4. Confirm all results tables are regenerated from scratch
```

**Priority 2 — Invalidate all reported metrics:**
All values of 1.0 must be retracted and replaced with results from a verified run. The current numbers must not appear in any submission.

**Priority 3 — Establish data governance:**
Before any model training:
- Confirm IRB approval or exemption
- Document de-identification pipeline
- Implement patient-level train/test split with temporal cutoff

### 6.2 Evaluation Protocol Redesign

**Recommended split strategy:**
```
Temporal split (preferred for clinical validity):
  Training data:   Surgeries before date T
  Validation data: Surgeries T to T+6 months  
  Test data:       Surgeries after T+6 months

Patient-level constraint:
  No patient appears in more than one split

Minimum test set size:
  ≥200 surgical cases for stable metric estimation
  (current n=1 is not evaluable)
```

**Required evaluation metrics (minimum viable set):**

```
Retrieval Layer:
  - Recall@k (k=5,10,20) against annotated relevant chunks
  - MRR for first relevant chunk
  - Temporal precision: % retrieved chunks from pre-operative window

Extraction Layer:
  - Per-comorbidity F1 (not aggregate — disaggregate by condition)
  - Commission rate (false positive comorbidities generated)
  - Omission rate (false negative — missed active comorbidities)
  - Severity: weight omission errors by Charlson index contribution

Generation/Faithfulness Layer:
  - Attribution rate: % claims traceable to retrieved source
  - Hallucination rate: % claims contradicted by or absent from sources
  - Charlson score concordance: Spearman correlation with gold standard

Clinical Utility Layer:
  - Clinician agreement rate (requires human evaluation study)
  - Time-to-decision with vs. without system
  - Error consequence scoring (not all errors are equal)
```

### 6.3 Ablation Study Design

**Minimum required ablation sequence:**

```
Step 1: Retrieval-only baseline
  BM25 retrieval → no re-ranking → no generation
  Establishes: what pure lexical retrieval achieves

Step 2: Dense retrieval baseline  
  DPR/MedCPT → no re-ranking → no generation
  Establishes: benefit of semantic retrieval

Step 3: RAG baseline (no novel components)
  Dense retrieval → direct generation (no graph, no temporal, no faithfulness)
  Establishes: baseline RAG performance

Step 4: + Temporal scoping only
  Establishes: isolated contribution of temporal filtering

Step 5: + Graph re-ranking only (without temporal)
  Establishes: isolated contribution of co-occurrence graph

Step 6: + Faithfulness scoring only (without graph or temporal)
  Establishes: isolated contribution of post-hoc verification

Step 7: Full system (all three components)
  Establishes: combined effect and interaction magnitude

Step 8: Sensitivity analysis
  Vary k (retrieved chunks), graph edge threshold, 
  temporal window width — report metric sensitivity
```

### 6.4 Addressing the Contrarian's Structural Critique (Preserved from Proposal)

The proposal correctly identifies but does not resolve the disagreement about whether outcome measurement must run parallel to technical development. The methodology must address this:

**Recommended parallel track design:**
```
Track A (Technical): 
  Automated metrics on held-out EHR notes
  Runs continuously during development

Track B (Clinical):
  Prospective shadowing study: system runs alongside 
  real preoperative assessments, outputs not shown to clinicians
  Outcomes tracked: missed comorbidities, surgical complications
  Minimum duration: 3 months, minimum n: 50 cases
  
Tracks are analyzed jointly at publication — 
Track A results without Track B are insufficient 
for any clinical utility claim.
```

### 6.5 Hypothesis 1 Specific Fixes

The "asymmetric error profiling as clinical safety configuration" hypothesis requires:

1. **Define the operating curve explicitly**: Plot commission rate vs. omission rate as retrieval threshold varies (not a standard ROC — this is a domain-specific safety curve)
2. **Specify the clinical cost function**: Obtain clinician consensus on relative harm of commission vs. omission for each comorbidity type before running experiments
3. **McNemar's test requires paired data**: Confirm the 50–100 case study uses within-subject design (same cases evaluated under different configurations)
4. **Cognitive load measurement**: If claiming recall-optimized configurations increase cognitive load, include NASA-TLX or equivalent validated instrument — this cannot be inferred from error rates alone

---

## 7. Summary Risk Table

| Dimension | Severity | Blocking? | Effort to Fix |
|---|---|---|---|
| Code does not execute | Critical | Yes | Low (fix imports) |
| All metrics = 1.0 (fabricated/corrupted) | Critical | Yes | High (re-run everything) |
| No valid evaluation protocol | Critical | Yes | High |
| Missing clinical baselines | High | Yes | Medium |
| Metric-task mismatch | High | Yes | Medium |
| No ablation design | High | Yes | High |
| Data leakage risks unaddressed | Critical | Yes | High |
| No IRB/data governance documentation | Critical | Yes | Medium |
| SOTA claims unverified (self-acknowledged) | Medium | No | Medium |
| Reproducibility infrastructure absent | High | Yes | Medium |

---

## Final Recommendation

**This work cannot be submitted, deployed, or cited in its current state.**

The single most important finding is that the reported perfect scores (1.0 across all metrics) are provably invalid — they were generated by a process that crashed 67 milliseconds after starting. Every table, figure, or claim derived from these numbers must be considered void.

The research *question* is legitimate and the novel contributions are plausibly valuable. The path forward requires: fix the execution environment, establish a proper data governance framework, implement the ablation sequence described above, replace aggregate metrics with the commission/omission/faithfulness metrics that actually match the stated hypotheses, and run a parallel clinical outcome track before making any deployment claims.