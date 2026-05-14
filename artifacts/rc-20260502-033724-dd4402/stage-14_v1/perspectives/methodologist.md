# Experimental Methodology Audit: RAG-BERT for Preoperative Comorbidity Retrieval

---

## Executive Summary

This research proposal contains genuinely interesting ideas but has **critical methodological gaps** that would prevent meaningful scientific conclusions if the experiments were run as currently implied. The core problem: the proposal conflates system design with experimental design. Novel angles are identified, hypotheses are articulated, but the actual experimental apparatus — how claims will be tested, against what, measured how — is either absent or underspecified to the point of being untestable. Several gaps represent fundamental validity threats, not minor refinements.

---

## 1. Baseline Fairness and Completeness

### 1.1 Missing Baselines

**Critical gap.** No concrete baseline set is specified. For a retrieval-augmented comorbidity extraction system, a complete and fair baseline suite must include:

| Baseline Tier | Required Comparisons | Status |
|---|---|---|
| Rule-based floor | Regex/dictionary over ICD-9/10 codes, Charlson keyword lists | Not mentioned |
| Classical NLP | cTAKES, MetaMap, QuickUMLS for comorbidity NER | Not mentioned |
| Fine-tuned BERT without RAG | BioBERT, ClinicalBERT, PubMedBERT on same task | Implied but unspecified |
| Prompt-only LLM | GPT-4/Claude on raw note text | Referenced obliquely |
| RAG without domain adaptation | Off-the-shelf dense retriever + BERT reader | Partially implied |
| Human clinician performance | Required for clinical validity claims | Absent |

**The specific failure mode:** The proposal mentions "RAG-vs-prompt comparison" from the pragmatist perspective but does not commit to it as a required experimental condition. Without the rule-based and classical NLP baselines, the system could underperform cTAKES — a 15-year-old tool — and the paper would not detect this.

### 1.2 Baseline Configuration Fairness

No specification of how baselines will be tuned. If the proposed system receives task-specific fine-tuning but baselines are applied zero-shot, any performance advantage is confounded. The audit requires:

- Equivalent fine-tuning compute budgets across comparable baselines
- Same train/validation/test splits for all models
- Hyperparameter search documented for all conditions, not just the proposed system

**Recommendation:** Pre-register a baseline fairness protocol specifying tuning budget, data access, and evaluation conditions for every comparison system before any experiments run.

---

## 2. Metric Appropriateness

### 2.1 Primary Metric Selection Problem

The proposal references F1 in passing ("F1 = 0.85") but never formally specifies which metrics are primary, which are secondary, and what the decision threshold is. For preoperative comorbidity retrieval, metric choice carries direct clinical stakes:

**Recall vs. Precision asymmetry:** Missing a comorbidity (false negative) in a preoperative context — e.g., failing to flag uncontrolled diabetes before a cardiac procedure — has asymmetric harm compared to a false positive. A system optimized for F1 at the 0.5 threshold may be clinically dangerous even at high aggregate performance.

**Required metric specification:**

```
Primary clinical metric:    Recall at high-precision operating points
                            (e.g., Recall @ Precision ≥ 0.90)
Secondary aggregate metric: Macro-F1 across Charlson categories
Retrieval-specific metric:  MRR, NDCG@k for retrieval component isolation
Faithfulness metric:        Faithfulness score (RAGAS or equivalent)
                            to address the hallucination concern raised
Completeness metric:        Coverage against independent clinical audit
                            (directly required by Hypothesis 1)
```

### 2.2 The Completeness Ceiling Problem Is Methodologically Unaddressed

Hypothesis 1 — the most intellectually important hypothesis in the proposal — claims that EHR completeness is the primary dependent variable. But no metric for measuring this is specified. You cannot test a hypothesis about documentation ecology without:

- A ground truth source **independent of the EHR** (e.g., structured anesthesiologist interview, post-op chart review, linked problem list from a different institution)
- A completeness rate metric (proportion of clinically present comorbidities captured in source documents)
- A stratification by comorbidity type and documentation context

Without this, Hypothesis 1 is a philosophical observation, not a testable claim.

### 2.3 Aggregate vs. Per-Category Metrics

Charlson Comorbidity Index covers 17 distinct categories with very different base rates (diabetes ~15% vs. AIDS ~0.3% in surgical populations). Macro-averaged F1 across categories will be dominated by common conditions. The proposal must specify:

- Per-category performance reporting
- Handling of rare-category evaluation instability (categories with <30 test instances should be flagged)
- Whether the system is evaluated on detection (binary: present/absent) or severity grading

---

## 3. Evaluation Protocol: Data Leakage and Contamination Risks

### 3.1 Gold Standard Construction — High Risk

The proposal does not specify how the gold standard is constructed. This is the single highest-risk methodological gap. Possible contamination vectors:

**Annotation contamination:** If annotators use the EHR's problem list or ICD codes (which may themselves be generated by NLP tools) as reference, the gold standard circularly validates the same documentation the system retrieves from. The contrarian's point about undocumented comorbidities is precisely this failure.

**Temporal leakage:** Preoperative notes have a defined temporal boundary. If the gold standard is constructed using post-operative diagnoses, surgical reports, or discharge summaries, the evaluation measures a different task than what the system will do in deployment (prospective retrieval from pre-op notes only).

**Annotator expertise leakage:** If clinician annotators are given the EHR in full (including problem lists, medication records, prior notes) while the system only sees the preoperative note, the evaluation is measuring against a privileged reference that the deployed system cannot match.

**Required protocol:**
```
Gold standard must specify:
  - Source documents available to annotators (pre-op note only vs. full chart)
  - Annotator qualifications and blinding conditions
  - Adjudication process for disagreements (minimum 2 annotators + tiebreaker)
  - Inter-annotator agreement threshold (κ ≥ 0.75 minimum for clinical NLP)
  - Temporal cutoff (no post-operative information)
```

### 3.2 Retrieval Corpus Contamination

The RAG component retrieves from a document corpus. If that corpus includes documents from the same patients as the test set (e.g., prior admission notes for test-set patients), the retriever has privileged access to patient history. This must be:

- Patient-level rather than document-level train/test splitting
- Verified that the retrieval index contains no documents from test-set patients

### 3.3 BERT Fine-Tuning Data Contamination

If domain-adapted BERT is fine-tuned on clinical notes from the same institution as the test set, the model learns institution-specific documentation patterns. This threatens external validity and may inflate performance versus deployment at a different site. The protocol must specify:

- Whether fine-tuning data is from the same institution as test data
- If yes, whether patient-level splits were enforced
- Cross-institutional validation as a required (not optional) experiment

### 3.4 Benchmark Name Warning

The proposal explicitly flags that "Benchmark names and SOTA claims in this file are LLM-generated estimates." This is an important disclosure. Any comparison to published benchmarks (e.g., i2b2 2008 obesity challenge, n2c2 comorbidity tasks) must use verified numbers from the original papers, not LLM-recalled figures. The F1 = 0.85 figure cited has no attribution and must not appear in any experimental comparison.

---

## 4. Ablation Completeness

### 4.1 Required Ablation Structure

The proposal's core technical contribution has three novel components: (1) comorbidity-entity-aware chunking, (2) domain-adapted BERT re-ranking, (3) the RAG architecture itself. No ablation plan is specified. A complete ablation requires:

```
Full system:           RAG + entity-aware chunking + domain-adapted BERT
Ablation A:            RAG + entity-aware chunking + generic BERT
                       (isolates domain adaptation contribution)
Ablation B:            RAG + fixed-window chunking + domain-adapted BERT
                       (isolates chunking strategy contribution)
Ablation C:            RAG + fixed-window chunking + generic BERT
                       (isolates RAG architecture contribution)
Ablation D:            No RAG + domain-adapted BERT (reader only)
                       (isolates retrieval contribution)
Ablation E:            Retriever only, no re-ranking
                       (isolates BERT re-ranking contribution)
```

Without this structure, the paper cannot attribute performance to any specific design choice.

### 4.2 Chunking Strategy Ablation — Specific Gap

The "comorbidity-entity-aware chunking" is presented as a key novel contribution. The ablation must test multiple chunking strategies, not just entity-aware vs. fixed-window:

- Fixed-window (256, 512 tokens)
- Sentence-boundary chunking
- Section-boundary chunking (using clinical note section headers)
- Entity-aware chunking (proposed)
- Hybrid (section + entity)

Without this granularity, the chunking contribution cannot be isolated from section-structure effects that would exist regardless of entity awareness.

### 4.3 Retrieval Failure Mode Analysis — Required

The proposal identifies a specific failure mode: "retrieval-reader mismatch in low-document-density settings." This is a genuine and important hypothesis. But no experiment is designed to characterize it. Required:

- Retrieval precision at k (P@k) as a function of note length/density
- Error analysis categorizing failures as retrieval errors vs. reader errors
- Calibration analysis: does BERT confidence correlate with retrieval quality?

---

## 5. Reproducibility Assessment

### 5.1 Current Reproducibility Score: Low

| Reproducibility Dimension | Status | Severity |
|---|---|---|
| Dataset specification | Not specified | Critical |
| Model architecture details | Not specified | Critical |
| Hyperparameter ranges | Not specified | Critical |
| Random seed handling | Not mentioned | High |
| Hardware/compute requirements | Not mentioned | Medium |
| Code availability commitment | Not mentioned | High |
| Statistical significance testing | Not mentioned | High |

### 5.2 Dataset Specification Gap

No dataset is named. Clinical NLP reproducibility requires specifying:

- **Public datasets:** i2b2/n2c2 challenge datasets, MIMIC-III/IV (with required DUA compliance)
- **Private datasets:** IRB protocol number, institution, de-identification method, approximate size, patient demographics, surgical procedure types, date range
- **Split strategy:** Patient-level stratified splits with random seed; sizes for train/validation/test

The absence of any dataset specification means the research cannot be reproduced and cannot be peer-reviewed for data validity.

### 5.3 Statistical Validity

No mention of:
- Confidence intervals on reported metrics
- Statistical significance tests (McNemar's test for classification comparison, bootstrap CI for F1)
- Multiple comparison correction if testing across 17 Charlson categories
- Sample size justification (power analysis for detecting the minimum clinically meaningful difference)

A system showing F1 = 0.82 vs. 0.85 with n=200 test cases has overlapping confidence intervals. The proposal must specify minimum detectable effect size and required sample size before data collection.

### 5.4 Compute and Inference Reproducibility

Clinical deployment context requires specifying:
- Inference latency benchmarks (is real-time use feasible?)
- Whether results change with different GPU/CPU configurations (floating point determinism)
- Model checkpoint availability

---

## 6. Specific Methodology Improvements Required

### Priority 1 — Blocking Issues (Must Resolve Before Any Experiments)

**P1.1: Define and validate the gold standard independently of the EHR.**
Commission a prospective structured clinical interview study (minimum 100 patients) where an anesthesiologist elicits comorbidities independently of EHR review, then compare against EHR-extracted comorbidities. This directly tests Hypothesis 1 and provides the completeness ceiling measurement. Without this, the most important hypothesis is untestable.

**P1.2: Specify the dataset with IRB approval or public dataset selection.**
Name the dataset, provide split sizes, confirm patient-level splitting, and verify no test-set contamination in the retrieval corpus.

**P1.3: Define the primary metric with clinical justification.**
Commit to Recall @ Precision ≥ X as the primary metric, where X is determined by clinical risk tolerance consultation with surgical/anesthesiology collaborators. Document this decision before seeing any results.

### Priority 2 — High Impact (Required for Valid Claims)

**P2.1: Implement the full ablation structure** as specified in Section 4.1 before reporting any system-level results.

**P2.2: Add rule-based and classical NLP baselines** (cTAKES, MetaMap) with equivalent evaluation conditions. If the proposed system does not outperform cTAKES on recall, the contribution claim requires revision.

**P2.3: Conduct cross-institutional validation** on at least one external dataset (MIMIC if primary data is institutional, or vice versa). Single-institution results in clinical NLP are insufficient for generalizability claims.

**P2.4: Implement inter-annotator agreement measurement** with a minimum of two independent clinical annotators and report κ before using the gold standard for any evaluation.

### Priority 3 — Methodological Rigor

**P3.1: Pre-register the experimental protocol** (OSF or ClinicalTrials.gov for clinical AI studies) before running experiments. This prevents post-hoc metric selection and threshold tuning.

**P3.2: Conduct error analysis stratified by** (a) comorbidity category, (b) note length, (c) documentation style (structured vs. narrative), and (d) retrieval quality. Aggregate metrics will mask systematic failures in rare but high-stakes categories.

**P3.3: Report calibration metrics** (expected calibration error, reliability diagrams) for the BERT re-ranker. A clinical decision support tool must have reliable confidence scores, not just accurate point predictions.

**P3.4: Address the hallucination characterization experiment** explicitly. The proposal identifies hallucinate-confirmation as a failure mode but proposes no experiment to measure its rate. Implement a faithfulness evaluation using RAGAS or manual review of a random sample of retrieved-and-confirmed comorbidities, checking whether the retrieved passage actually supports the assertion.

---

## Summary Risk Matrix

| Issue | Validity Threat | Severity | Blocking? |
|---|---|---|---|
| No gold standard specification | Internal validity | Critical | Yes |
| No dataset specification | Reproducibility | Critical | Yes |
| Metric not pre-specified | Construct validity | Critical | Yes |
| No rule-based baselines | Baseline fairness | High | Yes |
| Temporal leakage risk | Internal validity | High | Yes |
| No ablation plan | Construct validity | High | No |
| No cross-institutional test | External validity | High | No |
| No IAA measurement | Internal validity | High | No |
| No statistical significance | Reproducibility | Medium | No |
| Unverified benchmark claims | External validity | Medium | No |

The proposal is intellectually sound in its problem framing but is not yet an experimental design — it is a research agenda. The transition from agenda to executable methodology requires resolving all three blocking issues before any compute resources are allocated.