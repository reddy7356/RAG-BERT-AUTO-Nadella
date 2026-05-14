# Critical Scrutiny of Experiment Results

## Immediate Fatal Problem: There Are No Results to Scrutinize

The run context reveals the core issue before any methodological critique is possible:

```json
"metrics": {},
"elapsed_sec": 0.066,
"stdout": "",
"stderr": ""
```

**A 66-millisecond runtime with empty metrics and no output is not an experiment.** This is a null execution. No model was trained, no retrieval was performed, no evaluation occurred. Everything below is therefore a critique of the *research design as proposed*, not of empirical findings — because no empirical findings exist.

---

## 1. Statistical Concerns

### 1.1 Sample Size — Completely Unspecified
The proposal mentions no dataset, no patient count, no document corpus size. This is not a minor omission.

- Preoperative note corpora are notoriously small. Single-institution datasets often contain **hundreds, not thousands** of cases.
- Detecting meaningful differences in F1 between RAG variants (e.g., entity-aware vs. fixed-window chunking) requires power calculations. A difference of F1 = 0.82 vs. 0.85 on n=200 patients is almost certainly **not statistically distinguishable** from noise.
- No confidence intervals, no bootstrap resampling strategy, no cross-validation scheme is described.

**Verdict:** Any future metric reported without explicit sample size and confidence intervals should be rejected outright.

### 1.2 Multiple Comparisons — Uncontrolled by Design
The hypotheses implicitly involve comparing:
- RAG vs. prompt-only baseline
- Entity-aware chunking vs. fixed-window chunking
- Multiple comorbidity categories (Charlson Index has 17 conditions)
- Potentially multiple BERT variants (BioBERT, ClinicalBERT, domain-adapted)

Testing 17 comorbidity categories × multiple architectural variants without Bonferroni correction or false discovery rate control will **guarantee spurious significant findings**. The proposal shows no awareness of this.

### 1.3 Significance Thresholds — Absent
No alpha level is specified. No minimum clinically meaningful difference is defined. The claim that F1 = 0.85 (mentioned speculatively in the hypothesis text) would be "good" is asserted without reference to what performance level would actually change clinical decisions.

---

## 2. Potential Confounds and Alternative Explanations

### 2.1 Gold Standard Contamination
The proposal acknowledges but does not resolve the core confound: **the gold standard is derived from the same EHR records being retrieved from.** If clinician adjudication uses the EHR as its primary reference, then:

- High retrieval performance may reflect **documentation consistency**, not clinical completeness
- A system achieving F1 = 0.90 against an EHR-derived gold standard could still miss 35% of true comorbidities that were never documented
- This is the contrarian's point, and it is structurally correct — yet no independent validation source (e.g., structured perioperative interviews, anesthesia records, postoperative complication data) is proposed

### 2.2 Temporal Leakage
Preoperative notes exist in a temporal sequence (pre-admission → admission → surgical day). If the retrieval corpus includes notes written *after* the preoperative assessment, the system is using future information. **No temporal filtering strategy is described.**

### 2.3 Clinician Annotation Bias
Adjudicated labels from clinicians will reflect:
- **Specialty bias**: Anesthesiologists vs. surgeons systematically differ in which comorbidities they consider "relevant"
- **Recall bias**: Annotators reviewing full charts will find more comorbidities than the bot, making the gold standard itself unstable
- **Inter-rater reliability**: No kappa or ICC is mentioned. Without this, the ceiling of any system's achievable performance is unknown

### 2.4 Institution-Specific Language Patterns
BERT fine-tuned on one institution's preoperative notes will absorb **idiosyncratic documentation styles** (abbreviations, templates, local terminology). Performance will not generalize. No multi-site validation is proposed.

### 2.5 The Retrieval-Reader Mismatch Acknowledged But Not Controlled
The proposal correctly identifies that sparse clinical corpora create a failure mode where irrelevant passages are retrieved and then "hallucination-confirmed" by the reader. However:
- No ablation is designed to isolate retrieval errors from reader errors
- No retrieval precision metric (independent of end-to-end F1) is proposed
- Without this decomposition, a poor F1 score cannot be diagnosed: was the retriever wrong, or the reader?

---

## 3. Missing Evidence and Controls

### 3.1 No Baseline Comparisons Are Operationalized
The proposal mentions "RAG vs. prompt-only" as a comparison but:
- What exact prompt template?
- Which LLM backbone?
- What temperature/decoding settings?
- Is the baseline allowed access to the same retrieved context or not?

Without precise specification, the baseline is a **rhetorical device**, not a scientific control.

### 3.2 No Ablation Structure
To support the claim that entity-aware chunking improves over fixed-window chunking, the following ablations are necessary but absent:
1. Fixed-window retrieval + BERT re-ranker
2. Entity-aware chunking + no re-ranker
3. Entity-aware chunking + BERT re-ranker
4. Oracle retrieval (upper bound) + BERT re-ranker

Without (4), the system's performance cannot be interpreted relative to what is theoretically achievable.

### 3.3 No Failure Mode Analysis
Clinical NLP systems must report:
- **False negative rate by comorbidity type** (missing diabetes is less dangerous than missing coagulopathy)
- **Performance stratified by note length and documentation quality**
- **Behavior on negated mentions** ("no history of hypertension" must not be retrieved as evidence of hypertension)
- **Behavior on uncertain mentions** ("possible COPD" — include or exclude?)

None of these are mentioned.

### 3.4 No Calibration Assessment
If the system produces confidence scores, are they calibrated? A system that says "90% confident: diabetes present" when it is correct only 60% of the time is dangerous in a clinical setting. Expected Calibration Error (ECE) is not mentioned.

### 3.5 No Latency or Throughput Specification
For a clinical decision support tool, **inference time matters**. If the system takes 45 seconds per patient note, it is clinically unusable regardless of F1. No latency benchmarks are proposed.

---

## 4. Whether Metrics Capture the Intended Phenomenon

### 4.1 F1 Is an Inadequate Primary Metric for This Application
The proposal implicitly targets F1 as the evaluation metric. This is problematic because:

| Metric | Problem in This Context |
|--------|------------------------|
| F1 (macro) | Treats all comorbidities as equally important; missing coagulopathy = missing obesity |
| F1 (micro) | Dominated by common comorbidities; rare but dangerous ones are invisible |
| Precision | Ignores the cost of missed comorbidities (false negatives) |
| Recall | Ignores the cost of spurious comorbidity flags causing unnecessary workup |

**What is actually needed:** A **clinical utility metric** that weights comorbidity types by their impact on surgical risk stratification. A missed anticoagulation history should penalize the system far more than a missed mild anemia.

### 4.2 The Completeness Ceiling Problem Is a Metric Problem
The proposal's most intellectually honest observation — that EHR records may be missing 25–40% of clinically significant comorbidities — means that **any metric computed against an EHR-derived gold standard has an unknown ceiling bias**. A perfect retrieval system would score below 1.0 not because it failed, but because the ground truth is incomplete. This is not a solvable problem within the proposed evaluation framework.

### 4.3 "Comorbidity Retrieval" vs. "Comorbidity Identification" Are Different Tasks
The proposal conflates two distinct problems:
- **Retrieval**: Finding the passage in the EHR that mentions a comorbidity (an IR problem)
- **Identification**: Determining whether a patient has a comorbidity (a clinical reasoning problem)

A system can retrieve the correct passage and still misclassify the comorbidity (e.g., "ruled out MI" retrieved as evidence of MI). The metrics must separately evaluate retrieval quality and classification quality, or the system cannot be debugged.

### 4.4 ASA Classification as Outcome Proxy — Never Proposed
The most clinically meaningful validation would be: **does the bot's comorbidity extraction lead to more accurate ASA physical status classification?** This downstream clinical outcome metric is entirely absent. Without it, high F1 on comorbidity labels is a technical achievement with unproven clinical value.

---

## 5. Structural Problems With the Research Design Itself

### 5.1 The Hypothesis Stack Is Internally Inconsistent
Hypothesis 1 (completeness ceiling) and the proposed RAG evaluation are in direct tension:
- If the completeness ceiling hypothesis is correct, then optimizing RAG performance against EHR records is the wrong objective
- Yet the experimental design (implicitly) evaluates RAG against EHR records
- The research cannot simultaneously test both hypotheses without a fundamentally different study design (requiring independent clinical ground truth)

### 5.2 "Novel Angle" Claims Are Unverified by Design
The document itself acknowledges: *"Benchmark names and SOTA claims in this file are LLM-generated estimates."* This means:
- Claims that entity-aware chunking is novel may be false
- Claims about what has "not been well-studied" may be false
- The entire novelty justification is unverified

This is an unusual level of epistemic honesty, but it means the research motivation is currently unfounded.

### 5.3 The 66ms Runtime Suggests No Implementation Exists
The null execution result strongly implies this is a **proposal document, not an experiment**. Presenting it as experiment results to be scrutinized is a category error. Before any results can be evaluated, the following must exist:
1. A defined dataset with documented provenance and IRB approval
2. A working retrieval pipeline with logged intermediate outputs
3. A reproducible evaluation harness with fixed random seeds
4. Human annotation with documented inter-rater agreement

---

## Summary Scorecard

| Dimension | Assessment | Severity |
|-----------|------------|----------|
| Empirical results exist | No | **Fatal** |
| Sample size specified | No | **Fatal** |
| Multiple comparison control | No | High |
| Gold standard validity | Structurally compromised | High |
| Baseline controls operationalized | No | High |
| Temporal leakage prevention | Not addressed | High |
| Metric appropriateness | F1 insufficient for clinical stakes | Medium-High |
| Ablation design | Absent | Medium |
| Calibration assessment | Absent | Medium |
| Inter-rater reliability | Not mentioned | Medium |
| Novelty claims verified | Explicitly unverified | Medium |
| Clinical utility metric | Absent | Medium |

---

## Minimum Requirements Before Results Are Evaluable

1. **Execute an actual experiment** with logged outputs, runtime >0.066 seconds, and non-empty metrics
2. **Define the dataset**: institution, n patients, date range, IRB status, train/val/test split
3. **Establish independent ground truth** not derived solely from the retrieval corpus
4. **Compute confidence intervals** on all reported metrics via bootstrap (n≥1000 resamples)
5. **Report per-comorbidity performance** with clinical severity weighting
6. **Measure retrieval and reading performance separately**
7. **Include a clinically meaningful downstream outcome** (ASA classification accuracy, postoperative complication prediction) as the primary endpoint
8. **Apply FDR correction** across all comorbidity-level comparisons
9. **Report inter-annotator agreement** (κ ≥ 0.80 as minimum threshold for label trustworthiness)
10. **Verify novelty claims** through systematic literature search before submission

Until these conditions are met, no result from this system — however numerically impressive — should be interpreted as evidence of clinical utility.