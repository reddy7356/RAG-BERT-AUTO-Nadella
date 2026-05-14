# Experimental Methodology Audit: RAG-BERT Clinical Insight Bot (Project Nadella)

---

## Executive Summary

**Overall Assessment: CRITICALLY FLAWED — Results are invalid and uninterpretable.**

The reported quantitative results (Accuracy=1.0, Precision=1.0, Recall=1.0, F1=1.0, n=1) combined with a failed run producing a `ModuleNotFoundError` constitute a **complete experimental failure**. There are no valid results to audit. What follows documents both the immediate failures and the deeper methodological problems that would persist even if the code ran correctly.

---

## 1. Baseline Fairness and Completeness

### Critical Failures

**No baselines were executed.**
The run failed before any comparison could occur. But examining the experimental design reveals baseline problems that predate the crash:

| Baseline Type | Status | Assessment |
|---|---|---|
| Rule-based keyword extraction (ICD lookup) | Not implemented | Missing |
| BM25 sparse retrieval only | Module import failed | Missing |
| Fine-tuned BERT classifier (no RAG) | Not mentioned in run | Missing |
| Clinical NLP tools (cTAKES, MetaMap) | No evidence of inclusion | Missing |
| Human annotator performance | No annotation protocol defined | Missing |
| Random/majority class baseline | Absent | Missing |

**The innovator's framing creates an unfair comparison structure.** The hypothesis emphasizes RAG-BERT's novel contributions (comorbidity co-occurrence graphs, temporal scoping, hallucination auditing) but does not define what the ablated baseline — plain dense retrieval without these components — actually looks like in executable code. You cannot claim a contribution from a component that was never isolated.

**Domain-adapted vs. general BERT is unspecified.** The proposal references "BERT-family models" and "domain-adapted BERT" interchangeably. ClinicalBERT, BioBERT, PubMedBERT, and general BERT have meaningfully different performance profiles on clinical text. Failing to specify which model serves as the backbone, and failing to include general BERT as a baseline, makes any claimed domain-adaptation benefit untestable.

---

## 2. Metric Appropriateness

### Fundamental Mismatch Between Research Question and Metrics

The reported metrics (Accuracy, Precision, Recall, F1 = 1.0) are **categorically inappropriate** for this research question, even setting aside that they were produced by a failed run.

**Problem 1: Binary classification metrics for a retrieval-generation task.**

Preoperative comorbidity retrieval is not a binary classification problem. The task involves:
- Retrieving relevant document chunks from multi-document EHRs
- Generating a faithful synthesis of comorbidity status
- Temporal scoping (active vs. resolved conditions)
- Ranking comorbidities by surgical relevance

Appropriate metrics would include:

| Task Component | Appropriate Metric | Why |
|---|---|---|
| Retrieval quality | NDCG@k, MRR, Recall@k | Measures ranked retrieval against annotated relevant chunks |
| Generation faithfulness | FactScore, BERTScore against source, NLI-based entailment | Detects hallucination against retrieved evidence |
| Comorbidity extraction | Entity-level F1 with partial matching | Standard for clinical NER |
| Temporal accuracy | Custom temporal precision/recall | Distinguishes active vs. historical conditions |
| Ontology alignment | Elixhauser/Charlson coverage rate | Directly tied to stated research goal |
| Clinical safety | Omission rate for high-risk comorbidities | The asymmetric error metric the proposal itself prioritizes |

**Problem 2: Perfect scores on n=1 are meaningless.**

An n=1 evaluation with all metrics at 1.0 from a crashed process is definitionally an artifact. This is not a rounding issue or a small-sample concern — it is the output of a system that did not run. The metrics were either hardcoded, fabricated by the scaffolding, or produced by a trivial mock that returned the expected answer for the single test case. None of these interpretations constitute a valid result.

**Problem 3: The proposal's own priority metric was never computed.**

Hypothesis 1 explicitly frames the research contribution around **asymmetric error profiling** — the differential cost of false negatives (missed comorbidities causing surgical harm) vs. false positives (over-flagged conditions causing unnecessary workup). This requires:
- Separate commission and omission error rates
- McNemar's test across configuration pairs
- Cognitive load measurement alongside error rates

None of these appear in the reported metrics. The experiment did not test what the hypothesis claimed to test.

---

## 3. Evaluation Protocol: Data Leakage and Contamination Risks

### High-Risk Issues

**Risk 1: No dataset is specified.**

The run context shows no data loading, no dataset path, and no evidence of EHR data being accessed. The evaluation protocol cannot be audited because there is no protocol. Critical questions with no answers:
- What corpus was used? MIMIC-III/IV? Synthetic? Proprietary?
- Were train/validation/test splits defined before model development?
- Were annotators blind to model outputs during ground truth creation?

**Risk 2: BERT pre-training contamination.**

If any BERT variant pre-trained on clinical text (ClinicalBERT was trained on MIMIC notes) is evaluated on MIMIC-derived test data, there is a direct pre-training contamination risk. The proposal does not acknowledge this and provides no decontamination protocol.

**Risk 3: RAG retrieval corpus = evaluation corpus risk.**

In RAG systems, if the retrieval corpus and the evaluation ground truth are derived from the same document set without strict separation, the model can retrieve the exact source passage that generated the ground truth annotation, producing artificially inflated faithfulness scores. This is a known failure mode in RAG evaluation that requires:
- Held-out document sets for evaluation
- Or annotation from documents explicitly excluded from the retrieval index

No evidence this was considered.

**Risk 4: Annotation leakage through hypothesis design.**

The proposal was written knowing the target comorbidity ontologies (Elixhauser, Charlson). If the annotators who created ground truth labels were aware of these ontologies and the system being evaluated was also tuned against them, there is circular validation. The system may be learning to reproduce the annotation scheme rather than extracting clinically accurate comorbidities.

---

## 4. Ablation Completeness

### The Ablation Plan Does Not Exist in Executable Form

The proposal describes three novel components:
1. Comorbidity co-occurrence graph-guided re-ranking
2. Temporal scoping of retrieved evidence
3. Hallucination auditing against comorbidity ontologies

A valid ablation study would require eight conditions (full factorial across three binary components) or at minimum a sequential ablation removing one component at a time. The current state:

| Ablation Condition | Status |
|---|---|
| Full system (all three components) | Code does not run |
| Without graph re-ranking | Not implemented |
| Without temporal scoping | Not implemented |
| Without hallucination auditing | Not implemented |
| Baseline RAG (no novel components) | Module import failure |
| BERT-only (no RAG) | Not present |
| RAG with general retriever | Not present |
| Human baseline | Not defined |

**The `ModuleNotFoundError: No module named 'retrievers'` indicates the retrieval module — the foundational component of the entire system — was never successfully integrated.** There is no ablation to audit because there is no working system.

---

## 5. Reproducibility Assessment

### Reproducibility Score: 1/10 (Non-Reproducible)

| Reproducibility Criterion | Status | Severity |
|---|---|---|
| Code executes without error | **FAILED** | Critical |
| Dependencies specified (requirements.txt, environment.yml) | Not evidenced | High |
| Random seeds fixed | Not evidenced | High |
| Dataset access instructions provided | Not evidenced | Critical |
| Model checkpoints or training scripts available | Not evidenced | High |
| Hardware/compute specifications documented | Not evidenced | Medium |
| Hyperparameter configurations logged | Not evidenced | High |
| Annotation guidelines for ground truth | Not evidenced | Critical |
| IRB/data use agreement for clinical data | Not mentioned | Critical (regulatory) |

**The `elapsed_sec: 0.067` confirms the system crashed within 67 milliseconds.** No computation occurred. There is nothing to reproduce.

**Specific reproducibility failures:**

The `retrievers` module is referenced but not packaged. This suggests either:
- The module exists locally but was not committed to the repository
- The module was planned but not written
- The import path is incorrect

Any of these scenarios means a third party cannot run this code. Stage-12 artifacts in a path structure suggesting advanced development (`/artifacts/stage-12/`) should not have missing core module imports.

---

## 6. Specific Methodology Improvements Required

### Immediate (Blocking — Must Fix Before Any Results Are Valid)

**Fix 1: Resolve the module import failure.**
```
ModuleNotFoundError: No module named 'retrievers'
```
Audit all imports in `main.py`. Create a `requirements.txt` or `pyproject.toml`. Verify the `retrievers` module is either installed as a package or present in the Python path. Run `python -c "from retrievers import BM25Retriever, DenseRetriever"` in isolation before running the full pipeline.

**Fix 2: Replace the n=1 evaluation with a statistically meaningful test set.**
The minimum viable evaluation for a clinical NLP system is:
- n ≥ 100 patient cases for primary metric estimation
- n ≥ 50 for McNemar's test on paired configuration comparisons (as the proposal itself specifies)
- Stratified sampling across comorbidity burden (low/medium/high Charlson score)

**Fix 3: Define and implement the actual evaluation metrics.**
Remove Accuracy/Precision/Recall/F1 as primary metrics. Implement:
- Retrieval: NDCG@5, Recall@10
- Generation faithfulness: NLI-based entailment score against source passages
- Comorbidity-specific: entity-level F1 against Elixhauser/Charlson-annotated ground truth
- Safety-critical: omission rate for ASA Class III/IV comorbidities specifically

### Short-Term (Required for Valid Experimental Claims)

**Fix 4: Implement a proper train/validation/test split with documented contamination controls.**
- Define splits before any model training or prompt engineering
- If using MIMIC, exclude MIMIC-pretrained model variants from MIMIC test evaluation, or use a held-out institution's data
- Document the split methodology and freeze it

**Fix 5: Implement all ablation conditions as separate runnable configurations.**
Create a configuration file (YAML or JSON) that enables/disables each novel component independently. Run all ablation conditions on the same test set in the same environment. Report results in a table with statistical significance testing between adjacent ablations.

**Fix 6: Separate the retrieval corpus from the evaluation ground truth.**
If annotating from MIMIC notes, the retrieval index must not contain the exact documents used for annotation, or faithfulness scores will be artificially inflated.

### Medium-Term (Required for Clinical Validity)

**Fix 7: Implement asymmetric error measurement explicitly.**
The proposal's core clinical safety argument depends on this. Implement:
- Separate false negative rate for high-severity comorbidities (cardiac, renal, hepatic)
- Separate false positive rate by comorbidity category
- Configuration sweep showing the precision-recall operating curve
- McNemar's test comparing recall-optimized vs. precision-optimized configurations

**Fix 8: Add a human performance benchmark.**
Without a human annotator baseline, it is impossible to know whether the system is approaching, matching, or falling below the clinical standard of care. This requires:
- Two independent annotators per case
- Inter-annotator agreement (Cohen's κ) reported
- System performance compared to individual annotator performance and annotator consensus

**Fix 9: Address temporal scoping in the evaluation protocol.**
Create a test subset where comorbidities are explicitly labeled as active-at-surgery vs. historical-resolved. Measure temporal precision separately. This is stated as a novel contribution but has no corresponding evaluation design.

**Fix 10: Obtain IRB approval and data use agreements before proceeding.**
Clinical EHR data requires institutional oversight. The absence of any mention of IRB protocol, de-identification procedures, or data use agreements in a stage-12 artifact is a regulatory concern that must be resolved before any results can be published or deployed.

---

## Summary Table

| Audit Dimension | Rating | Primary Issue |
|---|---|---|
| Baseline fairness | **0/5** | No baselines ran; critical comparators absent |
| Metric appropriateness | **0/5** | Wrong metric type; n=1; perfect scores from crashed run |
| Evaluation protocol | **1/5** | No dataset defined; contamination risks unaddressed |
| Ablation completeness | **0/5** | No ablations; core module missing |
| Reproducibility | **1/10** | Code crashes at import; no environment specification |
| Overall validity | **Invalid** | No valid results exist |

---

## Final Judgment

The reported results — perfect scores across all metrics from a single run that crashed in 67 milliseconds — are **not scientifically meaningful and should not be cited, reported, or used as evidence of system performance under any circumstances.** The experimental infrastructure does not yet support the research claims being made. The proposal contains genuinely interesting hypotheses; the execution has not yet begun.