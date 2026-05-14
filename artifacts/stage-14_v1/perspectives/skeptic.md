# Critical Scrutiny of Experiment Results

## Executive Summary

**There are no results to scrutinize.** The run failed at import time with a `ModuleNotFoundError` before a single line of experimental logic executed. Every metric field is empty (`"metrics": {}`), elapsed time is 67ms (pure interpreter overhead), and stdout is blank. What has been submitted for critique is a **crashed scaffolding script**, not experimental output.

This distinction matters enormously and must be stated plainly before any other analysis.

---

## 1. Statistical Concerns

### 1.1 No Statistics Exist

| Metric | Value | Implication |
|--------|-------|-------------|
| F1, Precision, Recall | Not computed | No retrieval quality claims can be made |
| Hallucination rate | Not computed | Core safety hypothesis untestable |
| McNemar's test results | Not computed | Asymmetric error profiling hypothesis unexamined |
| Sample N | 0 | No statistical power whatsoever |

**The proposed McNemar's test (n=50–100 cases) cannot be evaluated because zero cases were processed.** Any discussion of statistical significance, effect sizes, or confidence intervals is premature by definition.

### 1.2 The Sample Size Concern Is Premature But Still Worth Flagging

Even if the code ran, the proposed 50–100 case benchmark warrants scrutiny:

- For McNemar's test on paired binary outcomes, 50–100 cases provides adequate power (~0.80) only if the true discordant-pair proportion is ≥15–20%. For rare comorbidities (e.g., pulmonary hypertension prevalence ~2–5% in surgical populations), this sample is severely underpowered to detect differential commission vs. omission errors.
- **No power calculation is documented anywhere in the research context.** This is a missing prerequisite, not a minor oversight.

---

## 2. The Actual Problem: Infrastructure Failure Before Science

```
ModuleNotFoundError: No module named 'retrievers'
```

This single line reveals multiple compounding issues:

### 2.1 Dependency Management Failure

The `retrievers` module is either:
- (a) A custom internal module never packaged or added to `PYTHONPATH`
- (b) A third-party library not installed in the execution environment
- (c) Renamed or restructured without updating the import

**None of these are experimental findings.** They are pre-experimental engineering failures. Reporting this run as an experiment result — even for critique — conflates software debugging with scientific evaluation.

### 2.2 No Reproducibility Infrastructure

A credible ML experiment requires:
- [ ] `requirements.txt` or `pyproject.toml` with pinned versions — **not evidenced**
- [ ] Environment validation step before run — **absent**
- [ ] CI/CD check that imports resolve — **absent**
- [ ] Docker or conda environment specification — **not mentioned**

The 67ms elapsed time confirms the process never reached model loading, data ingestion, or retrieval logic. **The entire experimental pipeline is unvalidated.**

### 2.3 Stage Labeling Is Misleading

The research context is labeled **Stage 01 — unverified draft** with a note that "Benchmark names and SOTA claims are LLM-generated estimates." Yet the run is labeled `stage-12`. This is a significant internal inconsistency:

- Either the research is at Stage 1 (hypothesis formation) and Stage 12 runs are premature
- Or the research is at Stage 12 (late-stage validation) and the Stage 1 disclaimer is outdated

**This inconsistency undermines confidence in the entire project's version control and documentation discipline.**

---

## 3. Confounds and Alternative Explanations (Prospective)

Since no results exist, these are confounds that *will* corrupt results if the pipeline runs without addressing them:

### 3.1 Data Leakage Risk

Clinical NLP models (ClinicalBERT, BioBERT) are pre-trained on MIMIC-III. If evaluation uses MIMIC-derived notes, the model has seen the distribution during pre-training. **Retrieval quality improvements may reflect memorization, not generalization.**

- **Required control**: Held-out institution data or prospective notes not in pre-training corpora.

### 3.2 Temporal Contamination — The Central Unaddressed Problem

The research goal explicitly identifies *temporally scoped* retrieval (conditions active at surgery time) as the novel contribution. However:

- The proposed metrics (precision, recall against Elixhauser/Charlson codes) do not distinguish between *active-at-surgery* and *historically resolved* conditions
- A model that retrieves all historical mentions of diabetes will score identically to one that correctly identifies diabetes as active at the surgical date, **if the ground truth labels do not encode temporal status**
- **No annotation schema for temporal comorbidity status is described.** This is not a minor gap — it is the central validity threat to the core hypothesis.

### 3.3 Annotator Agreement Is Undocumented

Comorbidity extraction from unstructured notes requires human-annotated ground truth. Critical missing information:

- Inter-annotator agreement (Cohen's κ or Krippendorff's α) — **not reported**
- Number of annotators — **not specified**
- Whether annotators were blinded to model outputs — **not confirmed**
- Clinical expertise level of annotators — **not stated**

Without κ ≥ 0.80 on the annotation task itself, the ground truth labels are too noisy to support the precision of claims being made about hallucination rates.

### 3.4 Comorbidity Co-occurrence Graph Confound

The novel contribution of "graph-guided re-ranking" (diabetes → CKD → cardiovascular chains) will be confounded by:

- **Base rate differences**: High-prevalence comorbidity chains (hypertension → CAD) will dominate apparent performance gains
- **Spurious co-occurrence**: If the graph is derived from the same corpus used for evaluation, co-occurrence weights are circular evidence
- **Required control**: Ablation with a random graph of identical density to isolate the effect of *clinical* co-occurrence structure vs. any graph structure

### 3.5 Hallucination Scoring Against Ontologies Is Not Faithfulness Scoring

The proposal uses Elixhauser/Charlson ontology matching as a "faithfulness" check. This conflates two distinct failure modes:

| Failure Mode | Elixhauser Match | Clinical Harm |
|---|---|---|
| Correct condition, wrong patient | ✅ Matches ontology | High |
| Correct condition, wrong temporal status | ✅ Matches ontology | High |
| Fabricated but plausible condition | ✅ May match ontology | High |
| Correct condition, minor phrasing variant | ❌ May not match | Low |

**Ontology matching is a necessary but deeply insufficient faithfulness metric.** It will systematically undercount the most dangerous hallucination types (attribution errors, temporal errors) while penalizing benign lexical variation.

---

## 4. Missing Evidence and Controls

### 4.1 No Baseline Reported

The minimum credible baseline for this system is:
- **Rule-based extraction**: ICD-code lookup + regex on problem lists
- **Standard BERT classifier**: Fine-tuned on comorbidity labels without RAG
- **BM25-only retrieval**: Without dense retrieval or graph re-ranking

None of these appear in the experimental design as described. Without baselines, any RAG-BERT performance number is uninterpretable.

### 4.2 No Ablation Design

The system combines at least four novel components:
1. Dense retrieval (vs. BM25)
2. Comorbidity co-occurrence graph re-ranking
3. Domain-adapted BERT generation
4. Ontology-based faithfulness verification

**Without ablations removing each component independently, it is impossible to attribute any performance gain to any specific contribution.** This is a fundamental experimental design requirement, not an optional enhancement.

### 4.3 Cognitive Load / Clinical Workflow Integration Is Absent

The contrarian's critique (preserved in the hypothesis synthesis) correctly identifies that retrieval completeness may *increase* cognitive load and worsen clinical outcomes even when technical metrics improve. No measurement instrument for cognitive load, time-on-task, or downstream clinical decision quality is described. **The system's clinical utility is entirely unmeasured.**

### 4.4 No Failure Mode Taxonomy

For a high-stakes surgical context, the research should report:
- False negative rate for high-risk comorbidities specifically (not aggregate recall)
- Rate of temporally incorrect retrievals (resolved conditions presented as active)
- Rate of cross-patient attribution errors

None of these safety-critical disaggregated metrics are defined.

---

## 5. Whether Metrics Capture the Intended Phenomenon

### 5.1 Aggregate F1 Is the Wrong Primary Metric

Aggregate F1 across all comorbidities treats a missed diagnosis of severe aortic stenosis identically to a missed diagnosis of mild seasonal allergies. In preoperative risk stratification:

- **The clinical cost function is radically asymmetric**
- Missing a high-risk comorbidity (false negative) can cause intraoperative death
- Surfacing a resolved condition (false positive) causes unnecessary workup

**A single F1 score obscures this asymmetry entirely.** The research goal explicitly acknowledges asymmetric error costs, yet the evaluation framework does not reflect this.

### 5.2 Elixhauser/Charlson as Ground Truth Has Ceiling Effects

Both indices were designed for administrative data (ICD codes), not NLP extraction from narratives. Using them as ground truth for free-text retrieval:

- Caps measurable performance at the sensitivity of the index itself (Charlson misses many conditions relevant to surgical risk)
- Creates an evaluation target that is systematically biased toward conditions that happen to have clean ICD representations

### 5.3 The "Hallucination Rate" Metric Is Undefined

The research context references "hallucination auditing" and "faithfulness scoring" but nowhere defines:
- What constitutes a hallucination (fabrication? attribution error? temporal error?)
- The unit of measurement (per-sentence? per-comorbidity? per-document?)
- The human adjudication protocol for borderline cases

An undefined metric cannot be measured, reported, or compared across systems.

---

## 6. Summary Verdict

| Dimension | Assessment |
|---|---|
| **Results available** | None — run failed before execution |
| **Statistical validity** | Cannot be assessed; power calculation absent |
| **Experimental design** | Incomplete — no baselines, no ablations, no power analysis |
| **Metric validity** | Aggregate F1 misaligned with asymmetric clinical cost function; hallucination metric undefined |
| **Confound control** | Temporal contamination, data leakage, annotation quality all unaddressed |
| **Reproducibility** | Failed; no environment specification |
| **Clinical validity** | No workflow integration, no cognitive load measurement, no safety-critical disaggregation |

### The Single Most Important Finding

**This is a software crash report, not experimental results.** Before any scientific critique is meaningful, the following must be resolved in sequence:

1. Fix the `ModuleNotFoundError` and confirm the full pipeline executes end-to-end on synthetic data
2. Define ground truth annotation schema with explicit temporal comorbidity status encoding
3. Establish inter-annotator agreement ≥ 0.80 before any model evaluation
4. Implement baselines and ablations
5. Replace aggregate F1 with a clinically-weighted evaluation metric reflecting asymmetric error costs

Until step 1 is complete, all discussion of hypotheses, statistical tests, and novel contributions is theoretical. The research is not at a stage where results can be scrutinized — it is at a stage where the experiment has not yet begun.