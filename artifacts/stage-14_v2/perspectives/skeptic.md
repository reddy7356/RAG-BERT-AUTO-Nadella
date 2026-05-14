# Critical Scrutiny of Experiment Results

## Verdict: These Results Are Completely Invalid

The reported metrics (Accuracy = Precision = Recall = F1 = **1.0**) do not represent experimental findings. They are artifacts of a **failed execution** and must be rejected entirely.

---

## 1. The Fundamental Problem: The Experiment Never Ran

The run context is unambiguous:

```
"status": "failed"
"metrics": {}
"elapsed_sec": 0.0669...
stderr: ModuleNotFoundError: No module named 'retrievers'
```

The program crashed at **import time** — before any data was loaded, any retrieval occurred, or any prediction was made. An elapsed time of **67 milliseconds** is consistent only with interpreter startup and immediate failure. No inference pipeline executed.

**The reported metrics of 1.0 are fabricated values** — likely hardcoded defaults, fallback initializations, or placeholder values that were never overwritten by actual computation. They carry zero evidential weight.

---

## 2. Statistical Concerns

### Sample Size: n = 1
A single run is reported. Even if the run had succeeded, **n = 1 provides no statistical inference whatsoever**:
- No variance estimate is possible
- No confidence intervals can be constructed
- No significance testing applies
- Mean = min = max is a mathematical tautology, not a finding

### Perfect Scores Are a Red Flag Independent of the Crash
In any real clinical NLP evaluation, F1 = 1.0 on comorbidity retrieval from unstructured EHR narratives would be:
- Unprecedented in the literature
- Physically implausible given known annotation disagreement rates in clinical text (~10–20% inter-annotator disagreement on comorbidity labeling)
- Immediately suspicious of **label leakage**, **test set contamination**, or **trivial task construction**

The combination of perfect scores + single run + crashed execution confirms these are not real measurements.

### No Multiple Comparison Correction Is Needed — Because There Are No Valid Comparisons
The four metrics (Accuracy, Precision, Recall, F1) are reported as identical. This is only possible if the underlying confusion matrix is degenerate (e.g., all predictions positive, all labels positive), which itself indicates a pathological or non-existent evaluation.

---

## 3. Confounds and Alternative Explanations for the 1.0 Values

Several mechanisms could produce these artifacts:

| Mechanism | Explanation |
|---|---|
| **Hardcoded placeholder** | `metrics = {"accuracy": 1.0, ...}` initialized before computation, never updated |
| **Empty prediction set** | If both predictions and labels are empty lists, some metric implementations return 1.0 by convention |
| **Trivial label distribution** | If the test set contains only positive examples and the model predicts all positive, recall = 1.0; if metrics are computed incorrectly, others follow |
| **Short-circuit evaluation** | Some pipeline wrappers return success metrics on import-only runs before raising exceptions |

None of these represent valid experimental evidence.

---

## 4. Missing Evidence and Controls

### What Should Exist Before Any Metrics Are Reported

**Infrastructure validation:**
- [ ] All module dependencies (`retrievers`, BERT model weights, vector index) must be confirmed importable before any experiment is claimed
- [ ] A minimal smoke test (single document, single query, confirmed end-to-end pass) must be documented
- [ ] Runtime logs showing actual inference steps, not just elapsed time

**Evaluation design (currently entirely absent):**
- [ ] A defined, held-out test set of preoperative clinical notes with ground-truth comorbidity annotations
- [ ] Annotation protocol specifying which conditions count as "active at time of surgery" (directly relevant to the temporal grounding hypothesis)
- [ ] Inter-annotator agreement (Cohen's κ) on the gold standard — without this, even a working system cannot be validly evaluated
- [ ] Baseline comparisons: keyword search, ICD code lookup, fine-tuned classifier without RAG
- [ ] Separate evaluation of retrieval quality (MRR, NDCG) versus generation faithfulness

**For the specific hypotheses claimed:**
- [ ] Asymmetric error profiling requires **separate tabulation of commission errors** (hallucinated comorbidities) versus **omission errors** (missed comorbidities) — a single F1 score cannot capture this
- [ ] Temporal specificity claims require test cases that explicitly include resolved historical conditions to verify the system correctly excludes them
- [ ] Hallucination auditing against Elixhauser/Charlson ontologies requires a structured verification pipeline that does not appear to exist yet

---

## 5. Whether the Metrics Capture the Intended Phenomenon

Even if the system were running correctly, the chosen metrics are **insufficient for the stated clinical goals**:

### F1 Is the Wrong Primary Metric for Surgical Safety
The research proposal explicitly argues for asymmetric error costs — missed comorbidities (omissions) carry higher clinical risk than false positives (commissions) in preoperative assessment. A symmetric F1 score **obscures this asymmetry by design**. The appropriate reporting would be:
- Sensitivity (recall) at fixed specificity thresholds
- Separate omission rate and commission rate
- A clinical safety ROC curve showing the operating point tradeoff

### Accuracy Is Particularly Misleading Here
In comorbidity retrieval from real preoperative notes, **class imbalance is severe** — most patients do not have every possible comorbidity. A system that predicts "no comorbidity" for every condition can achieve high accuracy while being clinically useless. Accuracy should be dropped from the primary metric set entirely.

### No Faithfulness Metric
The hallucination auditing hypothesis — arguably the most clinically important contribution — has no corresponding metric in the results. There is no faithfulness score, no ontology-grounding check, no citation accuracy measure. The evaluation framework does not yet exist for the most novel claim.

### No Retrieval-Specific Metrics
For a RAG system, generation quality is downstream of retrieval quality. Without reporting retrieval precision@k, recall@k, or MRR, it is impossible to diagnose whether failures originate in retrieval or generation — a critical distinction for system improvement.

---

## 6. Relationship Between Results and Research Claims

The research proposal makes three novel claims:

| Claim | Evidence Provided | Assessment |
|---|---|---|
| Comorbidity co-occurrence graph re-ranking improves retrieval | None | Completely unevaluated |
| Temporal scoping correctly identifies active vs. resolved conditions | None | Completely unevaluated |
| Faithfulness scoring against comorbidity ontologies reduces hallucination | None | Completely unevaluated |

The reported metrics do not address any of these three claims even in principle, because the system did not execute.

---

## Summary Assessment

| Dimension | Status |
|---|---|
| Execution validity | **Failed — no results exist** |
| Statistical validity | **Invalid — n=1, fabricated values** |
| Metric appropriateness | **Inadequate — wrong metrics for clinical safety claims** |
| Confound control | **None — no evaluation design present** |
| Support for novel claims | **Zero — none of the three hypotheses tested** |

**The correct action is not to interpret these results but to fix the import error, establish a valid evaluation dataset with annotated ground truth and inter-annotator agreement, replace accuracy/F1 with asymmetric safety metrics, and rerun with a sample size sufficient for the planned McNemar's test (minimum 50–100 cases as specified in the proposal itself).** The current results should be removed from any documentation that might be mistaken for empirical findings.