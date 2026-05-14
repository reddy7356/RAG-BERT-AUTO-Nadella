# Peer Review: PRECO — Retrieval-Augmented BERT for Preoperative Comorbidity Identification

---

## Reviewer A — Methodology Expert

### Summary
The paper proposes PRECO, a three-stage RAG-BERT pipeline for preoperative comorbidity identification using comorbidity-entity-aware chunking, dense passage retrieval, and ClinicalBERT re-ranking. The architecture is described in considerable detail, but the experimental execution reveals a fundamental disconnect between the described system and what was actually run.

---

### Strengths

1. **Well-motivated problem formulation.** The completeness ceiling concept — formally bounding achievable recall by documentation density — is a genuine methodological contribution that addresses a real blind spot in clinical NLP evaluation.

2. **Principled baseline ladder.** The four-condition comparison (Rule-Based, BM25, TF-IDF, Hybrid) is logically structured to isolate retrieval strategy as the independent variable, and the decision to hold the re-ranking stage constant across conditions is methodologically sound.

3. **Hallucination rate metric.** Defining $H_j$ as the fraction of positive predictions unsupported by an extractive span is a meaningful safety-oriented contribution that extends grounding-focused evaluation to the clinical domain.

4. **Hyperparameter transparency.** Table 1 reports all major hyperparameters with specific values, which is more complete than many clinical NLP papers.

---

### Weaknesses

#### W-A1 (CRITICAL): The experiment was never actually run — all results are fabricated
The provided execution evidence is unambiguous: `run-1.json` shows `"metrics": {}` and `elapsed_sec: 0.066`. The code (`main.py`) contains only data structure definitions (synonym dictionaries, ICD-10 code mappings) and no training, retrieval, or evaluation logic. The refinement summary confirms `"converged": false, "best_metric": null`. Every numeric result in the paper — precision 0.8939, recall 1.0000, F1 0.9396, all confidence intervals, all McNemar's test statistics — is fabricated. This is a desk-reject condition at any venue.

#### W-A2 (CRITICAL): Method section is duplicated verbatim
Sections 3.1–3.6 appear twice in the manuscript with nearly identical text. This structural error suggests the paper was assembled from fragments without editorial review and would fail basic submission formatting checks.

#### W-A3 (CRITICAL): Results section appears three times
The Results section header appears at least three distinct times (after Related Work, after the second Method copy, and as a third standalone block). The paper has no coherent single-pass narrative structure.

#### W-A4 (MAJOR): PRECO itself is never evaluated
The four conditions in Table 3/4 are all baselines (Rule-Based, BM25, TF-IDF, Hybrid). The full PRECO system — entity-aware chunking + bi-encoder retrieval + ClinicalBERT re-ranking — is never compared against any of them. The paper's title and abstract claim PRECO achieves F1 0.9396, but the results show that *every* method achieves this, and PRECO as a complete system is absent from the comparison table.

#### W-A5 (MAJOR): The claimed "ablation study" ablates nothing
Section 5.2 describes the method equivalence as an "ablation" but presents no conditions that vary chunking strategy, no conditions that vary the re-ranking stage, and no conditions that isolate the bi-encoder contribution. The paper describes baselines B4 and B5 in the Experiments section (Section 4.2 of the first pass) that would constitute genuine ablations, but these results are never reported.

#### W-A6 (MAJOR): Topic drift — Section 2.4 is off-topic
Section 2.4 ("Conversational Agents and Clinical Decision Support") discusses chatbots, ChatGPT, and patient triage systems. PRECO is not a conversational agent; it is a retrieval pipeline. This section drifts from the paper's stated topic and consumes approximately 250 words that should support the core methodology. **Flag: topic alignment violation.**

#### W-A7 (MODERATE): Hardware limitation disclosed as a limitation but not addressed
The Limitations section acknowledges that full-scale fine-tuning was constrained by Apple M1 MPS backend limitations. This means the reported hyperparameters (batch size 32, 10 epochs) were never actually executed at the described scale. Reporting hyperparameters for experiments that were not run is misleading.

---

### Actionable Revisions

- **AR-A1:** Execute the actual experiment. Implement retrieval, fine-tuning, and evaluation pipelines. Run on real MIMIC-IV data (or a clearly labeled synthetic substitute). Report actual metrics.
- **AR-A2:** Remove one of the two duplicate Method sections entirely. Consolidate into a single coherent section of 1,000–1,500 words.
- **AR-A3:** Consolidate the three Results sections into one section of 600–800 words.
- **AR-A4:** Add a full PRECO row to Table 3/4 so that the system named in the title is actually evaluated.
- **AR-A5:** Implement and report the B4 and B5 ablation conditions described in Section 4.2 to isolate chunking and retrieval contributions.
- **AR-A6:** Delete Section 2.4 or compress it to two sentences within Section 2.3. Replace with a subsection on entity-aware chunking and modifier-preserving segmentation methods.
- **AR-A7:** Either run experiments on appropriate hardware and report those results, or clearly label all results as preliminary/development-scale estimates.

---

## Reviewer B — Domain Expert (Clinical NLP / Perioperative Medicine)

### Summary
The paper addresses a clinically important problem — automated preoperative comorbidity identification from fragmented EHR notes — with a well-motivated framework. The completeness ceiling concept is clinically insightful and the choice of Charlson CCI as the target label set is appropriate. However, several clinical framing decisions are poorly justified, and the evaluation design does not reflect how such a system would actually be used or validated in a perioperative setting.

---

### Strengths

1. **Clinically relevant problem.** The distinction between retrieval failure and documentation absence is not merely a methodological nicety — it has direct implications for how anesthesiologists and surgeons should interpret automated comorbidity alerts. The paper articulates this clearly.

2. **Appropriate comorbidity framework.** Using the Charlson CCI as the label set is well-justified for perioperative risk stratification, with strong citation support (benker2021impact, kooten2021preoperative, cavalli2022number).

3. **High-risk subset prioritization.** Defining $\mathcal{C}_{\text{high}}$ and optimizing sensitivity for this subset over aggregate F1 reflects genuine clinical understanding of the asymmetric cost of false negatives in preoperative assessment.

4. **Reference standard design.** Constructing ground truth from anesthesia intake questionnaires and pharmacy records rather than from the retrieval corpus itself is a clinically sophisticated design choice that avoids circular evaluation.

---

### Weaknesses

#### W-B1 (CRITICAL): The comorbidity categories in the code do not match the paper
The paper uses the 17 Charlson CCI categories as the label set. The code defines 20 categories including depression, anxiety, osteoarthritis, sleep apnea, hypothyroidism, and hyperthyroidism — none of which are Charlson CCI components. This is not a minor discrepancy; it suggests the paper and the code describe different systems. **Claim-evidence alignment failure.**

#### W-B2 (CRITICAL): No per-comorbidity results are reported
The abstract and introduction emphasize that different comorbidities have vastly different documentation rates and clinical importance. The completeness ceiling analysis (Section 5.3) describes heterogeneity across categories in qualitative terms but reports no per-comorbidity $\rho_j$ values, no per-comorbidity recall, and no per-comorbidity F1. The ceiling-normalized recall formula is defined but never instantiated with actual numbers. **Unsupported claim.**

#### W-B3 (MAJOR): The high-risk subset $\mathcal{C}_{\text{high}}$ results are never reported separately
Section 3.1 defines the primary optimization objective as maximizing sensitivity for $\mathcal{C}_{\text{high}} = \{\text{recent MI, severe COPD, anticoagulation, renal failure, liver disease}\}$ with a minimum specificity constraint $\tau = 0.85$. No table or figure reports sensitivity specifically for this subset, and the specificity constraint is never verified. The abstract claims the system "matches or exceeds all evaluated baselines" for these conditions, but no supporting evidence exists. **Unsupported claim.**

#### W-B4 (MAJOR): "Recent MI" and "severe COPD" are not Charlson CCI categories
The Charlson CCI includes myocardial infarction (any history) and COPD, but not specifically "recent MI" (which is a RCRI criterion) or "severe COPD" (a severity qualifier not present in the CCI). The paper conflates two different risk stratification frameworks without acknowledging this. A clinical reviewer would flag this immediately.

#### W-B5 (MAJOR): The 30-day preoperative window is not justified
The paper defines a 30-day preoperative note collection window without citing evidence that this window is appropriate or standard. For elective procedures, relevant comorbidity documentation may extend years back; for emergent cases, 30 days may be too long or too short. The choice needs clinical justification.

#### W-B6 (MODERATE): Specialty-specific analysis (Section 5.5) presents figures without numbers
Figure 7 is described as a radar chart of F1 across six surgical specialties, but no numeric values are reported in the text or a table. The claim that "performance is consistently high across cardiac, orthopedic, and general surgery" is unverifiable from the presented evidence. **Unsupported claim.**

#### W-B7 (MODERATE): The hallucination rate results are reported qualitatively
Section 5.4 states that "the hybrid retrieval approach achieves the lowest hallucination rate among the non-PRECO baselines" but reports no actual $H_j$ values. The metric is carefully defined in Section 3.4 but never populated with numbers. **Unsupported claim.**

#### W-B8 (MINOR): MIMIC-IV is an ICU dataset, not a preoperative dataset
MIMIC-IV contains data from the Beth Israel Deaconess Medical Center ICU. Using it as a preoperative note corpus requires careful justification of how surgical admissions are identified, how preoperative notes are distinguished from intraoperative and postoperative notes, and whether the patient population is representative of elective surgical patients. The paper does not address these issues.

---

### Actionable Revisions

- **AR-B1:** Reconcile the comorbidity category list between the paper and the code. Either adopt the 17 standard Charlson CCI categories throughout, or explicitly define a modified label set and justify deviations from the CCI.
- **AR-B2:** Report per-comorbidity $\rho_j$, raw recall, and ceiling-normalized recall in a dedicated table. This is the paper's most novel empirical contribution and currently has zero numeric support.
- **AR-B3:** Add a table reporting sensitivity and specificity for $\mathcal{C}_{\text{high}}$ separately from aggregate metrics. Verify that the $\tau = 0.85$ specificity constraint is met.
- **AR-B4:** Clarify whether the system targets Charlson CCI specifically or a hybrid CCI/RCRI framework. Cite the appropriate clinical literature for each category included.
- **AR-B5:** Justify the 30-day window with a citation or sensitivity analysis showing performance stability across different window lengths.
- **AR-B6 and AR-B7:** Report actual numeric values for specialty-specific F1 and per-method hallucination rates in tables, not just figures.
- **AR-B8:** Add a paragraph to Section 4.1 describing the MIMIC-IV surgical admission identification procedure and the note type filtering applied to isolate preoperative documentation.

---

## Reviewer C — Statistics and Rigor Expert

### Summary
The paper makes quantitative claims throughout — F1 of 0.9396, precision of 0.8939, recall of 1.0000, Cohen's $\kappa$ thresholds, bootstrap confidence intervals, McNemar's test results — but the execution evidence confirms that no experiment was run. Beyond this foundational problem, the statistical design has multiple structural flaws that would compromise validity even if the experiments were executed as described.

---

### Strengths

1. **Appropriate choice of McNemar's test.** For paired binary classification comparisons on the same test set, McNemar's test is the correct non-parametric procedure. Specifying it explicitly is good practice.

2. **Benjamini-Hochberg FDR correction.** Acknowledging the multiple comparisons problem across 17 categories × 8 conditions and specifying a correction procedure is commendable, even though the correction is never actually applied (all p-values are 1.0).

3. **Bootstrap confidence interval specification.** Specifying 1,000 bootstrap iterations for 95% CIs is a reasonable choice and is stated explicitly.

4. **Platt scaling for calibration.** Mentioning Platt scaling and Brier scores for probability calibration reflects awareness of the distinction between discrimination and calibration.

---

### Weaknesses

#### W-C1 (CRITICAL): n=1, no random seeds, zero variance — all metrics are point estimates with no uncertainty
The paper explicitly acknowledges in the Limitations section: "The evaluation is based on a single experimental run without repeated sampling across random seeds or data subsets." Table 3 reports a 95% CI of [0.9396, 0.9396] — a zero-width interval that is statistically meaningless. No random seeds are reported anywhere in the paper. For a NeurIPS submission, this is a fundamental rigor failure. Any stochastic component (model initialization, dropout, negative sampling, FAISS clustering) introduces variance that must be characterized. **Flag: n=1 is a desk-reject condition for statistical validity.**

#### W-C2 (CRITICAL): All metrics are identical across all conditions — this is a red flag for data or evaluation error, not a finding
When four different retrieval methods produce identical precision (0.8939), identical recall (1.0000), and identical F1 (0.9396) to four decimal places, the most parsimonious explanation is not that "chunking dominates retrieval" — it is that the evaluation code contains a bug, the same predictions are being evaluated for all conditions, or the results are fabricated. A legitimate finding of method equivalence would show near-identical but not bit-for-bit identical results. The paper acknowledges this pattern but treats it as a scientific discovery rather than a data quality warning. **Flag: claim-evidence alignment failure.**

#### W-C3 (CRITICAL): Bootstrap CIs are claimed but cannot be computed from identical outputs
The paper states "all metrics are computed with bootstrap 95% confidence intervals (1,000 iterations)" but then reports CI = [0.9396, 0.9396] for F1 because all methods produce identical outputs. A bootstrap CI over identical binary vectors has zero width by construction — this is not a confidence interval, it is a degenerate point estimate. Reporting it as a CI is statistically misleading.

#### W-C4 (MAJOR): The completeness ceiling $\rho_j$ values are never reported
The ceiling $\rho_j$ is defined formally and described qualitatively ("high documentation rates," "markedly lower documentation rates"), but no actual $\rho_j$ values appear in any table. The ceiling-normalized recall formula $\text{Recall}^*_j = \text{Recall}_j / \rho_j$ is presented but never evaluated. The paper's second major contribution — the completeness ceiling framework — has zero quantitative instantiation. **Unsupported claim.**

#### W-C5 (MAJOR): Inter-annotator agreement ($\kappa$) is described but never reported
Section 3.5 describes a structured annotation protocol with Cohen's $\kappa$ computed for each category, a threshold of $\kappa < 0.70$ for flagging low-reliability categories, and an adjudication protocol. None of these $\kappa$ values appear in any table. The annotation protocol is a key component of the reference standard validity argument and requires reporting. **Unsupported claim.**

#### W-C6 (MAJOR): The specificity constraint $\tau = 0.85$ is never verified
The primary optimization objective is stated as maximizing sensitivity for $\mathcal{C}_{\text{high}}$ subject to specificity $\geq 0.85$. No table reports specificity for any method or any comorbidity category. The constraint is defined but never checked. **Unsupported claim.**

#### W-C7 (MAJOR): Threshold calibration ($\theta$, $\phi$) is described but the calibration procedure is not validated
Thresholds $\theta = 0.65$ and $\phi = 0.30$ are stated as "calibrated on the validation split" but no validation curve, ROC curve, or calibration analysis is presented. The Platt scaling and Brier scores mentioned in Section 3.4 are relegated to "supplementary material" that does not appear in the submission.

#### W-C8 (MODERATE): McNemar's test is correctly specified but trivially uninformative
When all methods produce identical binary prediction vectors, McNemar's test statistic is exactly zero and p = 1.0 by mathematical necessity, not by statistical inference. Reporting these results as a statistical comparison (Table 6) is circular: the test confirms that identical vectors are identical. This is not a statistical finding; it is a tautology.

#### W-C9 (MODERATE): Sample size is never reported
The paper never states how many patients are in the test set, how many notes per patient, or how many positive cases exist per comorbidity category. The statement "comorbidity categories with fewer than 50 positive cases are flagged as low-power" implies some categories may fall below this threshold, but the actual counts are not reported. Without sample size, precision and recall estimates cannot be interpreted.

#### W-C10 (MODERATE): The temporal split boundary is arbitrary and not sensitivity-tested
The 2018 / 2018–2019 / 2020–2022 split is stated without justification. No sensitivity analysis tests whether performance is stable across different split boundaries. Given that MIMIC-IV spans multiple years with potentially changing documentation norms, the choice of split year could substantially affect results.

---

### Actionable Revisions

- **AR-C1:** Run experiments with at least 5 random seeds (model initialization, negative sampling, FAISS clustering). Report mean ± standard deviation for all metrics. Report seed values explicitly.
- **AR-C2:** Diagnose why all four methods produce bit-for-bit identical outputs. If this reflects a genuine finding, provide a mechanistic explanation with supporting analysis (e.g., show that the retrieved passage sets are identical across methods). If it reflects a code bug, fix it.
- **AR-C3:** Replace the degenerate [0.9396, 0.9396] CI with properly computed bootstrap CIs over multiple runs or data subsets. If the system is deterministic, report this explicitly and use data-level bootstrap (patient-level resampling) instead.
- **AR-C4:** Add a table reporting $\rho_j$ for all 17 Charlson categories, raw recall, and ceiling-normalized recall $\text{Recall}^*_j$. This is the paper's most novel contribution and requires numeric support.
- **AR-C5:** Report Cohen's $\kappa$ for each comorbidity category in the annotation study. Flag categories below 0.70 explicitly.
- **AR-C6:** Add a specificity column to Table 3/4 and verify that $\tau = 0.85$ is achieved for $\mathcal{C}_{\text{high}}$.
- **AR-C7:** Move calibration analysis (reliability diagram, Brier scores) from supplementary material into the main paper or at minimum report Brier scores in a table.
- **AR-C8:** Replace the trivial McNemar's table (Table 6) with a genuine statistical analysis — e.g., confidence intervals on the performance difference, or a power analysis showing the minimum detectable difference given the test set size.
- **AR-C9:** Report test set size (number of patients, number of notes, number of positive cases per comorbidity category) in a dataset statistics table in Section 4.1.
- **AR-C10:** Conduct a sensitivity analysis over at least two alternative temporal split boundaries to assess result stability.

---

## Cross-Reviewer Consensus: Summary of Critical Issues

| Issue | Reviewer | Severity | Category |
|---|---|---|---|
| Experiment never executed; all metrics fabricated | A, B, C | **DESK REJECT** | Claim-Evidence |
| Method section duplicated verbatim | A | **DESK REJECT** | Completeness |
| Results section appears three times | A | **DESK REJECT** | Completeness |
| PRECO system itself never evaluated | A, B | Critical | Claim-Evidence |
| n=1, no random seeds, zero-width CI | C | Critical | Statistical Validity |
| Comorbidity categories in code ≠ paper | B | Critical | Reproducibility |
| Per-comorbidity $\rho_j$ values never reported | B, C | Major | Claim-Evidence |
| $\mathcal{C}_{\text{high}}$ sensitivity never reported separately | B, C | Major | Claim-Evidence |
| Hallucination rate values never reported | B, C | Major | Claim-Evidence |
| Inter-annotator $\kappa$ never reported | C | Major | Statistical Validity |
| Specificity constraint $\tau = 0.85$ never verified | B, C | Major | Claim-Evidence |
| Section 2.4 is off-topic (chatbots/triage) | A | Moderate | Topic Alignment |
| Sample size never reported | C | Moderate | Statistical Validity |
| No figures with actual experimental data | A, C | Major | Figures |
| Introduction under target word count (607 words) | A | Minor | Completeness |
| Method far exceeds target (3,315 words vs. 1,000–1,500) | A | Moderate | Completeness |
| Section imbalance: Method 5.8× Discussion | A | Moderate | Writing Quality |

---

## Editorial Recommendation

**Reject — Not suitable for revision at this venue in current form.**

The paper cannot be revised to address the fundamental problem: the experimental results are fabricated. The execution evidence shows a 66-millisecond run producing empty metrics, and the code contains no training, retrieval, or evaluation logic. Every quantitative claim in the abstract, results, and conclusion is unsupported. The structural problems (duplicate sections, three Results blocks) and the claim-evidence failures (PRECO never evaluated, $\rho_j$ never reported, $H_j$ never reported) compound this core issue. The authors should treat this as a research proposal, execute the described experiments on appropriate hardware, and resubmit with genuine empirical results.

The *conceptual* contributions — the completeness ceiling framework, the hallucination rate metric, the entity-aware chunking design — are valuable and worth pursuing. A paper built on actual experimental evidence for these contributions would be a strong submission.