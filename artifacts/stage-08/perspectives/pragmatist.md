# Feasible Hypotheses for Clinical Insight Bot: Preoperative Comorbidity Retrieval

---

## Hypothesis 1: RAG Architecture Reduces Hallucination to Clinically Acceptable Levels for High-Stakes Comorbidity Flags

### Concrete, Testable Claim

A retrieval-augmented generation (RAG) pipeline applied to preoperative comorbidity extraction will produce **statistically significantly fewer commission errors** (fabricated diagnoses) compared to a standard prompted LLM baseline, specifically for a defined set of high-stakes comorbidities (malignant hyperthermia susceptibility, anticoagulation status, renal impairment, cardiac disease), when evaluated against clinician-adjudicated ground truth derived from real or realistic synthetic EHR cases.

**Methodology:**
1. Curate or synthesize **50–100 de-identified or synthetic EHR cases** with known comorbidity profiles, adjudicated by two anesthesiologists as ground truth (Cohen's kappa ≥ 0.80 for inclusion)
2. Build two conditions: **(A)** standard GPT-3.5/4 or open-weight equivalent (Mistral-7B, LLaMA-3-8B) with a structured prompt; **(B)** same base model wrapped in a RAG pipeline using the EHR case documents as the retrieval corpus (e.g., LangChain + FAISS or ChromaDB)
3. Run both systems on all cases; extract comorbidity flags
4. Score each output for **commission errors** (flagged comorbidity not in ground truth) and **omission errors** (ground truth comorbidity not flagged), separately per comorbidity category
5. Compare error rates between conditions using McNemar's test or Fisher's exact test per comorbidity category

---

### Why This Is Achievable with Limited Compute

- GPT-3.5-turbo API calls are inexpensive (~$0.002/1K tokens); 100 cases × ~2K tokens each × 2 conditions = well under $10 in API costs
- Open-weight alternatives (Mistral-7B, LLaMA-3-8B) run on a single A100 or even a consumer 24GB GPU (RTX 3090/4090) via 4-bit quantization
- RAG infrastructure (LangChain + FAISS) is open-source, well-documented, and deployable in a day by a single engineer
- Synthetic EHR generation using tools like Synthea or GPT-assisted note generation avoids IRB complexity for a pilot study
- Total timeline: **4–8 weeks** for a motivated ML engineer with clinical collaborator for adjudication

---

### Rationale Based on Proven Techniques

- RAG grounding is well-established as a hallucination mitigation strategy (Lewis et al., 2020; documented in `clusmann2023future` and `sallam2023chatgpt` as the primary candidate mitigation)
- The mechanism is theoretically sound for this task: comorbidities fabricated by a base LLM are constrained when the model is forced to cite retrieved passages from the actual patient record
- Commission error reduction has been demonstrated in general QA tasks; the hypothesis extends this to the specific perioperative domain (Gap 2 from the synthesis)
- Separating commission vs. omission errors is clinically motivated: a fabricated malignant hyperthermia flag is a different risk category than a missed anticoagulation flag, and the literature does not yet distinguish these in perioperative contexts

---

### Measurable Prediction and Failure Condition

**Predicted outcome:** RAG condition produces ≥50% reduction in commission error rate compared to baseline LLM, with no statistically significant increase in omission error rate, across the high-stakes comorbidity set.

**Success threshold:** Commission errors < 5% of total flags in RAG condition for the four high-stakes categories.

**Failure condition:** The hypothesis is falsified if:
- Commission error rates in RAG condition are not significantly lower than baseline (p > 0.05), OR
- RAG condition shows a compensatory increase in omission errors (missing real comorbidities because the retriever fails to surface relevant passages), OR
- RAG commission rate remains > 10% for any single high-stakes category

A failure on omission errors would be equally important clinically and would redirect research toward retrieval recall optimization rather than generation grounding.

---

### Resource Requirements Estimate

| Resource | Estimate |
|---|---|
| Compute | 1× A100 40GB (or API credits ~$20–50 total) |
| Storage | < 5GB for synthetic EHR corpus and embeddings |
| Personnel | 1 ML engineer (3–5 weeks), 2 anesthesiologist collaborators (4–6 hours adjudication each) |
| Software | LangChain, FAISS/ChromaDB, HuggingFace Transformers, Synthea (all open-source) |
| Timeline | 6–8 weeks end-to-end |
| IRB | Minimal or exempt if using synthetic data; expedited if using de-identified retrospective data |

---

---

## Hypothesis 2: Source-Citation Explanation Format Produces Better-Calibrated Clinician Trust Than Confidence Scores Alone for AI-Generated Comorbidity Summaries

### Concrete, Testable Claim

Anesthesiologists and surgeons shown AI-generated preoperative comorbidity summaries with **source citations** (e.g., "Renal impairment flagged based on creatinine 2.1 mg/dL in lab result dated 2024-11-03 and nephrology note dated 2024-09-15") will demonstrate **better-calibrated trust** — measured as higher agreement with ground truth on accept/reject decisions and lower over-reliance on incorrect outputs — compared to clinicians shown the same summaries with only a **numeric confidence score** (e.g., "Confidence: 87%").

**Methodology:**
1. Generate **30–40 AI comorbidity summary vignettes** from the same RAG system described in Hypothesis 1, spanning three accuracy conditions: **(a)** fully correct, **(b)** commission error present (fabricated comorbidity), **(c)** omission error present (missed comorbidity)
2. Randomly assign each vignette to one of two explanation formats: **source-citation format** vs. **confidence-score format** (within-subjects counterbalanced design to control for case difficulty)
3. Recruit **20–30 anesthesiology residents and attendings** via departmental convenience sampling; present vignettes in a web-based survey tool (REDCap or Qualtrics)
4. For each vignette, participants rate: **(i)** their confidence in the AI output (1–7 Likert), **(ii)** their accept/reject decision for clinical use, and **(iii)** time to decision (captured automatically)
5. Compute **calibration score** = alignment between participant accept/reject decision and ground truth accuracy condition; compute **over-reliance rate** = proportion of incorrect outputs accepted as correct
6. Compare calibration scores and over-reliance rates between explanation format conditions using paired t-tests or Wilcoxon signed-rank tests

---

### Why This Is Achievable with Limited Compute

- This is primarily a **human-subjects behavioral study**, not a compute-intensive ML experiment
- Vignette generation requires only the RAG pipeline from Hypothesis 1 (already built)
- Survey administration via REDCap or Qualtrics is free or institutionally licensed
- No GPU required for the study itself; only the upstream vignette generation step uses compute
- Clinician recruitment via a single academic department is feasible without multi-site coordination
- Total cost is dominated by **researcher time**, not infrastructure
- This directly addresses Gap 3 and Gap 4 from the synthesis with a design that is well-precedented in health informatics and human factors literature

---

### Rationale Based on Proven Techniques

- The comparison between explanation formats for trust calibration is grounded in established human-computer interaction and XAI literature (`hassija2023interpreting`; `asan2020artificial`)
- Source citations are a natural language rationale format — shown in general XAI literature to be more comprehensible to non-technical users than numeric attribution scores (SHAP/LIME values), which require statistical literacy
- The specific operationalization of **calibrated trust as accept/reject alignment with ground truth** (rather than self-reported trust, which is susceptible to social desirability bias) is a methodologically stronger measure used in automation trust research
- The three accuracy conditions (correct, commission error, omission error) allow detection of asymmetric trust failures — a clinician may be well-calibrated for correct outputs but over-reliant specifically on commission errors, which is the most dangerous failure mode
- The within-subjects counterbalanced design controls for individual differences in baseline AI skepticism, which is known to vary substantially among clinicians (`asan2020artificial`)

---

### Measurable Prediction and Failure Condition

**Predicted outcome:** Source-citation format produces:
- ≥15 percentage point higher calibration score (correct accept/reject alignment) compared to confidence-score format
- Statistically significant reduction in over-reliance rate for commission-error vignettes (p < 0.05)
- No significant difference in decision time (ruling out a cognitive burden penalty for source citations)

**Failure condition:** The hypothesis is falsified if:
- Calibration scores do not differ significantly between explanation formats (p > 0.05), OR
- Source-citation format produces significantly longer decision times (> 30 seconds additional per vignette on average), indicating unacceptable cognitive burden in time-pressured preoperative workflow contexts, OR
- Neither format achieves > 70% calibration accuracy on commission-error vignettes, suggesting that explanation format is not the binding constraint on trust calibration and that other factors (e.g., training, workflow integration) must be addressed first

A null result on calibration difference would redirect design effort toward workflow integration and training interventions rather than explanation format optimization — itself a valuable finding for the field.

---

### Resource Requirements Estimate

| Resource | Estimate |
|---|---|
| Compute | Minimal — vignette generation only (~$10 API costs or existing GPU from Hypothesis 1) |
| Survey platform | REDCap (free at most academic medical centers) or Qualtrics (~$0 if institutionally licensed) |
| Personnel | 1 researcher (4–6 weeks design + recruitment + analysis), 20–30 clinician participants (30–45 min each) |
| Participant incentive | $20–30 gift card per participant (~$600–900 total) |
| IRB | Expedited review likely (survey study with clinical professionals, no patient data) |
| Timeline | 10–14 weeks including IRB, recruitment, data collection, and analysis |
| Statistical power | 20 participants × 40 vignettes = 800 observations; sufficient for medium effect size (d = 0.5) with 80% power in paired design |

---

## Summary Comparison

| Dimension | Hypothesis 1 (RAG Hallucination) | Hypothesis 2 (Explanation Format Trust) |
|---|---|---|
| **Primary gap addressed** | Gap 2 (hallucination in high-stakes retrieval) | Gap 3 + Gap 4 (trust calibration, XAI format) |
| **Dominant resource** | Compute + clinical adjudication | Researcher time + clinician participants |
| **Timeline** | 6–8 weeks | 10–14 weeks |
| **Failure teaches us** | RAG insufficient → need retrieval recall work | Format not binding → need training/workflow work |
| **Dependency** | Independent; can run first | Benefits from Hypothesis 1 outputs for vignettes |
| **Clinical safety relevance** | Direct (commission/omission error rates) | Indirect but adoption-critical (over-reliance prevention) |

Both hypotheses are designed to be **runnable sequentially or in parallel**, with Hypothesis 1 producing the vignette material that feeds Hypothesis 2, making them naturally complementary as a two-phase pilot research program.