# Hypotheses for Clinical Insight Bot: Preoperative Comorbidity Retrieval

---

## Hypothesis 1: RAG-Augmented LLM Outperforms Prompt-Only LLM on Structured Comorbidity Extraction from Clinical Notes

### Concrete, Testable Claim

A retrieval-augmented generation (RAG) pipeline built on a mid-size open-source LLM (e.g., Llama-3-8B or Mistral-7B) will achieve **≥15 percentage points higher F1 score** on extracting Charlson Comorbidity Index (CCI) variables from de-identified preoperative clinical notes compared to the same base LLM used with prompt engineering alone (zero-shot or few-shot), when evaluated against a clinician-adjudicated gold standard.

**Methodology:**

1. **Dataset construction:** Curate 200–400 de-identified preoperative anesthesia/admission notes from a single institution's surgical cohort (retrospective). Two trained clinicians independently annotate each note for the 17 CCI comorbidity categories (e.g., myocardial infarction, diabetes with complications, renal disease). Resolve disagreements via a third adjudicator. This produces the gold-standard label set.

2. **System A — Prompt-only baseline:** Feed each note directly into the LLM with a structured prompt: *"Extract all comorbidities relevant to the Charlson Comorbidity Index from the following clinical note. List each present condition."* Use both zero-shot and 5-shot variants; report the better performer.

3. **System B — RAG pipeline:** Build a lightweight vector store (FAISS or ChromaDB) indexed with: (a) CCI definition documents, (b) ICD-10 coding guidelines for each CCI category, (c) 50 annotated example note snippets per comorbidity class. At inference, retrieve the top-3 most relevant chunks per query note segment, inject into context window, then generate structured extraction. Use the same base LLM as System A.

4. **Evaluation:** Compute per-category and macro-averaged precision, recall, and F1. Measure false-negative rate specifically (missed comorbidities), which is the primary patient safety concern. Run McNemar's test for statistical significance at α = 0.05.

5. **Error analysis:** Manually review 50 false negatives per system to categorize failure modes: ambiguous phrasing, abbreviation handling, implicit vs. explicit documentation.

---

### Why This Is Achievable with Limited Compute

- Llama-3-8B or Mistral-7B runs on a single A100 (40GB) or two consumer-grade RTX 3090s. No fine-tuning is required in the initial experiment — this is purely inference-time evaluation.
- FAISS vector indexing of a small knowledge base (~500 documents) completes in under 10 minutes on CPU.
- Annotation of 300 notes by two clinicians is approximately 60–80 hours total clinical time — feasible as a research collaboration with one academic medical center.
- Total GPU-hours for full evaluation: approximately 20–40 hours, well within a free-tier academic cloud allocation or a single lab GPU machine running over a week.
- No proprietary API costs if using open-weight models; avoids PHI transmission to third-party services.

---

### Rationale Based on Proven Techniques

- RAG consistently outperforms prompt-only LLMs on knowledge-intensive retrieval tasks, as demonstrated across open-domain QA and medical question answering benchmarks (e.g., MedRAG, BioASQ evaluations). The mechanism is well-understood: grounding generation in retrieved evidence reduces hallucination and improves recall of specific factual categories.
- The CCI provides a closed, enumerable ontology of 17 categories — this bounded structure makes the retrieval task tractable and evaluation unambiguous, unlike open-ended clinical summarization.
- Clinical NLP extraction of structured variables from free text is a mature subfield with established methodology (NER, slot-filling). RAG applies this established paradigm without requiring task-specific model training.
- The false-negative emphasis is methodologically motivated: in preoperative contexts, missing a comorbidity (e.g., undetected renal failure affecting anesthetic dosing) is more dangerous than a false positive, so recall-weighted metrics are clinically appropriate.

---

### Measurable Prediction and Failure Conditions

| Metric | Predicted Outcome | Failure Condition |
|---|---|---|
| Macro-F1 (RAG vs. prompt-only) | RAG ≥ 0.78; prompt-only ≤ 0.63 | RAG F1 < 0.70 or gap < 10 pp |
| False-negative rate | RAG ≤ 12%; prompt-only ≥ 25% | RAG false-negative rate > 20% |
| Inter-annotator agreement (gold standard) | Cohen's κ ≥ 0.75 | κ < 0.65 invalidates gold standard reliability |
| Statistical significance | McNemar p < 0.05 | p ≥ 0.05 means no reliable difference |

**The hypothesis fails if:** RAG does not achieve at least a 15 pp F1 improvement, or if RAG's false-negative rate exceeds 20% on high-severity comorbidities (renal, cardiac, hepatic categories). Failure would indicate that retrieval grounding alone is insufficient and that fine-tuning on clinical notes is necessary — a meaningful and actionable negative result.

---

### Resource Requirements Estimate

| Resource | Estimate |
|---|---|
| GPU compute | 1× A100 40GB or 2× RTX 3090; ~30 GPU-hours |
| Clinical annotation time | 2 clinicians × 40 hours = 80 person-hours |
| Data curation and preprocessing | 40 engineering hours |
| Vector store setup and RAG pipeline | 20 engineering hours |
| Evaluation scripting | 15 engineering hours |
| Total calendar time | 6–10 weeks (part-time) |
| Estimated cost | ~$150–300 cloud compute; personnel time is the dominant cost |

---

---

## Hypothesis 2: Source-Attributed Explanation Outputs Increase Clinician Trust Calibration Compared to Bare Comorbidity Lists in Simulated Preoperative Review

### Concrete, Testable Claim

Perioperative clinicians (anesthesiologists and surgical residents) who receive bot outputs formatted with **source attribution and confidence tiers** will demonstrate significantly better trust calibration — defined as higher agreement with the gold standard when the bot is correct and higher override rates when the bot is incorrect — compared to clinicians receiving identical comorbidity data presented as an unattributed list. Specifically, the explained-output group will show **≥20% higher correct override rate on injected errors** and **no significant difference in acceptance rate on correct outputs**, measured in a controlled within-subjects simulation study.

**Methodology:**

1. **Stimulus development:** Using outputs from a prototype comorbidity retrieval bot (can be the RAG system from Hypothesis 1, or a simpler rule-based system for independence), prepare two matched output formats for 30 simulated preoperative cases:
   - **Format A (bare list):** *"Identified comorbidities: Type 2 Diabetes, Chronic Kidney Disease Stage 3, Prior MI."*
   - **Format B (explained output):** Same comorbidities listed, each accompanied by: source field (e.g., *"Source: Cardiology consult note, 2023-11-14"*), a confidence tier (*"High confidence — explicitly stated"* vs. *"Moderate confidence — inferred from medication list"*), and a brief retrieval snippet (one sentence from the source document).

2. **Error injection:** In 10 of 30 cases, deliberately introduce one plausible false comorbidity (e.g., adding "Cirrhosis" when only mild hepatic steatosis is documented) or omit one genuine comorbidity. Clinicians are not informed which cases contain errors.

3. **Participants:** Recruit 24–30 perioperative clinicians (anesthesiology attendings, fellows, surgical residents) via a single academic medical center. Use a within-subjects counterbalanced design: each participant reviews 15 cases in Format A and 15 in Format B, with case sets matched for complexity and error rate. Randomize format-case assignment.

4. **Measures:**
   - **Primary:** Override rate on error-injected cases (correct behavior = overriding the bot's wrong output).
   - **Secondary:** Acceptance rate on correct cases (correct behavior = accepting accurate output without unnecessary override); time-on-task; self-reported confidence (Likert scale); trust questionnaire (adapted from the Trust in Automation scale, Jian et al. 2000).
   - **Calibration composite score:** Computed as (correct overrides on errors + correct acceptances on accurate cases) / total cases — a single metric capturing both trust directions.

5. **Analysis:** Paired t-tests or Wilcoxon signed-rank tests comparing Format A vs. Format B on each measure. Logistic mixed-effects model with participant as random effect to account for individual trust baselines.

---

### Why This Is Achievable with Limited Compute

- This is primarily a **human subjects study**, not a compute-intensive ML experiment. The computational component (generating bot outputs for 30 cases) requires minimal resources — even a simple keyword extraction or rule-based system suffices to generate realistic stimuli, decoupling this hypothesis from large-model dependencies.
- The study can be conducted entirely on paper or via a lightweight REDCap/Qualtrics survey interface — no EHR integration required.
- 24–30 participants is a feasible recruitment target for a single academic medical center over 8–12 weeks, particularly with departmental collaboration.
- No GPU resources are required for the study itself. Stimulus generation using an open-source LLM requires at most 2–3 GPU-hours.
- IRB approval for a simulation study using de-identified cases and no patient contact is typically expedited review.

---

### Rationale Based on Proven Techniques

- The augmentation model for human-AI teaming is well-established: humans perform best when AI provides explanations that enable verification rather than demanding blind acceptance (consistent with Asan et al., 2020's trust framework and the broader XAI literature reviewed by Hassija et al., 2023).
- Source attribution is a proven trust-enabling mechanism in information retrieval systems generally (analogous to citation in search engines) and has specific precedent in clinical decision support literature, where provenance of recommendations increases physician acceptance.
- Confidence tiering maps directly to uncertainty quantification principles: presenting graded confidence rather than binary outputs is known to improve human calibration in forecasting and diagnostic tasks.
- The within-subjects design controls for individual differences in baseline AI trust — a significant confound given the synthesis's identification of specialty-specific trust norms — and maximizes statistical power with a small sample.
- Error injection methodology is a validated approach in clinical decision support evaluation (analogous to alert fatigue studies in CPOE systems) and directly tests the failure mode most relevant to patient safety: will clinicians catch bot errors?

---

### Measurable Prediction and Failure Conditions

| Metric | Predicted Outcome | Failure Condition |
|---|---|---|
| Correct override rate on error cases | Format B ≥ 65%; Format A ≤ 45% | No significant difference (p ≥ 0.05) or Format B < 55% |
| Correct acceptance rate on accurate cases | Both formats ≥ 75%; no significant difference between formats | Format B acceptance significantly lower than Format A (explanation induces over-scrutiny) |
| Calibration composite score | Format B ≥ 0.72; Format A ≤ 0.58 | Gap < 0.10 absolute points |
| Time-on-task | Format B adds ≤ 45 seconds per case vs. Format A | Format B adds > 2 minutes per case (clinically impractical) |
| Self-reported trust (Likert) | Format B rated higher on transparency items | No difference on any trust subscale |

**The hypothesis fails if:** Source attribution does not significantly improve correct override rates on error-injected cases, or if it introduces unacceptable workflow overhead (>2 minutes per case). A particularly important failure mode is the **explanation-induced complacency** pattern: if Format B actually lowers override rates by making errors appear more authoritative through false provenance, this is a critical safety-relevant negative finding that directly informs redesign requirements.

**The hypothesis partially succeeds** if Format B improves error detection but also reduces acceptance of correct outputs (over-trust disruption) — this would indicate explanation granularity needs recalibration, a specific and actionable design conclusion.

---

### Resource Requirements Estimate

| Resource | Estimate |
|---|---|
| Stimulus development (30 cases, 2 formats) | 40 engineering + 20 clinical hours |
| Survey platform setup (REDCap/Qualtrics) | 15 engineering hours |
| Participant recruitment and scheduling | 20 coordination hours |
| Data collection (24–30 participants × ~45 min) | ~22 hours participant time; minimal researcher time per session |
| Statistical analysis | 15 analyst hours |
| GPU compute for stimulus generation | < 3 GPU-hours (negligible) |
| Total calendar time | 10–14 weeks including IRB |
| Estimated cost | ~$500–1,500 (participant incentives); minimal compute cost |

---

---

## Summary Comparison

| Dimension | Hypothesis 1 (RAG vs. Prompt-Only) | Hypothesis 2 (Explanation Format) |
|---|---|---|
| **Primary gap addressed** | Gap 1 + Gap 2: Task-specific validation and retrieval-to-scoring bridge | Gap 3 + Gap 4: Trust calibration and explainability standards |
| **Core method** | Comparative NLP evaluation on annotated EHR corpus | Controlled within-subjects human factors simulation |
| **Dominant resource** | GPU compute + clinical annotation time | Clinical participant recruitment + survey design |
| **Risk of failure** | Moderate — RAG advantage is well-established but clinical note variability is high | Moderate — explanation benefits are theorized but over-explanation effects are plausible |
| **Failure informativeness** | High — negative result specifies need for fine-tuning | High — negative result specifies explanation redesign requirements |
| **Time to first results** | 8–12 weeks | 12–16 weeks (IRB adds time) |
| **Dependency on each other** | Independent; can run in parallel | Independent; bot outputs can be synthetic |

Both hypotheses are designed to produce **actionable findings regardless of outcome direction**, which is the practical standard for hypothesis quality in applied clinical AI research where null results carry direct design implications.