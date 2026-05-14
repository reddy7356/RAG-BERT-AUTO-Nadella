# Merged Synthesis: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Cluster Overview

The literature converges around three thematic clusters relevant to building a clinical insight bot for preoperative comorbidity retrieval: **(1) LLM/AI capabilities and risks in clinical settings**, **(2) clinician trust, explainability, and adoption of AI decision support**, and **(3) structured comorbidity and frailty assessment frameworks for perioperative risk**. Together, these clusters define the technical foundation, the human-factors constraints, and the clinical content requirements that any such system must address. Six discrete research gaps emerge from the intersections and silences across these clusters.

---

## Cluster 1: LLM and AI Capabilities in Clinical Practice

### Sources
- `sallam2023chatgpt` — Systematic review of ChatGPT in healthcare (n=60 records)
- `clusmann2023future` — Narrative review of LLM capabilities and risks in medicine
- `torous2021growing` — Review of chatbots and digital tools in psychiatric care

### Synthesis

These three sources collectively establish that LLMs and AI-driven chatbots have demonstrated meaningful utility across a spectrum of clinical tasks — including question answering, clinical documentation support, patient communication, and symptom monitoring — but share a consistent set of failure modes that are especially consequential in high-stakes perioperative contexts.

**Demonstrated strengths** include near-human performance on medical licensing benchmarks (`clusmann2023future`), broad clinician-cited benefits in 85% of reviewed records (`sallam2023chatgpt`), and feasibility of chatbot-driven engagement in clinical populations (`torous2021growing`). These findings suggest that an LLM-based comorbidity retrieval bot is technically plausible.

**Shared limitations** are equally consistent: hallucination and confident misinformation generation (`sallam2023chatgpt`; `clusmann2023future`), lack of accountability structures, absence of standardized clinical evaluation benchmarks, and evidence bases dominated by preprints or short-duration studies (`torous2021growing`). In the preoperative domain, where inaccurate comorbidity retrieval could directly affect anesthetic planning or surgical risk stratification, hallucination is not merely an inconvenience but a patient safety hazard.

A notable gap within this cluster is the near-total absence of LLM evaluation studies specifically targeting **structured preoperative data retrieval** — the task of accurately extracting, summarizing, and flagging comorbidities (e.g., cardiac disease, renal impairment, coagulopathy) from heterogeneous electronic health record (EHR) sources. Existing benchmarks focus on general medical knowledge rather than perioperative-specific retrieval accuracy.

---

## Cluster 2: Clinician Trust, Explainability, and Workflow Integration

### Sources
- `asan2020artificial` — Conceptual review of clinician trust in AI systems
- `hassija2023interpreting` — Systematic review of explainable AI (XAI) methods

### Synthesis

Even a technically accurate comorbidity retrieval bot will fail in practice if clinicians do not trust its outputs or cannot interpret its reasoning. These two sources frame the adoption problem in complementary ways.

`asan2020artificial` identifies **calibrated trust** — neither over-trust nor under-trust — as the critical psychological target for AI adoption. The key determinants are AI transparency, demonstrated accuracy in context, explainability of outputs, and alignment with existing clinical workflows. Crucially, trust is not static; it must be actively maintained through ongoing human oversight and interpretable outputs. For a preoperative bot, this implies that outputs must be legible to anesthesiologists and surgeons within their existing pre-assessment workflows, not merely technically correct.

`hassija2023interpreting` provides the technical counterpart: XAI methods such as SHAP and LIME can surface feature importance (e.g., "flagged renal impairment based on creatinine values in three notes from the past 6 months") and counterfactual reasoning (e.g., "if eGFR were >60, this flag would not be raised"), both of which are clinically actionable explanation formats. However, XAI methods involve fidelity-simplicity trade-offs, are computationally expensive, and require user-centered design to be comprehensible to non-technical clinicians.

Together, these sources argue that a preoperative comorbidity bot must be designed as an **explainable, workflow-integrated system** rather than a black-box output generator. The absence of empirical studies measuring clinician trust calibration for AI-generated preoperative summaries specifically represents a significant gap.

---

## Cluster 3: Structured Comorbidity and Frailty Assessment for Perioperative Risk

### Sources
- `church2020scoping` — Scoping review of the Clinical Frailty Scale (CFS) across clinical settings

### Synthesis

This cluster provides the **clinical content substrate** that the bot must retrieve and represent. The CFS scoping review (`church2020scoping`) demonstrates that validated, structured instruments already exist for capturing the multidimensional comorbidity burden relevant to perioperative risk — spanning functional status, cognitive impairment, and disease burden across a 1–9 scale. The CFS has demonstrated predictive validity for mortality, institutionalization, and functional decline in surgical populations, and has been adopted across emergency, ICU, and surgical contexts.

This source anchors several design requirements for a comorbidity retrieval bot:

1. **Structured output targets**: The bot's retrieval task is not merely to list diagnoses, but to assemble information relevant to validated risk instruments (CFS, ASA-PS, RCRI, etc.).
2. **Heterogeneous data sources**: CFS scoring draws on functional history, cognitive assessment, and comorbidity data that may be distributed across clinical notes, nursing assessments, and problem lists — requiring multi-source retrieval.
3. **Temporal sensitivity**: Frailty and comorbidity status change over time; the bot must retrieve and date-stamp clinically current information rather than historical diagnoses.

A critical gap is the absence of NLP or LLM validation studies that benchmark automated comorbidity extraction against CFS or equivalent perioperative risk scores, using real EHR data with clinician-adjudicated ground truth.

---

## Gap 1: Absence of Perioperative-Specific LLM Benchmarks

**Description:** No identified study evaluates LLM or chatbot performance specifically on the task of preoperative comorbidity retrieval from EHR data. Existing benchmarks (`clusmann2023future`; `sallam2023chatgpt`) address general medical knowledge, not structured clinical data extraction for surgical risk assessment.

**Implication:** Without domain-specific benchmarks, it is impossible to determine whether general LLM capabilities transfer to this safety-critical retrieval task, or to set minimum performance thresholds for clinical deployment.

**Bridging sources:** `sallam2023chatgpt` × `church2020scoping`

---

## Gap 2: Hallucination Risk in High-Stakes Structured Retrieval

**Description:** Hallucination is documented as a consistent LLM failure mode (`sallam2023chatgpt`; `clusmann2023future`), but no studies have characterized hallucination rates or patterns specifically in comorbidity retrieval tasks where fabricated diagnoses or missed contraindications carry direct patient safety consequences.

**Implication:** The acceptable hallucination tolerance for a preoperative bot is effectively zero for certain comorbidities (e.g., malignant hyperthermia susceptibility, anticoagulation status). Current evidence does not establish whether retrieval-augmented generation (RAG) or other grounding strategies reduce hallucination to clinically acceptable levels in this context.

**Bridging sources:** `clusmann2023future` × `church2020scoping`

---

## Gap 3: Clinician Trust Calibration for AI-Generated Preoperative Summaries

**Description:** `asan2020artificial` establishes trust calibration as essential but provides no empirical data from perioperative settings. No studies measure how anesthesiologists or surgeons calibrate trust in AI-generated comorbidity summaries, or what explanation formats (feature importance, source citations, confidence intervals) best support appropriate reliance.

**Implication:** A bot deployed without trust calibration evidence risks systematic over-reliance (clinicians accept incorrect outputs) or under-reliance (clinicians ignore correct outputs), both of which negate clinical value.

**Bridging sources:** `asan2020artificial` × `hassija2023interpreting`

---

## Gap 4: XAI Method Validation in Preoperative Clinical Workflows

**Description:** `hassija2023interpreting` reviews XAI methods but notes that clinician comprehension of XAI outputs varies and requires user-centered design. No studies validate which XAI explanation formats (SHAP, LIME, natural language rationales, source citations) are interpretable and actionable for clinicians conducting preoperative assessments under time pressure.

**Implication:** Deploying XAI without workflow-validated explanation formats may add cognitive burden rather than supporting decision-making in fast-paced pre-assessment environments.

**Bridging sources:** `hassija2023interpreting` × `asan2020artificial`

---

## Gap 5: Multi-Source EHR Integration for Frailty-Relevant Data Retrieval

**Description:** `church2020scoping` identifies that frailty and comorbidity assessment requires data from heterogeneous EHR sources (clinical notes, problem lists, nursing assessments, lab results). No reviewed studies address how LLM-based bots should architect multi-source retrieval pipelines to assemble CFS-relevant or equivalent perioperative risk data, or evaluate retrieval completeness across EHR data types.

**Implication:** A bot that retrieves only structured diagnosis codes will miss functionally significant comorbidities documented only in free-text notes, producing systematically incomplete risk profiles.

**Bridging sources:** `church2020scoping` × `clusmann2023future`

---

## Gap 6: Regulatory, Accountability, and Governance Frameworks for Perioperative AI Bots

**Description:** Multiple sources flag lack of accountability (`sallam2023chatgpt`), underdeveloped regulatory frameworks (`torous2021growing`), and governance needs (`clusmann2023future`) as unresolved problems for clinical AI. No source addresses the specific regulatory classification, liability allocation, or audit trail requirements for an AI system that contributes to preoperative risk assessment — a context with direct medicolegal implications.

**Implication:** Without clear governance frameworks, institutions cannot safely deploy comorbidity retrieval bots even if technical performance is adequate, as accountability for AI-contributed errors in surgical outcomes remains legally and ethically unresolved.

**Bridging sources:** `sallam2023chatgpt` × `asan2020artificial` × `torous2021growing`

---

## Prioritized Opportunities

| Priority | Opportunity | Rationale | Key Gaps Addressed |
|----------|-------------|-----------|-------------------|
| **1 — Highest** | Develop and validate a **perioperative-specific LLM benchmark dataset** using clinician-adjudicated EHR cases with ground-truth comorbidity profiles mapped to CFS and ASA-PS scores | Foundational prerequisite for all downstream evaluation; no such benchmark exists; directly enables safety assessment before deployment | Gap 1, Gap 2 |
| **2 — High** | Conduct **hallucination characterization studies** for retrieval-augmented generation (RAG) architectures applied to preoperative comorbidity extraction, with specific focus on omission errors (missed comorbidities) and commission errors (fabricated diagnoses) | Patient safety imperative; hallucination in this context is a direct harm pathway; RAG is the most promising mitigation but lacks perioperative validation | Gap 2, Gap 5 |
| **3 — High** | Run **user-centered design studies** with anesthesiologists and surgeons to identify which XAI explanation formats (source citations, confidence scores, natural language rationales) support calibrated trust within pre-assessment workflow time constraints | Trust calibration is the adoption bottleneck; XAI formats must be validated in context before deployment; relatively low-cost formative research | Gap 3, Gap 4 |
| **4 — Medium** | Build and evaluate a **multi-source EHR retrieval pipeline** that integrates structured data (ICD codes, labs) with unstructured clinical notes to assemble complete frailty-relevant comorbidity profiles, benchmarked against manual chart review | Addresses the architectural gap between what LLMs can process and what perioperative risk instruments require; technically tractable with current RAG and NLP tooling | Gap 5, Gap 1 |
| **5 — Medium** | Develop **institutional governance templates** for preoperative AI bots, including regulatory classification guidance (SaMD frameworks), liability allocation protocols, and mandatory audit trail specifications | Enables institutional adoption even before all technical gaps are closed; governance frameworks are a prerequisite for IRB approval of deployment studies | Gap 6 |
| **6 — Longer-term** | Conduct **prospective clinical trials** measuring patient outcomes (surgical complications, length of stay, cancellation rates) in units using AI-assisted preoperative comorbidity retrieval versus standard care | Ultimate validation of clinical value; feasible only after Priorities 1–4 are addressed; required for regulatory clearance and guideline inclusion | Gap 1, Gap 2, Gap 3, Gap 6 |

---

*Synthesis produced from 6 source cards. Topic: clinical insight bot to retrieve preoperative comorbidity.*