# Merged Synthesis: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Cluster Overview

The literature converges around four thematic clusters relevant to designing and deploying a clinical insight bot for preoperative comorbidity retrieval: **(1) LLM/Chatbot Capabilities and Healthcare Utility**, **(2) Clinical Risk Assessment and Comorbidity Frameworks**, **(3) Clinician Trust, Adoption, and Human-AI Interaction**, and **(4) Explainability, Safety, and Governance**. Together, these clusters reveal a promising but incompletely validated pathway from general LLM capability to specialized preoperative clinical decision support.

---

## Cluster 1: LLM and Chatbot Capabilities in Healthcare

### Sources
`sallam2023chatgpt` · `clusmann2023future` · `lo2023impact` · `torous2021growing`

### Summary
Large language models such as ChatGPT demonstrate broad utility across healthcare domains—education, research synthesis, patient communication, and clinical decision support. Sallam (2023) found benefits cited in 85% of 60 reviewed records, including clinical practice assistance. Clusmann et al. (2023) confirmed that LLMs can retrieve, summarize, and paraphrase medical text at near-human levels, positioning them as viable front-ends for structured clinical information retrieval. Torous et al. (2021) demonstrated that chatbot architectures are already operationalized in mental health for symptom monitoring and psychoeducation, establishing a precedent for condition-specific clinical bots. Lo (2023) adds nuance: LLM performance is domain-dependent, with medical and health domains showing mixed results, underscoring the need for task-specific validation.

### Relevance to Preoperative Comorbidity Bot
These findings collectively support the *technical feasibility* of an LLM-based bot that retrieves and synthesizes preoperative comorbidity data from clinical notes, structured records, or knowledge bases. However, they also flag that general-purpose LLMs require domain-specific fine-tuning or retrieval-augmented generation (RAG) pipelines to achieve reliable clinical accuracy.

### Key Tensions
- High general utility vs. domain-specific performance variability
- Broad accessibility benefits vs. misinformation risk in high-stakes surgical contexts
- Preprint-heavy evidence base limits confidence in clinical deployment claims

---

## Cluster 2: Clinical Risk Assessment, Frailty, and Comorbidity Frameworks

### Sources
`church2020scoping`

### Summary
Church et al. (2020) provide the primary clinical anchor for this synthesis. The Clinical Frailty Scale (CFS)—a 1–9 judgement-based instrument evaluating comorbidity, functional status, and cognition—has demonstrated consistent predictive validity for adverse surgical outcomes (mortality, hospitalization, functional decline) across acute care, surgical, and community settings. Its feasibility across diverse populations makes it a natural target ontology for a preoperative comorbidity retrieval bot. The scoping review establishes that structured, multi-dimensional comorbidity assessment is both clinically necessary and operationally tractable.

### Relevance to Preoperative Comorbidity Bot
A clinical insight bot could automate or assist CFS scoring by retrieving relevant comorbidity signals (medications, diagnoses, functional status notes) from electronic health records (EHRs), reducing clinician burden and standardizing preoperative risk stratification. The CFS framework also provides a structured output schema the bot could populate or validate.

### Key Tensions
- CFS requires clinical judgement that pure NLP retrieval cannot fully replicate
- Search cut-off (2017) means newer validation studies—potentially including AI-assisted scoring—are not represented
- Heterogeneity in CFS application across studies complicates automated mapping

---

## Cluster 3: Clinician Trust, Adoption, and Human-AI Interaction

### Sources
`asan2020artificial` · `torous2021growing` · `sallam2023chatgpt`

### Summary
Asan et al. (2020) identify trust as the central psychological mechanism governing clinician adoption of AI decision support. Key trust determinants include transparency, explainability, reliability, and performance consistency. Critically, clinicians are more likely to adopt AI that *augments* rather than replaces their judgement—a design principle directly applicable to a preoperative comorbidity bot. Both over-trust (uncritical acceptance of erroneous outputs) and under-trust (rejection of accurate outputs) are identified as failure modes. Sallam (2023) corroborates that accountability gaps and error risks are primary concerns in clinical LLM deployment. Torous et al. (2021) demonstrate that digital divide and equity concerns can limit real-world adoption even when efficacy is demonstrated.

### Relevance to Preoperative Comorbidity Bot
The bot must be architected as a *decision-support tool*—surfacing retrieved comorbidity data with source attribution and confidence indicators—rather than as an autonomous risk classifier. Workflow integration (augmentation model) and transparent output formatting are non-negotiable design requirements for clinician adoption.

### Key Tensions
- Trust frameworks are largely conceptual, lacking empirical validation in surgical/perioperative contexts
- Trust calibration mechanisms (uncertainty quantification) are theorized but not standardized
- Specialty-specific trust norms may differ between anesthesiologists, surgeons, and internists

---

## Cluster 4: Explainability, Safety, and Governance

### Sources
`hassija2023interpreting` · `clusmann2023future` · `asan2020artificial` · `sallam2023chatgpt`

### Summary
Hassija et al. (2023) survey the XAI landscape, identifying SHAP, LIME, and attention-based methods as primary tools for making black-box model outputs interpretable. In healthcare, explainability is framed as both a trust enabler and a regulatory compliance requirement. Clusmann et al. (2023) and Sallam (2023) independently flag misinformation risk, lack of accountability, and data privacy as systemic governance concerns for clinical LLM deployment. Asan et al. (2020) operationalize explainability as a design feature—uncertainty quantification and interpretable outputs—rather than a post-hoc add-on.

### Relevance to Preoperative Comorbidity Bot
Every comorbidity retrieval output should carry an explanation layer: which source document or EHR field was retrieved, what confidence or relevance score was assigned, and what the model's reasoning pathway was. This is especially critical in preoperative contexts where erroneous comorbidity omission (e.g., missed anticoagulation history) can cause direct patient harm. Governance frameworks must address data provenance, audit trails, and liability allocation.

### Key Tensions
- No standardized benchmarks for evaluating XAI explanation quality in clinical settings
- XAI methods introduce their own approximation errors, potentially creating false confidence
- Regulatory frameworks for LLM-based clinical tools remain immature globally

---

## Gap 1: Absence of Domain-Specific Validation for Preoperative Comorbidity Retrieval

**Description:** No included study evaluates LLM or chatbot performance specifically on preoperative comorbidity identification tasks (e.g., extracting ASA classification inputs, CFS-relevant variables, or surgical risk factors from clinical notes). General LLM benchmarks (sallam2023chatgpt, clusmann2023future) and domain-mixed performance data (lo2023impact) cannot be extrapolated to this high-stakes, structured retrieval task.

**Impact:** High — without task-specific validation, clinical deployment carries unquantified patient safety risk.

**Methodological Need:** Prospective evaluation studies comparing bot-retrieved comorbidity profiles against gold-standard clinician assessments, using real EHR data from surgical cohorts.

---

## Gap 2: No Integration Framework Between LLM Retrieval and Structured Clinical Risk Scales

**Description:** Church et al. (2020) establish the CFS as a validated preoperative risk instrument, but no study maps LLM retrieval outputs to CFS scoring logic or other structured comorbidity frameworks (e.g., Charlson Comorbidity Index, ASA-PS). The bridge between unstructured NLP retrieval and structured clinical scoring is entirely absent from the literature.

**Impact:** High — without this bridge, bot outputs cannot be directly actionable in preoperative workflows.

**Methodological Need:** Ontology mapping studies and NLP pipeline development that translate free-text clinical note retrieval into structured CFS or CCI scores, with inter-rater reliability testing against clinical assessors.

---

## Gap 3: Clinician Trust Calibration in Surgical/Perioperative AI Contexts

**Description:** Asan et al. (2020) provide a general trust framework for clinical AI, but no empirical study examines trust formation, calibration, or failure modes specifically among surgeons, anesthesiologists, or perioperative nurses interacting with AI comorbidity tools. Trust dynamics in time-pressured, high-stakes preoperative environments likely differ substantially from general clinical settings.

**Impact:** Medium-High — miscalibrated trust (over or under) in a preoperative bot could lead to comorbidity omission or workflow rejection.

**Methodological Need:** Mixed-methods studies (surveys + think-aloud protocols) with perioperative clinicians evaluating trust responses to comorbidity bot outputs, including error scenarios.

---

## Gap 4: Explainability Standards for Clinical Retrieval Bots

**Description:** Hassija et al. (2023) survey XAI methods broadly, but no study defines or validates explainability standards specifically for clinical information retrieval bots (as opposed to predictive models). The appropriate granularity of explanation for a comorbidity retrieval output—source citation, confidence score, reasoning trace—is undefined in the literature.

**Impact:** Medium — without standardized explainability, regulatory approval and clinician trust are both impeded.

**Methodological Need:** Co-design studies with clinicians and regulators to define minimum explainability requirements for retrieval-augmented clinical bots, followed by usability testing of explanation formats.

---

## Gap 5: Safety, Liability, and Governance Frameworks for Preoperative AI Tools

**Description:** Clusmann et al. (2023) and Sallam (2023) identify governance gaps broadly, but no study addresses the specific liability allocation, audit trail requirements, or failure mode taxonomies relevant to AI-assisted preoperative assessment. Missed comorbidities (false negatives) in preoperative contexts carry direct, traceable patient harm pathways that require distinct governance treatment.

**Impact:** Medium-High — absence of governance frameworks is a primary barrier to institutional deployment.

**Methodological Need:** Legal-clinical interdisciplinary analyses of liability frameworks; development of preoperative AI safety checklists analogous to surgical safety checklists (WHO model).

---

## Gap 6: Equity and Access Dimensions of Preoperative AI Tools

**Description:** Torous et al. (2021) flag digital divide concerns in chatbot deployment, and Clusmann et al. (2023) note potential for LLMs to democratize medical knowledge. However, no study examines whether AI-assisted preoperative comorbidity retrieval could differentially benefit or harm patients from underserved populations (e.g., those with fragmented EHR records, non-English documentation, or limited prior care access).

**Impact:** Medium — equity implications are ethically significant and affect deployment decisions.

**Methodological Need:** Stratified performance analyses of comorbidity retrieval bots across patient populations with varying EHR completeness, documentation language, and socioeconomic profiles.

---

## Prioritized Opportunities

| Priority | Opportunity | Rationale | Linked Gaps |
|----------|-------------|-----------|-------------|
| **1 — Critical** | Develop and validate a preoperative comorbidity retrieval pipeline using RAG-augmented LLM against CFS/CCI gold standards in surgical EHR cohorts | Directly addresses the core application need; no existing evidence; highest patient safety impact | Gap 1, Gap 2 |
| **2 — High** | Build an ontology mapping layer translating LLM-retrieved clinical text to structured CFS scoring variables | Enables actionable, workflow-integrated outputs; technically tractable with existing NLP tools | Gap 2 |
| **3 — High** | Conduct perioperative clinician trust studies with error-injection scenarios to define calibration thresholds | Necessary precondition for safe adoption; trust miscalibration is a patient safety issue in surgical contexts | Gap 3 |
| **4 — Medium-High** | Co-design and pilot-test explainability output formats (source attribution + confidence tiers) with anesthesiologists and surgeons | Bridges XAI theory to clinical UX; low-cost, high-leverage design intervention | Gap 4 |
| **5 — Medium-High** | Develop a preoperative AI governance framework addressing false-negative liability, audit trails, and override protocols | Institutional prerequisite for deployment; can leverage existing surgical safety checklist models | Gap 5 |
| **6 — Medium** | Conduct equity analysis of bot performance across patients with sparse, multilingual, or fragmented EHR records | Ethical due diligence; informs deployment scope and data quality requirements | Gap 6 |

---

> **Synthesis Note:** The literature base reviewed is weighted toward general LLM capability and trust theory, with only one source (church2020scoping) directly addressing preoperative clinical risk frameworks. This asymmetry itself constitutes a structural gap: the preoperative comorbidity retrieval use case is technically motivated by the LLM literature but clinically grounded only in frailty assessment research. Future work must deliberately bridge these two bodies of evidence through applied, perioperative-specific evaluation studies.