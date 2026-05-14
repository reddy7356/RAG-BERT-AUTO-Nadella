# Novel Hypotheses: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Hypothesis 1: "Comorbidity Silence as Signal" — EHR Absence Patterns Outperform Presence Patterns for Surgical Risk Stratification

### Bold Claim
The *absence* of expected clinical documentation in EHR records — what a patient's chart conspicuously *lacks* given their demographic and diagnostic profile — is a stronger predictor of CFS score underestimation and adverse surgical outcomes than the presence of documented comorbidities. A retrieval bot trained to detect and flag **documentation gaps** (e.g., no medication reconciliation for a patient with hypertension diagnosis codes, no functional status note for a patient over 75) will outperform a bot trained purely on positive comorbidity extraction by ≥15% on sensitivity for high-risk CFS categories (CFS ≥ 5).

### Cross-Domain Inspiration
Drawn from **anomaly detection in cybersecurity** (absence of expected network traffic as intrusion signal) and **forensic accounting** (missing transactions as fraud indicator). In both fields, the null signal carries more diagnostic power than the positive signal in high-stakes classification tasks. Also inspired by **ecological absence data modeling** in species distribution science, where non-detection under high-detectability conditions is informative.

### Rationale Grounded in Literature Gaps
The synthesis identifies Gap 1 (no domain-specific validation) and Gap 2 (no bridge between LLM retrieval and structured scoring) but implicitly assumes the bot's value lies in *finding* documented comorbidities. However, Church et al. (2020) note that CFS scoring requires assessment of functional status and cognition — domains that are systematically under-documented in fragmented or time-pressured preoperative EHR workflows (Gap 6). Sallam (2023) and Clusmann et al. (2023) benchmark LLMs on retrieval of *present* information; no study examines whether LLMs can construct **expected documentation profiles** and identify deviations. The hypothesis inverts the retrieval paradigm: instead of asking "what comorbidities are documented?", ask "what should be documented here and isn't?"

### Measurable Prediction
- **Positive confirmation:** A RAG-augmented LLM prompted with a "documentation gap detection" schema (expected vs. observed fields per patient age/diagnosis profile) achieves ≥15 percentage points higher sensitivity for CFS ≥ 5 compared to a standard comorbidity extraction baseline, measured on a synthetic EHR dataset of ≥200 surgical patient records with known CFS ground truth.
- **Secondary metric:** Positive predictive value (PPV) for flagged gap cases ≥ 0.70 when validated against clinician-adjudicated risk assessments.

### Failure Condition
**Hypothesis is rejected if:** The gap-detection bot achieves <5 percentage points sensitivity improvement over the baseline extraction bot, OR if PPV for flagged gaps falls below 0.50 (indistinguishable from noise). Rejection would imply that documentation absence is confounded by documentation style variation rather than clinical risk signal.

### Feasibility Within 30-Minute GPU Window
- Construct a synthetic EHR dataset using GPT-4 or Llama-3 to generate 200 patient vignettes with known CFS scores (5 CFS categories × 40 patients), with deliberate documentation gaps injected in 50% of high-risk cases.
- Run two prompt conditions in parallel: (A) standard comorbidity extraction prompt; (B) gap-detection prompt using an "expected documentation checklist" schema derived from CFS variables.
- Compare sensitivity/specificity curves using sklearn metrics. Total inference time on a single A100: ~18–22 minutes for 200 cases at moderate context length.

### Estimated Risk Level
**High** — The core assumption (that absence patterns are systematically informative rather than random noise from documentation style) may not hold in real EHR data. However, if confirmed, this reframes the entire retrieval paradigm and opens a novel class of preoperative AI tools with no existing competition in the literature.

---

## Hypothesis 2: "Calibrated Disagreement as Trust Anchor" — Deliberately Surfacing Bot-Clinician Discordance Accelerates Trust Calibration and Reduces Comorbidity Omission Rates

### Bold Claim
A preoperative comorbidity bot that is explicitly designed to **surface and quantify its disagreement with prior clinician assessments** — rather than converging toward or deferring to clinician input — will produce *better-calibrated trust* in perioperative clinicians and reduce comorbidity omission rates by ≥20% compared to a bot that presents outputs without comparative context. Paradoxically, a bot that "argues back" in structured, evidence-cited form will be trusted *more appropriately* (neither over- nor under-trusted) than one that silently confirms clinical impressions.

### Cross-Domain Inspiration
Drawn from **adversarial collaboration protocols in psychology** (Kahneman/Klein structured disagreement framework) and **red team/blue team security audits**, where institutionalized disagreement surfaces blind spots that consensus-seeking systems miss. Also inspired by **differential diagnosis engines in radiology** (e.g., Isabel DDx), which deliberately present competing hypotheses rather than single confident outputs — a design pattern shown to reduce anchoring bias in diagnostic reasoning.

### Rationale Grounded in Literature Gaps
Asan et al. (2020) identify both over-trust and under-trust as failure modes but offer no mechanism to *actively calibrate* trust during interaction (Gap 3). The synthesis's Cluster 3 notes that trust frameworks are "largely conceptual, lacking empirical validation." Current bot design philosophy follows an augmentation model — surface data, let clinicians decide — which preserves clinician autonomy but does nothing to correct the anchoring bias that causes comorbidity omission (a clinician who has already mentally categorized a patient as "low risk" will under-weight bot-retrieved contradicting signals). The hypothesis proposes that **structured discordance presentation** — "Bot assessment: CFS 6 | Your prior note: CFS 3 | Discordance sources: [3 retrieved EHR signals]" — activates System 2 reasoning in clinicians and breaks anchoring, a mechanism supported by dual-process theory (Kahneman, 2011) entirely absent from the clinical AI literature reviewed.

### Measurable Prediction
- **Primary metric:** In a simulated preoperative assessment task with LLM-generated patient vignettes, clinicians shown "discordance-surfacing" bot outputs will identify ≥20% more injected comorbidities (ground-truth positive cases) compared to clinicians shown standard "augmentation" bot outputs, measured by recall on a 30-case vignette battery.
- **Trust calibration metric:** Brier score for clinician confidence-accuracy alignment will be ≤0.15 in the discordance condition vs. ≥0.22 in the standard condition (lower = better calibrated).
- **Feasibility proxy (GPU test):** Generate 30 synthetic patient vignettes with known comorbidity profiles; produce two output format variants (standard vs. discordance-surfacing) using a prompted LLM; evaluate output quality and discordance signal clarity via automated scoring against ground truth.

### Failure Condition
**Hypothesis is rejected if:** Comorbidity recall improvement in the discordance condition is <5 percentage points compared to standard output, OR if qualitative coding of clinician responses (simulated via LLM-as-clinician proxy in the GPU test) shows discordance framing produces refusal/dismissal responses in >40% of cases (indicating reactance rather than engagement). Rejection would support the null hypothesis that discordance framing triggers defensive dismissal rather than reflective re-evaluation.

### Feasibility Within 30-Minute GPU Window
- Use a prompted LLM (e.g., Mistral-7B or Llama-3-8B) to generate 30 surgical patient vignettes with embedded comorbidities at two risk levels.
- Produce two output format variants per vignette: (A) standard comorbidity list with source citations; (B) discordance-surfacing format with explicit comparison to a "prior clinician note" (synthetically generated at a lower risk level).
- Use a second LLM instance as a "simulated clinician" to respond to each format, then score comorbidity identification recall automatically.
- Total inference: ~25 minutes on a single GPU for 60 total output generations + automated scoring.

### Estimated Risk Level
**Medium-High** — The LLM-as-clinician proxy is an imperfect stand-in for real clinician behavior, making the GPU feasibility test a proof-of-concept rather than definitive validation. The core behavioral mechanism (discordance → anchoring disruption) is theoretically well-grounded but untested in perioperative AI contexts. The risk is that reactance effects dominate in real clinical settings, which the GPU test cannot fully detect — but the hypothesis remains falsifiable at that later stage.

---

## Hypothesis 3 (Bonus): "Comorbidity Retrieval Degrades Gracefully Along a Predictable Entropy Curve" — EHR Fragmentation Follows a Detectable Information-Theoretic Signature That Can Pre-Screen Retrieval Reliability Before Clinical Use

### Bold Claim
The *reliability* of LLM-based comorbidity retrieval is not randomly distributed across patients but follows a **predictable entropy curve** tied to measurable EHR structural features (number of distinct note authors, note length variance, ICD code density, time gaps between encounters). A lightweight pre-screening classifier trained on these structural EHR features — requiring no clinical content analysis — can predict retrieval reliability with AUC ≥ 0.80, enabling the bot to flag its own outputs as "high confidence / low confidence / unreliable — clinician verification required" *before* retrieval errors reach the clinician.

### Cross-Domain Inspiration
Drawn from **information theory and signal processing** (Shannon entropy as a measure of source reliability) and **self-supervised uncertainty estimation in computer vision** (models that learn to predict their own failure modes from input statistics rather than output probabilities). Also analogous to **GPS signal quality indicators** in navigation systems — the device reports its own positional uncertainty based on satellite geometry before you rely on the route.

### Rationale Grounded in Literature Gaps
Gap 6 (equity and fragmented EHR records) and Gap 4 (explainability standards) are currently treated as separate problems, but this hypothesis unifies them: fragmented EHR records are not just an equity issue but an *information-theoretic* problem with a computable signature. No existing study (per the synthesis) examines whether LLM retrieval confidence can be predicted from EHR structural metadata rather than from model output logits — a critical gap because logit-based confidence is notoriously miscalibrated in LLMs (Sallam 2023 implicitly; Hassija 2023 explicitly on XAI limitations). A pre-retrieval reliability screen would satisfy Gap 4's explainability requirements at the *input* stage rather than the output stage, a genuinely novel architectural inversion.

### Measurable Prediction
- **Primary metric:** A logistic regression or lightweight gradient-boosted classifier trained on ≤10 EHR structural features (computable in seconds) achieves AUC ≥ 0.80 for predicting whether LLM comorbidity retrieval will achieve F1 ≥ 0.75 on a synthetic dataset of 300 patient records with varying structural fragmentation profiles.
- **Entropy correlation:** Shannon entropy of ICD code temporal distribution will correlate with retrieval F1 at r ≤ −0.40 (higher entropy = lower retrieval quality).

### Failure Condition
**Rejected if:** Classifier AUC < 0.65 (indistinguishable from random prediction of retrieval reliability), or if entropy-F1 correlation magnitude is < 0.20, indicating that EHR structural features carry no predictive signal about retrieval quality.

### Feasibility Within 30-Minute GPU Window
- Generate 300 synthetic EHR records using a templated LLM generation script with parameterized fragmentation levels (3 fragmentation tiers × 100 records).
- Run comorbidity retrieval on all 300 records; compute F1 per record against injected ground truth.
- Extract 8–10 structural features (note count, author count, ICD density, temporal gaps) and train sklearn classifier. Total time: ~20 minutes GPU + 5 minutes CPU for classifier training.

### Estimated Risk Level
**Medium** — The synthetic EHR generation introduces construct validity risk (real EHR fragmentation may not map cleanly to parameterized synthetic variation). However, the information-theoretic framework is robust and the classifier approach is computationally trivial, making this the most technically conservative of the three hypotheses while remaining conceptually novel.

---

## Summary Comparison Table

| | Hypothesis 1 | Hypothesis 2 | Hypothesis 3 |
|---|---|---|---|
| **Core Inversion** | Absence > Presence as signal | Disagreement > Agreement as trust anchor | Pre-retrieval > Post-retrieval reliability screening |
| **Primary Gap Addressed** | Gap 1 + Gap 2 | Gap 3 + Gap 4 | Gap 4 + Gap 6 |
| **Cross-Domain Field** | Cybersecurity / Ecology | Psychology / Red-teaming | Information Theory / Computer Vision |
| **Rejection Threshold** | <5pp sensitivity gain | <5pp recall gain OR >40% dismissal | AUC <0.65 |
| **Risk Level** | High | Medium-High | Medium |
| **GPU Feasibility** | ✅ ~20 min | ✅ ~25 min | ✅ ~25 min |
| **Paradigm Shift Potential** | Reframes retrieval objective | Reframes bot-clinician interaction model | Reframes explainability timing |