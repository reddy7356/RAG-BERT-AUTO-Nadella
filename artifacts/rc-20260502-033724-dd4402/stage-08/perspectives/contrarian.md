# Contrarian Hypotheses: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Framing Note

The synthesis presents a technically optimistic, adoption-focused narrative: LLMs are capable, trust is calibratable, explainability is achievable, and the primary gaps are engineering and validation problems awaiting methodological solutions. The contrarian analysis below challenges three foundational assumptions embedded in this framing that the literature reviewed largely accepts without scrutiny.

---

## Contrarian Hypothesis 1: The Comorbidity Retrieval Bot Solves the Wrong Problem — Preoperative Risk Failure Is Not an Information Retrieval Problem

### Challenge to the Mainstream Assumption

The synthesis assumes, without direct evidence, that **inadequate preoperative comorbidity identification is primarily caused by information retrieval failures** — clinicians missing documented data in the EHR. This assumption drives the entire technical architecture toward RAG pipelines, NLP extraction, and CFS scoring automation.

This assumption is almost certainly wrong, or at minimum, radically incomplete.

### Evidence and Reasoning Against the Mainstream View

**What actually causes preoperative comorbidity failures?**

The adverse events literature in perioperative medicine consistently identifies failure modes that are *not* retrieval problems:

1. **Undocumented comorbidities**: A substantial proportion of clinically significant comorbidities — particularly functional decline, informal alcohol use, undiagnosed sleep apnea, and medication non-adherence — are never entered into structured EHR fields or clinical notes in the first place. A retrieval bot cannot retrieve what was never documented. Studies of preoperative assessment completeness suggest that **patient self-report captures 15–40% more clinically relevant comorbidity information** than EHR review alone (this gap is structurally invisible to the synthesis because no included source examines EHR completeness as a variable).

2. **Known but deprioritized comorbidities**: Clinicians frequently *know* about comorbidities but make deliberate or implicit judgements to deprioritize them under time pressure, surgical urgency, or specialty hierarchy dynamics. This is a **cognitive triage and authority problem**, not a retrieval problem. Surfacing already-known information via a bot does not address this failure mode.

3. **Comorbidity-risk mapping failures**: Even when comorbidities are correctly identified, the failure often occurs in the *translation* from comorbidity profile to risk-adjusted surgical planning. A bot that retrieves "patient has COPD, CKD stage 3, and prior MI" does not solve the failure that occurs when the surgical team proceeds with a high-risk procedure anyway because of institutional pressure, patient preference, or miscommunication between specialties.

4. **The EHR completeness paradox**: The synthesis treats EHR records as the data source for retrieval. But EHR documentation quality is itself highly variable, systematically biased toward billing-relevant diagnoses, and known to underrepresent functional status, social determinants, and informal medication use — precisely the variables the Clinical Frailty Scale requires. A bot trained on and retrieving from EHR data will inherit and potentially amplify these documentation biases.

### Alternative Hypothesis

**The preoperative comorbidity retrieval bot will demonstrate high technical performance on EHR-documented comorbidities while leaving the clinically significant failure modes — undocumented conditions, deprioritized known risks, and risk-to-planning translation failures — entirely unaddressed. Net patient safety impact will be negligible or negative, because the bot creates an illusion of comprehensive comorbidity capture that reduces clinician vigilance for information the bot cannot access.**

This is the "automation complacency in a sparse data environment" failure mode. It is structurally different from the over-trust/under-trust framework Asan et al. (2020) describe, which assumes the bot is operating on a complete information set and the question is whether clinicians appropriately weight its outputs. The more dangerous scenario is that clinicians treat bot-retrieved comorbidity profiles as *complete* when they are systematically incomplete.

### Measurable Prediction

- **Primary prediction**: In a prospective comparative study, a comorbidity retrieval bot operating on EHR data alone will miss ≥25% of clinically significant comorbidities identified through structured patient interview (using a validated tool such as the Preoperative Assessment of Older Adults or a modified comprehensive geriatric assessment), with the missed comorbidities disproportionately concentrated in functional status, substance use, and medication adherence domains.

- **Secondary prediction**: Clinicians presented with bot-generated comorbidity summaries will spend significantly less time on direct patient assessment (measurable via time-motion studies), and this reduced assessment time will be associated with higher rates of missed comorbidities *relative to a no-bot control condition* — a net negative effect.

- **Failure condition for the hypothesis**: If bot-retrieved comorbidity profiles demonstrate ≥90% concordance with structured patient interview findings across all comorbidity domains (not just EHR-documented ones), and if clinician assessment time is not reduced in bot-augmented workflows, the hypothesis is falsified.

### Informative Negative Results

- If the bot shows high sensitivity for structured diagnoses (ICD codes, medication lists) but low sensitivity for functional and behavioral comorbidities, this negative result would reframe the entire research agenda: the problem is not retrieval architecture but **data source expansion** (patient-reported outcomes, wearables, caregiver reports).

- If clinician assessment behavior does *not* change when a bot summary is provided, this negative result would undermine both the safety concern (no complacency effect) and the efficiency rationale (no time savings), suggesting the bot adds workflow overhead without behavioral impact — a null result with significant resource allocation implications.

---

## Contrarian Hypothesis 2: Explainability and Trust Calibration Are Counterproductive in Preoperative Contexts — They Increase Decision Latency Without Improving Decision Quality

### Challenge to the Mainstream Assumption

The synthesis treats explainability as an unambiguous good — a design requirement that simultaneously enables trust, satisfies regulatory demands, and improves safety. This assumption is drawn from general XAI literature (Hassija et al., 2023; Asan et al., 2020) and applied without examination to the preoperative context. The implicit model is: *more explanation → better calibrated trust → better clinical decisions*.

This causal chain is empirically weak and may be directionally wrong in high-stakes, time-pressured clinical environments.

### Evidence and Reasoning Against the Mainstream View

**The explainability paradox in expert decision-making:**

1. **Expert clinicians do not make better decisions with more explanation — they often make worse ones.** The cognitive science literature on expert judgment (Kahneman, Klein, and the naturalistic decision-making tradition) consistently demonstrates that expert performance under time pressure relies on *pattern recognition and fast heuristics*, not deliberative explanation processing. Forcing experts to engage with algorithmic explanations interrupts fast-system processing and may actually *degrade* decision quality by inducing analytical override of valid clinical intuition. This is the "algorithm aversion through explanation" effect — distinct from algorithm aversion through distrust.

2. **SHAP and LIME explanations are technically misleading in clinical contexts.** Hassija et al. (2023) survey these methods favorably, but the synthesis does not engage with the substantial methodological literature showing that SHAP values are unstable across similar inputs, that LIME explanations are highly sensitive to neighborhood sampling parameters, and that neither method reliably represents the model's actual decision pathway. Presenting these approximations to clinicians as "the model's reasoning" is epistemically dishonest and may create false confidence in explanation accuracy — a form of *explainability theater* that satisfies regulatory checkbox requirements without providing genuine interpretability.

3. **Source attribution in RAG systems is not the same as reasoning transparency.** The synthesis proposes that citing source documents (EHR fields, clinical notes) constitutes adequate explanation. But RAG retrieval ranking is itself a black-box process: why was one clinical note retrieved over another? Why was a medication mention weighted more heavily than a functional status note? Source citation tells the clinician *what* was retrieved but not *why*, and the "why" is where the safety-critical errors occur (e.g., a relevant note was ranked below the retrieval threshold and never surfaced).

4. **Preoperative time pressure is a confounding variable the synthesis ignores.** Preoperative assessment often occurs under significant time pressure — particularly for urgent/emergent cases, same-day-of-surgery additions, and high-volume elective lists. Explainability interfaces that require clinicians to review source attributions, confidence tiers, and reasoning traces add cognitive load and time cost. In time-pressured conditions, clinicians will either skip the explanation layer (rendering it useless) or experience decision fatigue that degrades overall assessment quality. Neither outcome is captured in the trust calibration literature, which largely studies deliberative decision contexts.

5. **The regulatory compliance rationale is circular.** The synthesis argues explainability is required for regulatory approval. But current regulatory frameworks for AI/ML-based software as a medical device (FDA SaMD, EU MDR) do not actually mandate specific XAI methods — they require performance validation and risk management documentation. The conflation of "explainability" with "regulatory compliance" reflects the field's assumptions more than regulatory reality.

### Alternative Hypothesis

**Explainability features in a preoperative comorbidity bot will not improve clinical decision quality and will measurably increase decision latency and cognitive load. In high-volume or time-pressured preoperative settings, the net effect of mandatory explanation interfaces will be workflow rejection or explanation bypass, producing a system that is nominally explainable but functionally used as a black box. Paradoxically, a simpler, faster bot with a clean output summary and a single confidence indicator will achieve higher adoption rates, better trust calibration, and equivalent or superior patient safety outcomes compared to a feature-rich XAI-enhanced system.**

This hypothesis challenges the field's assumption that more transparency is always better. It suggests an **inverse-U relationship between explanation richness and clinical utility**, with an optimum that is far simpler than the XAI literature recommends.

### Measurable Prediction

- **Primary prediction**: In a randomized crossover study comparing three interface conditions — (A) simple summary output with a single confidence tier, (B) source-attributed output with document citations, and (C) full XAI output with SHAP-style feature importance and reasoning traces — condition A will show the highest adoption rate (measured by proportion of cases where the bot output is accessed and used within the preoperative workflow), the lowest time-to-decision, and non-inferior comorbidity identification accuracy relative to conditions B and C.

- **Secondary prediction**: Clinician-reported cognitive load (NASA-TLX) will be significantly higher in condition C than conditions A and B, and this cognitive load increase will correlate negatively with comorbidity identification accuracy in urgent/time-pressured cases.

- **Tertiary prediction**: Post-hoc analysis will reveal that clinicians in condition C disproportionately skip the explanation layer in cases with ≥3 comorbidities — precisely the high-complexity cases where explanation is theoretically most valuable.

- **Failure condition for the hypothesis**: If condition C (full XAI) shows significantly higher comorbidity identification accuracy than condition A across all case types, including urgent cases, and if cognitive load scores do not differ significantly between conditions, the hypothesis is falsified.

### Informative Negative Results

- If all three interface conditions show equivalent comorbidity identification accuracy, this null result on the primary safety outcome would redirect the design debate from *what kind of explainability* to *whether explainability features are worth their development and maintenance cost* — a resource allocation question with direct implications for implementation economics.

- If clinicians in condition B (source attribution only) show the best calibration between confidence and accuracy, this would suggest that **provenance transparency** (where did this come from?) is more clinically valuable than **reasoning transparency** (why was this retrieved?), fundamentally reframing the XAI research agenda for retrieval-based clinical tools away from SHAP/LIME methods toward document lineage and audit trail design.

- If trust calibration (correlation between clinician confidence and bot accuracy) does not differ across conditions, this would constitute strong evidence against the core claim in Asan et al. (2020) that explainability is the primary trust calibration mechanism — suggesting that trust is determined by track record and workflow integration rather than explanation quality, with significant implications for how the field invests in XAI development.

---

## Meta-Level Contrarian Observation: The Synthesis Has a Structural Optimism Bias That Obscures the Most Likely Deployment Outcome

Both hypotheses above point to a deeper problem in the synthesis: it is structured as a *gap analysis for a project that should be built*, rather than as a *critical evaluation of whether the project should be built*. Every identified gap is framed as a "methodological need" — a research problem to be solved on the path to deployment. The possibility that gap-filling research might reveal the project is misconceived, unnecessary, or net-harmful is not entertained.

The most likely deployment outcome — given the base rate of clinical AI tools that demonstrate technical efficacy but fail to achieve sustained clinical adoption or measurable patient outcome improvement — is that a preoperative comorbidity bot will be built, validated on narrow technical metrics, deployed in one or two pilot sites, generate positive usability reports from early adopters, and then quietly fail to scale because it does not address the actual failure modes in preoperative comorbidity assessment, adds workflow overhead that time-pressured clinicians cannot absorb, and cannot demonstrate measurable improvement in surgical outcomes at the patient level.

**The measurable prediction for this meta-hypothesis**: If a preoperative comorbidity retrieval bot is developed and deployed, ≥70% of institutions that pilot it will discontinue use within 24 months of deployment, citing workflow integration failure, insufficient outcome evidence, or supersession by EHR-native tools — replicating the historical pattern of clinical decision support tools that demonstrate efficacy in controlled studies but fail in naturalistic deployment. Failure condition: sustained adoption (>50% of eligible cases) across ≥5 institutions at 36 months post-deployment, with demonstrated reduction in preventable perioperative adverse events attributable to comorbidity omission.

---

*The value of these hypotheses is not to argue the project should be abandoned, but to force the research agenda to engage with failure modes that optimistic synthesis documents systematically underweight. If the hypotheses are wrong, the evidence that falsifies them will constitute the most important validation findings the field could produce.*