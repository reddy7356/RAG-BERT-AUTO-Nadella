# Contrarian Hypotheses: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Prefatory Challenge

The synthesis is technically competent but rests on a foundational assumption that deserves direct assault: **that the primary barriers to this system are technical gaps awaiting research solutions**. The framing treats hallucination rates, benchmark datasets, and XAI formats as the limiting factors. Both contrarian hypotheses below challenge this premise from orthogonal directions — one arguing the clinical problem is misspecified, the other arguing the adoption model is sociologically naive.

---

## Hypothesis 1: Comorbidity Retrieval Bots Will Systematically Worsen Perioperative Risk Assessment by Automating the Wrong Signal

### Challenge to the Mainstream Assumption

The synthesis assumes that **more complete, faster comorbidity retrieval improves perioperative risk assessment**. This assumption treats incompleteness of information as the primary failure mode in preoperative evaluation. It is not. The dominant failure mode in perioperative harm is not missing data — it is **miscalibrated clinical judgment about how to weight available data**, a problem that automated retrieval not only fails to solve but actively amplifies by flooding clinicians with decontextualized information under conditions of automation bias.

### Evidence and Reasoning Against the Mainstream View

**The information completeness premise is empirically weak.** Studies of adverse perioperative events consistently implicate failures of clinical reasoning, communication breakdown, and intraoperative decision-making — not preoperative data gaps. The ASA Closed Claims database and equivalent registries show that anesthetic catastrophes cluster around failure to *act* on known information, not failure to *retrieve* unknown information. If the data was already in the EHR and the adverse event still occurred, a retrieval bot would have changed nothing.

**Structured comorbidity scores have ceiling effects.** The CFS, ASA-PS, and RCRI — the instruments the synthesis treats as retrieval targets — have well-documented predictive limitations. ASA-PS inter-rater reliability is notoriously poor (kappa ~0.6 in multiple studies), meaning the ground truth the bot would be benchmarked against is itself unreliable. Automating retrieval toward an unreliable target does not improve risk stratification; it industrializes noise.

**Automation bias in high-stakes medical contexts is not mitigated by XAI.** The synthesis treats XAI as the solution to over-reliance. But experimental evidence from Goddard et al. (2012) and subsequent replications shows that presenting explanations alongside AI recommendations *increases* compliance with incorrect recommendations in some conditions, because explanations provide post-hoc rationalization rather than genuine epistemic traction. In time-pressured preoperative settings, a plausible-sounding SHAP explanation for a fabricated or miscategorized comorbidity may be more dangerous than no explanation at all.

**Retrieval completeness may increase rather than decrease cognitive load.** The synthesis acknowledges this risk obliquely in Gap 4 but treats it as an XAI design problem. The deeper issue is that preoperative assessment currently functions as a **selective attention task** — experienced anesthesiologists do not want all comorbidity data; they want the three or four items that will change their plan. A bot optimized for retrieval completeness produces outputs that are antithetical to this cognitive strategy.

### Alternative Hypothesis

**The clinical value of a comorbidity retrieval bot is inversely related to the clinical experience of its user.** For senior anesthesiologists, the bot adds noise to a well-calibrated selective attention process. For junior trainees, the bot may provide genuine value — but precisely because trainees lack the judgment to know which retrieved comorbidities are plan-changing, they are also least equipped to detect hallucinations or miscategorizations. The system therefore provides maximum output to the users with minimum capacity to critically evaluate it, and minimum output to users who could evaluate it well.

The more useful intervention is not retrieval automation but **decision-forcing structures** — prompts that require the clinician to explicitly commit to a risk tier before seeing AI-retrieved data, preventing anchoring on AI outputs. This is a behavioral intervention, not an information retrieval one.

### Measurable Prediction

**Prediction:** In a randomized crossover study where anesthesiology trainees conduct preoperative assessments with and without bot-assisted comorbidity retrieval, the bot condition will show *no significant improvement* in ASA-PS accuracy compared to manual review, but will show a statistically significant increase in time-to-decision and self-reported cognitive load. The bot condition will also show higher rates of *commission errors* — trainees flagging comorbidities as plan-changing that experienced attendings rate as clinically irrelevant — compared to the control condition.

**Failure condition:** If bot-assisted trainees demonstrate significantly higher ASA-PS inter-rater agreement with attending-adjudicated scores (kappa >0.75 vs. control kappa <0.65), and report lower cognitive load, the hypothesis is falsified and the mainstream retrieval-completeness model is supported.

### Informative Negative Results

- If the bot improves ASA-PS accuracy for trainees but not attendings, this is informative: it supports a **stratified deployment model** (bot as a training scaffold, not a clinical tool) and reframes the system's value proposition entirely.
- If cognitive load increases but accuracy also increases, this reveals a **performance-load trade-off** that has direct implications for deployment contexts — high-volume, time-pressured lists may not be appropriate settings even if the bot works in controlled conditions.
- If hallucination rates are low but clinician override rates are also low (i.e., clinicians rarely correct bot outputs), this is a dangerous negative result suggesting automation bias is operating even when the bot is accurate — making it difficult to detect the cases when it is not.

---

## Hypothesis 2: Clinician Trust in the Bot Will Be Determined Primarily by Institutional Politics and Liability Exposure, Not by Technical Accuracy or Explainability

### Challenge to the Mainstream Assumption

The synthesis, following `asan2020020artificial` and `hassija2023interpreting`, assumes that **clinician trust is a function of AI transparency, accuracy, and explainability** — a psychologically individualist model in which trust is calibrated by each clinician based on system performance. This assumption ignores the dominant sociological reality of hospital-based clinical practice: trust in clinical tools is not primarily an individual cognitive phenomenon but a **socially negotiated, institutionally structured, and liability-driven behavior**.

### Evidence and Reasoning Against the Mainstream View

**Clinical tool adoption is driven by liability allocation, not performance evidence.** The history of clinical decision support system (CDSS) adoption is instructive. Numerous CDSS tools with strong evidence bases (e.g., sepsis alerts, VTE prophylaxis reminders) have faced sustained clinician resistance not because clinicians doubted their accuracy but because acting on the alert created **documentation obligations and liability exposure** that acting without it did not. Conversely, tools with weak evidence bases have been widely adopted when they provided liability protection (e.g., checklist documentation that demonstrates due diligence). A comorbidity retrieval bot that surfaces a previously undocumented comorbidity creates an immediate medicolegal problem: if the surgeon proceeds and a complication occurs, the bot's output is now discoverable evidence that the risk was known.

**The synthesis treats Gap 6 (governance) as a downstream concern.** This is precisely backwards. Governance and liability frameworks are not implementation prerequisites that can be addressed after technical validation — they are the primary determinants of whether any clinician will use the system at all, regardless of its accuracy. The synthesis notes this gap but ranks it fourth in priority. In practice, no institutional risk management department will permit deployment until liability is allocated, making Gap 6 the actual first-order constraint.

**Trust calibration research has a demand-side problem.** The synthesis calls for user-centered design studies to identify XAI formats that support calibrated trust. But this research assumes that clinicians' *stated* trust in study conditions predicts their *behavioral* trust in deployment conditions. It does not. Hawthorne effects, social desirability bias, and the absence of real liability exposure in study conditions systematically inflate reported willingness to rely on AI outputs. The trust calibration literature in clinical AI is almost entirely based on simulated or low-stakes scenarios that do not replicate the medicolegal environment of actual preoperative assessment.

**Institutional champions and departmental politics drive adoption more than individual trust.** Technology adoption research in hospitals (Greenhalgh et al., 2004; Boonstra & Broekhuis, 2010) consistently shows that adoption of clinical IT systems is predicted by **departmental power dynamics, vendor relationships, and champion presence** more strongly than by clinician-level trust or usability. A bot championed by a department chief will be used; an equally accurate bot without institutional backing will not be, regardless of its XAI design.

### Alternative Hypothesis

**Clinician adoption of a preoperative comorbidity bot will be predicted by the bot's effect on the clinician's liability exposure, not by its accuracy, explainability, or workflow integration.** Specifically:

- Clinicians will adopt the bot when it provides **documentation that shifts liability upstream** (e.g., "system flagged X; clinician reviewed and accepted/modified") — i.e., when the bot functions as a liability shield.
- Clinicians will resist the bot when it surfaces previously unrecorded comorbidities that create **new documentation obligations** without corresponding liability protection.
- XAI explanations will be used by clinicians primarily as **audit trail material** (to demonstrate decision rationale post-hoc) rather than as real-time decision support.

This reframes the design problem entirely: the bot's adoption depends not on its explainability interface but on how institutional governance structures allocate responsibility for bot-surfaced information.

### Measurable Prediction

**Prediction:** In a mixed-methods study across three hospital sites deploying the same comorbidity bot with identical technical specifications, adoption rates (defined as percentage of eligible preoperative cases where bot output is accessed and documented) will vary by more than 40 percentage points across sites. This variance will be explained primarily by site-level variables — departmental champion presence, institutional liability framework clarity, and malpractice insurance structure — rather than by clinician-level variables (experience, AI attitudes, XAI comprehension scores). Furthermore, within sites, clinicians will show significantly higher bot utilization for **elective low-risk cases** (where bot output confirms existing assessment, providing documentation value) than for **high-risk or emergent cases** (where bot output may surface new comorbidities, creating liability exposure) — the inverse of where the bot would have greatest clinical impact.

**Failure condition:** If adoption rates across sites are explained primarily by clinician-level trust calibration scores (measured by validated AI trust instruments) and XAI comprehension, and show no significant association with site-level governance variables, the hypothesis is falsified and the psychologically individualist trust model is supported.

### Informative Negative Results

- If adoption is uniformly low across all sites regardless of governance frameworks, this suggests a **floor effect** — clinicians are not engaging with the liability calculus at all because the bot is simply not integrated into their workflow at a basic level. This would redirect attention to implementation science rather than governance.
- If adoption is high in sites with clear liability frameworks but bot outputs are systematically overridden (clinicians access the output for documentation purposes but do not change their assessment), this reveals that the bot functions as a **compliance theater tool** — valuable for institutional risk management but clinically inert. This is an important finding with significant implications for how the system's value should be measured and reported.
- If clinicians in high-liability specialties (cardiac surgery, transplant) show *higher* adoption than general surgery, this would partially falsify the hypothesis and suggest that liability exposure motivates engagement rather than avoidance — possibly because these specialties already have robust documentation cultures where AI-assisted records provide net liability protection.

---

## Cross-Hypothesis Tension and Synthesis Implication

These two hypotheses are in productive tension with each other and with the synthesis. Hypothesis 1 argues the bot retrieves the wrong signal and delivers it to the wrong users. Hypothesis 2 argues the bot will be adopted for the wrong reasons by the right users. Together, they suggest a darker scenario the synthesis does not consider: **a system that is widely adopted for liability documentation purposes, used primarily by trainees in high-volume low-risk settings, that provides no measurable improvement in perioperative outcomes while creating a false institutional narrative of AI-enhanced safety**.

The synthesis's Priority 6 — prospective clinical trials measuring patient outcomes — is the only mechanism that would detect this scenario. Its placement as "longer-term" and contingent on resolving technical gaps first means the field may spend years optimizing a system whose clinical value proposition is fundamentally misconceived. The contrarian position is that **outcome measurement should be designed in parallel with technical development**, not sequentially after it, precisely because the failure modes most worth detecting are invisible to technical benchmarks.