# Synthesized Research Hypotheses: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Synthesis Rationale

The innovator's paradigm inversions (absence-as-signal, discordance-as-trust-anchor, pre-retrieval reliability screening) are genuinely novel but rest on unvalidated assumptions about what EHR data actually contains. The pragmatist's contributions are methodologically sound and immediately executable but risk validating a technically competent system against the wrong problem. The contrarian's most important contribution is not pessimism but a structural reframing: **the bot may be solving an information retrieval problem when the actual failure is an information generation problem** — comorbidities that were never documented because they were never elicited. This concern cannot be dismissed and must be built into the research design rather than deferred to implementation.

The synthesis below preserves genuine disagreements rather than resolving them artificially. Two hypotheses address technical architecture; two address the deeper questions the contrarian forces into view.

---

## Final Hypothesis 1: EHR-Sourced Comorbidity Retrieval Has a Measurable and Predictable Completeness Ceiling Determined by Documentation Ecology, Not Retrieval Architecture

### Rationale

This hypothesis fuses the innovator's entropy/fragmentation framework (Hypothesis 3) with the contrarian's most serious challenge: that retrieval bots operate on systematically incomplete source data. Rather than assuming EHR records are the appropriate retrieval target and optimizing retrieval performance against them, this hypothesis treats **EHR completeness itself as the primary dependent variable** and asks whether its limits can be characterized before deployment decisions are made.

The pragmatist's RAG-vs-prompt comparison (Pragmatist Hypothesis 1) is technically sound but answers the wrong question if the contrarian is right: demonstrating that RAG achieves F1 = 0.85 against a clinician-adjudicated EHR-based gold standard says nothing about the 25–40% of clinically significant comorbidities (functional decline, substance use, medication non-adherence) that structured patient interview captures but EHR documentation does not. The pragmatist's methodology should be preserved but the gold standard must be expanded.

The innovator's entropy classifier (structural EHR features predicting retrieval reliability) is retained but reframed: entropy does not merely predict *retrieval* reliability, it predicts *documentation* reliability — a more fundamental and clinically consequential quantity.

### Core Claim

EHR-based comorbidity retrieval, regardless of architecture (RAG, prompt-only, or fine-tuned), will demonstrate a systematic completeness ceiling: high sensitivity for ICD-coded, medication-linked, and specialist-documented comorbidities, and substantially lower sensitivity (predicted gap ≥25 percentage points) for functional, behavioral, and patient-reported comorbidity domains. This ceiling is predictable from measurable EHR structural features (note author diversity, temporal documentation density, functional status note presence) with AUC ≥ 0.75, enabling pre-deployment characterization of which patient populations a retrieval bot can and cannot safely serve.

### Measurable Predictions

1. **Completeness gap**: A RAG-augmented LLM evaluated against a *dual gold standard* — (A) clinician-adjudicated EHR review and (B) structured patient interview using a validated preoperative assessment instrument — will show F1 ≥ 0.78 against gold standard A but F1 ≤ 0.55 against gold standard B, with the gap concentrated in functional status, substance use, and adherence domains.

2. **Predictability**: A logistic classifier trained on ≤10 EHR structural features will predict whether a given patient's EHR-retrieved comorbidity profile achieves concordance ≥ 0.80 with structured interview findings, with AUC ≥ 0.75. Shannon entropy of ICD code temporal distribution will correlate with this concordance at r ≤ −0.35.

3. **Equity interaction**: The completeness gap will be significantly larger (≥10 percentage points) for patients with fragmented care histories (defined as ≥3 distinct EHR systems contributing to the record) compared to patients with continuous single-institution documentation.

### Failure Conditions

- **Hypothesis fails** if EHR-based retrieval achieves F1 ≥ 0.75 against the structured interview gold standard across all comorbidity domains, indicating that EHR documentation is more complete than the contrarian predicts and that retrieval architecture is the binding constraint.
- **Hypothesis partially fails** if the completeness gap exists but is not predictable from structural features (classifier AUC < 0.65), indicating that incompleteness is random rather than systematic — this would mean pre-screening is impossible and the bot cannot self-characterize its own reliability.
- **Failure is informative**: A null completeness gap would constitute the strongest possible validation finding for EHR-based retrieval systems, directly falsifying the contrarian's core concern and justifying architectural investment.

### Feasibility

- **Dataset**: 300 surgical patients with both EHR records and structured preoperative interview data (retrospective chart review + prospective interview component). Requires single-institution IRB approval and a geriatric assessment collaborator for interview administration.
- **Compute**: RAG pipeline on Llama-3-8B or Mistral-7B; FAISS vector store; sklearn classifier. Single A100, ~35 GPU-hours total. Structural feature extraction is CPU-only.
- **Timeline**: 14–18 weeks. The dual gold standard construction is the rate-limiting step and the methodological innovation that distinguishes this from prior work.
- **30-minute GPU proof-of-concept**: Generate 200 synthetic EHR records at three fragmentation tiers; run retrieval against both a "complete" and "fragmented" ground truth; demonstrate the completeness gap exists in synthetic data before committing to prospective data collection.

---

## Final Hypothesis 2: Documentation Gap Detection Outperforms Comorbidity Presence Extraction for High-Risk CFS Stratification, But Only When Gap Profiles Are Calibrated to Patient Subpopulation Norms

### Rationale

The innovator's "comorbidity silence as signal" hypothesis (Innovator Hypothesis 1) is the most conceptually novel contribution across all three perspectives and addresses a genuine gap: no existing system asks whether expected documentation is absent rather than whether documented findings are present. The pragmatist's concern about feasibility is addressable. The contrarian's concern — that absence might reflect documentation style rather than clinical risk — is not a reason to abandon the hypothesis but a specific failure condition that must be built in.

The critical refinement the pragmatist forces: gap detection is only meaningful against a *population-specific baseline* of expected documentation. A 45-year-old patient with hypertension has a different expected documentation profile than a 78-year-old with multiple chronic conditions. Without subpopulation-calibrated norms, "absence" is uninterpretable. The innovator's hypothesis implicitly requires this calibration but does not specify it; this synthesis makes it explicit and testable.

The contrarian's concern about documentation style confounding is real and is addressed by making it a specific falsification criterion rather than a dismissal of the hypothesis.

### Core Claim

An LLM prompted with a subpopulation-calibrated "expected documentation checklist" — specifying which clinical note types, functional assessments, and medication reconciliation fields should be present given a patient's age, primary diagnosis codes, and surgical procedure — will achieve ≥15 percentage points higher sensitivity for CFS ≥ 5 (high-risk frailty) compared to a standard comorbidity presence extraction baseline, when evaluated on a dataset with known CFS ground truth. This improvement will be concentrated in patients aged ≥70 and patients with ≥3 chronic conditions, where documentation norms are most standardized and deviations most clinically meaningful.

### Measurable Predictions

1. **Primary**: Gap-detection prompt achieves ≥15 pp sensitivity improvement over presence-extraction baseline for CFS ≥ 5, on a synthetic EHR dataset of 200 records (5 CFS categories × 40 patients) with deliberate documentation gaps injected in 50% of high-risk cases.

2. **Subpopulation specificity**: The sensitivity improvement is ≥20 pp for patients aged ≥70 and <8 pp for patients aged <60, confirming that gap detection requires population-specific norm calibration and does not generalize uniformly.

3. **Confound test**: In a held-out set of 50 records where documentation gaps are introduced by randomly removing notes (simulating documentation style variation rather than clinical risk), gap detection sensitivity for CFS ≥ 5 falls to <5 pp above baseline — demonstrating that the signal is specific to systematic absence patterns, not random documentation incompleteness.

### Failure Conditions

- **Hypothesis fails** if gap detection achieves <5 pp sensitivity improvement across all age groups, indicating that absence patterns carry no systematic signal beyond documentation style variation.
- **Hypothesis fails the confound test** if gap detection sensitivity is equivalent in the random-removal condition and the clinically-motivated gap condition (≤3 pp difference), indicating the signal cannot distinguish clinical risk from documentation noise.
- **Critical failure mode** (contrarian's concern confirmed): If subpopulation norm calibration requires ground-truth CFS labels to construct (circular dependency), the method is clinically unusable and the hypothesis is rejected on feasibility grounds.

### Feasibility

- **30-minute GPU proof-of-concept**: Generate 200 synthetic EHR vignettes using GPT-4 or Llama-3 with parameterized gap injection; run two prompt conditions (presence extraction vs. gap detection with a prototype checklist); compare sensitivity/specificity. ~20 minutes on A100.
- **Subpopulation calibration**: Derive expected documentation checklists from clinical practice guidelines (e.g., ACC/AHA preoperative cardiac evaluation guidelines, AGS geriatric assessment standards) rather than from data — avoiding circular dependency on CFS labels.
- **Timeline**: 8–12 weeks for synthetic validation; 16–20 weeks for real EHR validation requiring IRB approval.

---

## Final Hypothesis 3: Simple Confidence-Tiered Output Achieves Equivalent or Superior Trust Calibration to Full Explainability Interfaces, With Significantly Lower Decision Latency Across Workflow Contexts

### Rationale

This hypothesis directly adjudicates the sharpest disagreement between the perspectives. The innovator proposes discordance-surfacing as a trust calibration mechanism. The pragmatist proposes source attribution with confidence tiers. The contrarian argues that both add cognitive load without improving decision quality and that a simpler interface will dominate on adoption and calibration metrics.

The synthesis does not resolve this disagreement — it designs a study to test it. The contrarian's inverse-U relationship between explanation richness and clinical utility is a specific, falsifiable claim. The pragmatist's within-subjects design is the right methodology to test it. The innovator's discordance-surfacing format is included as a third condition because it represents the strongest version of the explanation-richness argument and its failure or success is the most informative possible result.

The contrarian's concern about time pressure is incorporated as a moderating variable rather than an assumption: the study tests whether the interface ranking changes under time pressure, which is the specific condition the contrarian claims is decisive.

### Core Claim

Across preoperative case complexity levels, a simple confidence-tiered summary output (Format A) will achieve non-inferior comorbidity identification accuracy and superior adoption rates compared to source-attributed output (Format B) and discordance-surfacing output (Format C), with the performance advantage of Format A increasing significantly under time-pressured conditions (simulated urgent surgical cases). The relationship between explanation richness and decision quality follows an inverse-U, with the optimum at Format A or B depending on time availability.

### Measurable Predictions

1. **Primary (accuracy)**: Comorbidity identification recall across all three formats will not differ significantly in deliberative conditions (unlimited time). Under time pressure (≤90 seconds per case), Format A will show significantly higher recall than Format C (≥10 pp difference), with Format B intermediate.

2. **Adoption proxy**: In a simulated workflow where clinicians can choose whether to engage with the explanation layer, ≥60% will skip the explanation layer in Format C for cases with ≥3 comorbidities — the high-complexity cases where explanation is theoretically most valuable (contrarian's tertiary prediction).

3. **Trust calibration**: Brier scores for clinician confidence-accuracy alignment will not differ significantly between Format B and Format C in deliberative conditions, but will be significantly worse for Format C under time pressure — indicating that explanation richness degrades calibration when cognitive resources are constrained.

4. **Critical safety test**: Correct override rate on error-injected cases (the pragmatist's primary metric) will be highest in Format B (source attribution) rather than Format C (discordance surfacing), because provenance transparency is more actionable than reasoning transparency under clinical time constraints.

### Failure Conditions

- **Contrarian hypothesis fails** if Format C achieves significantly higher comorbidity recall than Format A under time pressure — this would mean explanation richness is beneficial even under cognitive load and the inverse-U model is wrong.
- **Pragmatist hypothesis fails** if source attribution (Format B) does not improve correct override rates on error-injected cases relative to Format A — indicating that provenance transparency adds no safety benefit over simple confidence tiering.
- **Critical negative finding**: If Format B's source citations make errors appear more authoritative (explanation-induced complacency on error cases), this is a patient safety-relevant result that mandates redesign regardless of accuracy findings.

### Feasibility

- **Participants**: 30 perioperative clinicians (anesthesiology attendings, fellows, surgical residents), within-subjects counterbalanced design, 30 cases per participant across three format conditions.
- **Time pressure manipulation**: Half of cases assigned a 90-second response window (simulating urgent case review); half assigned unlimited time. This is the methodological addition that tests the contrarian's specific claim.
- **Compute**: <3 GPU-hours for stimulus generation. Primary resource is participant recruitment and IRB approval (~12–16 weeks).
- **Analysis**: Mixed-effects logistic regression with participant as random effect, format and time pressure as fixed effects, and their interaction as the primary test of the contrarian's claim.

---

## Final Hypothesis 4: Preoperative Comorbidity Bots Deployed Without Structured Patient-Reported Input Will Produce Net-Negative Safety Outcomes in High-Risk Patient Subpopulations Through Automation Complacency on Incomplete Data

### Rationale

This hypothesis preserves the contrarian's most important and most uncomfortable claim in its strongest testable form. The other three hypotheses optimize the retrieval system; this one asks whether the retrieval system, even optimized, produces harm in specific deployment conditions. It is included not as a counsel of despair but because the contrarian is correct that the base rate of clinical AI tools demonstrating technical efficacy but failing to improve patient outcomes is high, and the specific mechanism (automation complacency on sparse data) is both theoretically grounded and empirically testable.

The innovator and pragmatist do not engage with this failure mode. The synthesis does not paper over it.

### Core Claim

In patient subpopulations where EHR documentation is systematically incomplete (elderly patients with fragmented care histories, patients with limited English proficiency, patients with behavioral health comorbidities), clinicians provided with a bot-generated comorbidity summary will spend significantly less time on direct patient assessment than clinicians without bot assistance, and this reduced assessment time will be associated with higher rates of missed comorbidities — producing a net negative effect on comorbidity capture relative to unassisted clinical assessment in precisely the patients who are highest risk.

### Measurable Predictions

1. **Assessment time**: Clinicians with bot-generated summaries will spend ≥30% less time on direct patient assessment questions (measured via structured observation or think-aloud protocol) compared to a no-bot control condition, in cases where the bot summary is rated as "comprehensive" by the clinician.

2. **Missed comorbidity rate**: In the high-risk subpopulation (age ≥70, ≥3 chronic conditions, fragmented EHR), the bot-augmented condition will show a higher rate of missed patient-reported comorbidities (captured by post-assessment structured interview) than the no-bot condition — a net negative effect.

3. **Subpopulation specificity**: The net-negative effect will not appear in the low-risk subpopulation (age <65, ≤2 chronic conditions, continuous EHR documentation), where EHR completeness is high and the bot's comorbidity profile is genuinely comprehensive.

4. **Mitigation test**: Adding a mandatory structured patient-reported outcome prompt to the bot interface ("Bot summary generated. Please confirm functional status and medication adherence directly with patient before proceeding") will eliminate the net-negative effect, restoring comorbidity capture rates to no-bot baseline or above.

### Failure Conditions

- **Hypothesis fails** if bot-augmented assessment time does not differ from no-bot assessment time, indicating that clinicians do not use bot summaries as a substitute for direct assessment — the complacency mechanism does not operate.
- **Hypothesis fails** if the bot-augmented condition shows equivalent or higher comorbidity capture rates in the high-risk subpopulation, indicating that EHR documentation is more complete than predicted or that clinicians appropriately supplement bot summaries with direct assessment.
-