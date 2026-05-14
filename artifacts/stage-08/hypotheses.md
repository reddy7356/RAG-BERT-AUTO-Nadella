# Synthesized Research Proposal: Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Prefatory Note on Synthesis Logic

The innovator's hypotheses are technically creative but underweight deployment realities. The pragmatist's hypotheses are methodologically sound but insufficiently ambitious. The contrarian's hypotheses are the most important and the least actionable. The synthesis below attempts to preserve the contrarian's structural critiques as *design constraints* rather than dismissing them as pessimism, while building on the innovator's directional asymmetry insight and the pragmatist's implementation discipline.

**One genuine disagreement cannot be resolved here and should not be flattened:** The contrarian argues that outcome measurement must run *parallel* to technical development because the system's failure modes are invisible to technical benchmarks. The innovator and pragmatist implicitly treat outcomes as a downstream validation step. This is a substantive methodological disagreement with real consequences for research design. It is preserved explicitly in each hypothesis below.

---

## Final Hypothesis 1: Asymmetric Error Profiling as a Clinical Safety Configuration Standard

### Rationale

The innovator's hallucination asymmetry hypothesis is the strongest novel technical contribution across all three perspectives. The core insight — that RAG hyperparameters function as operating point selectors on a clinical safety ROC curve, and that aerospace-style "fail-loud" design philosophy has never been formally applied to clinical RAG configuration — is genuinely novel and grounded in a real gap in the literature.

The pragmatist's operationalization (50–100 cases, McNemar's test, commission/omission separation) is adopted wholesale because it is methodologically stronger than the innovator's 30-minute sprint design, which risks producing artifacts from synthetic data distribution mismatch.

The contrarian's critique is partially absorbed: the hypothesis explicitly tests whether recall-optimized configurations increase cognitive load alongside error rates, directly engaging the argument that retrieval completeness may worsen rather than improve clinical decision-making. This transforms the contrarian's objection into a measurable secondary outcome rather than an unfalsifiable critique.

### Hypothesis Statement

Across a defined parameter space of RAG configurations (chunk size × similarity threshold), commission and omission error rates for high-stakes preoperative comorbidities will exhibit systematic directional asymmetry rather than symmetric degradation. A recall-optimized configuration (low similarity threshold, large chunks) will produce a commission-to-omission ratio exceeding 3:1, while a precision-optimized configuration will invert this ratio below 1:1. Critically, the recall-optimized configuration will be identifiable as a Pareto-optimal clinical safety point — minimizing missed contraindications at the cost of increased false flags — and this configuration will *not* produce significantly higher clinician-reported cognitive load than the precision-optimized configuration, falsifying the contrarian's completeness-overload objection.

### Measurable Prediction

Evaluated on 75 clinician-adjudicated synthetic EHR cases across 5 RAG configurations (chunk sizes 128/256/512 tokens × cosine thresholds 0.60/0.70/0.80, with one overlap point):

- High-recall configurations produce commission:omission ratios ≥ 3:1 for the four high-stakes comorbidity categories (malignant hyperthermia susceptibility, anticoagulation status, renal impairment, cardiac disease)
- High-precision configurations produce commission:omission ratios ≤ 1:1
- A Pareto-optimal configuration is identifiable where omission rate for safety-critical comorbidities falls below 10% without commission rate exceeding 25%
- In a brief cognitive load probe (NASA-TLX, 10 clinicians, 15 minutes), the recall-optimized configuration produces mean TLX scores within 15 points of the precision-optimized configuration — ruling out catastrophic overload as a disqualifying factor

### Failure Condition

**Technical failure:** Commission:omission ratios across all 5 configurations fall within a 0.8–1.2 band (directional symmetry), indicating that RAG hyperparameters do not modulate error direction and the safety-engineering framing is inapplicable.

**Clinical failure:** The recall-optimized configuration achieves low omission rates but produces NASA-TLX scores ≥ 30 points higher than the precision-optimized configuration, confirming the contrarian's cognitive overload hypothesis and indicating that the Pareto-optimal technical configuration is clinically unusable.

Either failure condition is informative: the first redirects toward generation-side interventions; the second redirects toward output filtering and summarization rather than retrieval tuning.

### Unresolved Disagreement

The contrarian argues that ASA-PS inter-rater reliability (kappa ~0.6) makes the ground truth against which commission/omission errors are scored itself unreliable, potentially invalidating the entire benchmarking exercise. The pragmatist's requirement for Cohen's kappa ≥ 0.80 for case inclusion addresses this partially, but the contrarian's deeper point — that automating retrieval toward a noisy target industrializes noise — is not resolved by adjudication quality controls. This hypothesis cannot answer whether *better* comorbidity retrieval improves *outcomes*; it can only answer whether it improves retrieval accuracy against a consensus standard. The contrarian is correct that these are not the same question.

---

## Final Hypothesis 2: Temporal Provenance Explanations Outperform Feature Attribution for Trust Calibration in Time-Sensitive Retrieval Systems

### Rationale

The innovator's temporal decay hypothesis is the most conceptually original claim across all perspectives: that temporal ambiguity, not mechanistic opacity, is the primary driver of trust miscalibration in retrieval-based clinical AI, and that this inverts the standard XAI assumption that SHAP-style feature attribution is the appropriate explanation modality.

The pragmatist's behavioral study design (within-subjects counterbalanced, 20–30 clinicians, REDCap, accept/reject decisions as the calibration measure rather than self-reported trust) is adopted because it is methodologically superior to the innovator's LLM-as-clinician-proxy approach, which the contrarian would correctly identify as ecologically invalid for a study whose entire premise concerns human liability behavior.

However, the contrarian's most important contribution to this hypothesis is the argument that clinician trust in deployment is determined by liability exposure, not by explanation quality. This is incorporated not by abandoning the trust calibration study but by adding a liability salience manipulation: half of participants receive cases framed with explicit medicolegal context ("this output will be documented in the preoperative record"), while the other half receive cases in a standard clinical framing. If the contrarian is correct, explanation format effects will disappear or reverse under liability salience conditions — a direct test of the competing models.

### Hypothesis Statement

Anesthesiologists shown AI-generated comorbidity summaries with temporal evidence chain explanations (source document, date, recency decay score per flag) will demonstrate significantly better trust calibration — measured as correct accept/reject alignment with ground truth — than those shown SHAP-style feature attribution, specifically for cases involving historically documented but currently resolved comorbidities. This effect will be moderated by liability salience: under explicit medicolegal framing, the explanation format advantage will attenuate, as clinicians shift from epistemic evaluation of the AI output to strategic documentation behavior — providing a direct test of whether trust is primarily a cognitive or institutional phenomenon.

### Measurable Prediction

In a within-subjects study with 25 anesthesiology residents and attendings, 40 vignettes per participant (fully correct / commission error / omission error × current / historically resolved comorbidity × temporal chain / SHAP explanation × standard / liability-salient framing):

- Temporal evidence chain condition produces ≥ 20 percentage point higher correct rejection rate for stale comorbidity flags compared to SHAP condition (primary outcome)
- Temporal evidence chain condition produces no significant increase in false rejection rate for genuinely current comorbidities (< 20% false rejection, ruling out excessive skepticism induction)
- Under liability-salient framing, the explanation format advantage shrinks to < 10 percentage points, with clinicians in both conditions showing significantly higher acceptance rates for incorrect outputs (consistent with contrarian's documentation-shield hypothesis)
- Decision time does not differ significantly between explanation conditions under standard framing (ruling out cognitive burden penalty)

### Failure Condition

**Explanation failure:** Calibration scores do not differ significantly between temporal chain and SHAP conditions under standard framing (p > 0.05), indicating that explanation modality is not the binding constraint on trust calibration regardless of temporal design.

**Liability dominance confirmation (not strictly a failure, but a redirection):** Explanation format effects are significant under standard framing but disappear entirely under liability-salient framing. This would confirm the contrarian's model, redirect design effort away from explanation interfaces entirely, and establish that governance and liability allocation are first-order constraints on adoption — a finding with direct policy implications that is more important than the original hypothesis.

**Double failure:** Neither condition achieves > 65% calibration accuracy on commission-error vignettes under either framing, indicating that clinician over-reliance is robust to both explanation format and liability salience — suggesting that training interventions or workflow redesign are required before explanation format optimization is meaningful.

### Unresolved Disagreement

The contrarian argues that trust calibration measured in study conditions systematically overestimates deployment trust due to the absence of real liability exposure. The liability salience manipulation partially addresses this, but simulated medicolegal framing is not equivalent to actual institutional liability. The contrarian's prediction — that adoption will vary by more than 40 percentage points across sites based on institutional governance variables rather than clinician-level trust scores — cannot be tested within this study design. This disagreement is not resolvable without the multi-site deployment study the contrarian proposes, which requires infrastructure and timeline far beyond the scope of the current pilot program. **The synthesis treats this as a known validity boundary, not a defeater.**

---

## Final Hypothesis 3: Stratified Deployment Value — Bot Utility Is Inversely Correlated with Clinical Experience, and This Interaction Should Determine Implementation Targeting

### Rationale

This hypothesis is drawn almost entirely from the contrarian and represents the most important claim that the innovator and pragmatist both fail to generate: that the bot's value proposition may be fundamentally different for different user populations, and that optimizing for the average user may produce a system that is net harmful for senior clinicians and net helpful for trainees — with the dangerous property that the users most likely to be harmed by automation bias are least equipped to detect it.

The pragmatist provides the implementation scaffolding. The innovator's asymmetric error framing provides the measurement vocabulary (commission errors as the specific harm vector for trainees who lack the judgment to filter bot output).

This hypothesis is included despite being the most resource-intensive because it is the only one that directly addresses whether the system improves clinical outcomes rather than technical benchmarks — the contrarian's central methodological objection.

### Hypothesis Statement

Bot-assisted preoperative assessment will produce measurably different effects on ASA-PS accuracy and commission error rates depending on user experience level. For attending anesthesiologists, bot assistance will produce no significant improvement in ASA-PS accuracy relative to unassisted assessment, but will produce a statistically significant increase in commission errors (flags rated as plan-changing that attending-level adjudication rates as clinically irrelevant). For trainees, bot assistance will produce significant improvement in ASA-PS accuracy but will also produce higher commission error rates than unassisted trainees, reflecting automation bias operating on a population with insufficient clinical judgment to filter bot output. The net clinical effect will therefore depend entirely on deployment targeting — a finding that reframes the system's value proposition from "clinical decision support" to "training scaffold with deployment restrictions."

### Measurable Prediction

In a randomized crossover study with 30 participants (15 attendings, 15 PGY-2/3 residents), 20 preoperative cases each (bot-assisted vs. unassisted, counterbalanced):

- Attending group: no significant difference in ASA-PS agreement with gold standard between bot and no-bot conditions (kappa difference < 0.05); significant increase in commission errors in bot condition (≥ 15 percentage point increase in flags rated clinically irrelevant by a senior attending panel)
- Trainee group: significant improvement in ASA-PS agreement in bot condition (kappa improvement ≥ 0.10 over no-bot baseline); commission error rate in bot condition exceeds commission error rate in attending no-bot condition (trainees with bot flag more irrelevant comorbidities than experienced clinicians without bot)
- Interaction term (experience × bot condition) is statistically significant (p < 0.05) in a mixed-effects model predicting ASA-PS accuracy

### Failure Condition

**Uniform benefit:** Both attendings and trainees show significant ASA-PS accuracy improvement in bot condition with no significant increase in commission errors. This falsifies the contrarian's selective attention hypothesis and supports unrestricted deployment — the strongest possible positive result for the system.

**Uniform harm:** Both groups show increased commission errors with no accuracy benefit. This supports restricting or abandoning the system entirely.

**Null result:** No significant effects in either group. This suggests that the bot as currently designed does not affect clinical assessment in either direction — a finding that redirects attention to implementation science and workflow integration rather than technical optimization.

### Unresolved Disagreement

The innovator and pragmatist would argue this study is premature before technical benchmarks are established — that testing clinical effects before knowing the system's hallucination profile conflates technical and clinical evaluation. The contrarian argues the opposite: that technical benchmarks are insufficient surrogates for clinical effects and that running them first creates path dependency that delays the outcome measurement that actually matters. **This is a genuine methodological disagreement about research sequencing that the synthesis cannot resolve.** The recommendation here is to design this study in parallel with Hypotheses 1 and 2 rather than sequentially, accepting the resource cost of parallelism as insurance against the contrarian's scenario — a technically optimized system whose clinical value proposition is misconceived.

---

## Summary Table

| | **H1: Asymmetric Error Profiling** | **H2: Temporal Provenance vs. SHAP** | **H3: Stratified Deployment Value** |
|---|---|---|---|
| **Primary Gap** | Hallucination characterization (Gap 2) | Trust calibration + XAI format (Gaps 3–4) | Clinical outcome validity (Gap 6) |
| **Novel Contribution** | Fail-loud safety engineering applied to RAG configuration | Temporal provenance as superior explanation modality; liability salience as moderator | Experience × bot interaction as deployment targeting criterion |
| **Contrarian Concern Addressed** | Cognitive overload tested as secondary outcome | Liability behavior tested via salience manipulation | Directly tests automation bias and selective attention hypothesis |
| **Primary Failure Redirect** | Generation-side interventions | Governance and liability allocation | Implementation science or system abandonment |
| **Timeline** | 6–8 weeks | 12–16 weeks (IRB + recruitment) | 16–24 weeks |
| **Unresolved Disagreement** | Ground truth reliability; outcomes ≠ accuracy | Study validity boundary for deployment trust | Research sequencing: technical-first vs. outcome-parallel |

---

## Standing Unresolved Disagreements Across All Hypotheses

**Disagreement 1 — Ground truth validity:** The contrarian's point that ASA-PS kappa ~0.6 makes the benchmarking target itself unreliable is not resolved by any of these hypotheses. It is a structural limitation of the research program that requires either a better outcome measure (actual perioperative adverse events, which requires years of follow-up) or explicit acknowledgment that the program measures retrieval accuracy against a consensus standard, not clinical value.

**Disagreement 2 — Research sequencing:** The innovator and pragmatist treat outcome measurement as downstream of technical validation. The contrarian treats this sequencing as the field's primary methodological error. The synthesis recommends parallel design but cannot mandate it; the resource allocation decision belongs to the implementing team and will likely be resolved by funding constraints rather than methodological argument.

**Disagreement 3 — Liability as first-order constraint:** The contrarian's multi-site adoption prediction (> 40 percentage point variance explained by governance variables rather than clinician trust) is not testable within any of the three hypotheses above. It requires a deployment study that is beyond the current scope. The synthesis treats this as a known blind spot: the research program can optimize technical performance and explanation design while remaining entirely uninformative about whether the system will actually be used in the institutional environments where it would need to operate.