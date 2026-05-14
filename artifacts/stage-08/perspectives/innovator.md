# Novel Hypotheses for Clinical Insight Bot: Preoperative Comorbidity Retrieval

---

## Hypothesis 1: "Hallucination Asymmetry as a Safety Signal" — Directional Error Profiling Predicts Clinically Safe RAG Configurations

### Bold Claim
LLM hallucinations in preoperative comorbidity retrieval are **not randomly distributed** — they exhibit a systematic directional asymmetry (commission errors/"fabricated diagnoses" vs. omission errors/"missed comorbidities") that is **predictably modulated by retrieval chunk size and similarity threshold** in RAG pipelines. Counterintuitively, a RAG configuration tuned to *maximize recall at the cost of precision* will produce a **clinically safer hallucination profile** (more false positives, fewer missed contraindications) than a precision-optimized configuration — and this asymmetry can be detected and exploited within a single GPU session using synthetic EHR cases.

### Cross-Domain Inspiration
**Aerospace fault detection and nuclear safety engineering**: In safety-critical systems, asymmetric error tolerance is a foundational design principle — false alarms are acceptable; missed failures are catastrophic. Smoke detectors are deliberately tuned toward high sensitivity. This "fail-loud" philosophy has never been formally applied to LLM retrieval tuning in clinical AI, where the field defaults to balanced F1 optimization.

**Signal detection theory (psychophysics)**: The ROC framework distinguishes hit rate from false alarm rate as independently manipulable parameters. RAG hyperparameters are, in effect, operating point selectors on a clinical safety ROC curve — a framing entirely absent from the NLP/clinical AI literature.

### Rationale Grounded in Literature Gaps
- Gap 2 identifies hallucination characterization as absent for preoperative contexts, but frames it as a binary problem (hallucinate/not hallucinate).
- The synthesis notes that acceptable hallucination tolerance is "effectively zero for certain comorbidities" — but this implicitly acknowledges that *direction* of error matters, not just rate.
- No reviewed source applies asymmetric loss functions to RAG configuration selection in clinical retrieval; existing RAG literature optimizes symmetric metrics (F1, BLEU, ROUGE).
- The CFS multi-source requirement (Gap 5) means retrieval completeness (recall) is architecturally more critical than retrieval purity (precision) for frailty-relevant data assembly.

### Measurable Prediction
**Prediction**: Across 5 RAG configurations varying chunk size (128, 256, 512 tokens) and cosine similarity threshold (0.6, 0.7, 0.8), evaluated on 50 synthetic preoperative EHR cases with ground-truth comorbidity labels:

- **High-recall configurations** (low threshold, large chunks) will produce commission:omission error ratios **> 3:1**
- **High-precision configurations** (high threshold, small chunks) will produce commission:omission ratios **< 1:1** (more omissions than fabrications)
- The clinically safer configuration (highest recall, lowest omission rate for ASA-PS-relevant comorbidities) will be **identifiable as a distinct Pareto-optimal point** on the commission/omission trade-off curve

**Failure Condition**: Hypothesis is **rejected** if commission:omission ratios across all 5 configurations fall within a 0.8–1.2 range (i.e., errors are directionally symmetric), OR if the highest-recall configuration fails to achieve omission error rate < 15% on safety-critical comorbidities (malignant hyperthermia susceptibility, anticoagulation status, severe renal impairment).

### Implementation (≤30 min, single GPU)
1. Generate 50 synthetic EHR vignettes using GPT-4 API (or local Llama-3-8B) with known ground-truth comorbidity profiles mapped to ASA-PS categories (~5 min)
2. Build 5 RAG configurations using LangChain + FAISS on a local vector store (~10 min)
3. Run retrieval + generation across all configurations, score commission vs. omission errors against ground truth (~10 min)
4. Plot commission/omission asymmetry curve, identify Pareto-optimal safety configuration (~5 min)

### Estimated Risk Level
**Medium** — The directional asymmetry prediction is falsifiable and grounded in engineering analogy, but synthetic EHR cases may not capture the distributional complexity of real heterogeneous EHR data. Generalizability to real clinical deployment requires subsequent validation (Priority 2 in synthesis). However, the *existence* of asymmetry is highly likely given known RAG sensitivity-precision trade-offs; the clinical safety framing is the novel contribution.

---

## Hypothesis 2: "Temporal Decay Weighting as a Trust Calibration Lever" — Recency-Stamped Evidence Chains Outperform SHAP/LIME for Clinician Reliance Calibration in Pre-Assessment Workflows

### Bold Claim
Clinician trust miscalibration in AI-generated preoperative comorbidity summaries is **not primarily caused by opacity of model reasoning** (the XAI assumption) but by **temporal ambiguity** — clinicians cannot determine whether retrieved comorbidities reflect current versus historical patient status. A "temporal evidence chain" explanation format (displaying the three most recent source documents with date-stamps and a recency decay score per comorbidity flag) will produce **significantly better trust calibration** than SHAP feature importance scores, measurable as reduced over-reliance on stale AI outputs and increased appropriate rejection of outdated comorbidity flags — and this can be tested computationally using simulated clinician decision proxies within 30 minutes.

### Cross-Domain Inspiration
**Financial risk modeling and credit scoring**: Credit agencies weight recent payment history more heavily than historical behavior using exponential decay functions. The "recency premium" is a well-validated behavioral finance principle — humans update beliefs more strongly on recent evidence. This has never been translated into XAI explanation design for clinical AI, despite the temporal sensitivity of perioperative risk data being explicitly flagged in the frailty literature.

**Epidemiology of clinical note staleness**: The information half-life problem — the rate at which clinical data becomes clinically irrelevant — is well-characterized in chronic disease management (e.g., HbA1c values lose relevance after ~3 months) but has not been operationalized as an *explanation design variable* in AI systems.

### Rationale Grounded in Literature Gaps
- `church2020scoping` explicitly flags temporal sensitivity as a CFS design requirement: "the bot must retrieve and date-stamp clinically current information rather than historical diagnoses."
- Gap 3 identifies trust calibration as unmeasured in perioperative settings, but the synthesis and `hassija2023interpreting` default to SHAP/LIME as the assumed solution — without questioning whether *feature importance* is the right explanation dimension for time-sensitive clinical retrieval.
- `asan2020artificial` notes that trust is maintained through "demonstrated accuracy in context" — but for a preoperative bot, "accuracy in context" is inseparable from "accuracy at the right time point."
- Gap 4 notes that XAI formats may "add cognitive burden rather than supporting decision-making" under time pressure — temporal evidence chains are cognitively simpler than SHAP waterfall plots and map directly onto how clinicians already think about chart review ("when was this last documented?").
- **Counter-intuitive dimension**: The hypothesis challenges the mainstream XAI literature's implicit assumption that *mechanistic* explanation (how the model weighted features) is more useful than *provenance* explanation (where and when the evidence came from). For retrieval-based systems, this assumption may be inverted.

### Measurable Prediction
**Prediction**: In a simulated decision task using 30 synthetic preoperative cases (15 with current comorbidities, 15 with historically documented but currently resolved comorbidities):

- Clinician proxies (medical students or residents as surrogates, OR LLM-simulated decision agents as a computational proxy within the 30-minute constraint) shown **temporal evidence chain explanations** will correctly reject stale comorbidity flags at a rate **≥ 70%**
- The same proxies shown **SHAP-style feature importance explanations** will correctly reject stale flags at a rate **≤ 45%** (near-chance, since SHAP does not encode temporal information)
- The delta between conditions (≥25 percentage points) constitutes confirmation

**Failure Condition**: Hypothesis is **rejected** if the difference in correct rejection rates between temporal evidence chain and SHAP conditions is **< 15 percentage points**, OR if temporal evidence chain condition produces *lower* correct acceptance rates for genuinely current comorbidities (i.e., the recency framing induces inappropriate skepticism about valid current flags, measured as false rejection rate > 25%).

### Implementation (≤30 min, single GPU)
1. Generate 30 synthetic preoperative cases with temporally labeled comorbidity ground truth (current vs. resolved) using a local LLM (~5 min)
2. Implement two explanation generators: (a) mock SHAP-style feature weight display, (b) temporal evidence chain with recency decay scores (~8 min)
3. Use GPT-4 or Llama-3 as a simulated decision agent: prompt with case + explanation format, ask "would you act on this comorbidity flag for surgical planning?" — record accept/reject decisions across 30 cases × 2 conditions (~12 min)
4. Compute correct rejection rates per condition, run Fisher's exact test for significance (~5 min)

**Note on LLM-as-proxy validity**: Using LLMs to simulate clinician decisions is a recognized limitation but is defensible as a *computational feasibility screen* — a positive result here would motivate the user-centered design study (Priority 3) with real clinicians, not replace it.

### Estimated Risk Level
**High** — The core claim challenges the dominant XAI paradigm and makes a strong directional prediction about a specific mechanism (temporal ambiguity > mechanistic opacity) that has no direct empirical precedent in clinical AI. The LLM-as-clinician-proxy methodology is a significant validity threat. However, if confirmed even computationally, the hypothesis would reframe the entire XAI design agenda for retrieval-based clinical bots — a high-reward outcome that justifies the risk. The failure condition is stringent and the hypothesis is genuinely falsifiable within the proposed design.

---

## Comparative Summary

| Dimension | Hypothesis 1 | Hypothesis 2 |
|---|---|---|
| **Core Claim** | Hallucination direction is asymmetric and tunable toward clinical safety | Temporal provenance beats SHAP for trust calibration in retrieval AI |
| **Dominant Gap Addressed** | Gap 2 (hallucination) + Gap 5 (multi-source retrieval) | Gap 3 (trust calibration) + Gap 4 (XAI validation) |
| **Cross-Domain Inspiration** | Aerospace safety engineering, signal detection theory | Financial recency weighting, clinical note staleness epidemiology |
| **Mainstream Assumption Challenged** | RAG should optimize balanced F1 | Mechanistic XAI (SHAP/LIME) is the right explanation modality |
| **Risk Level** | Medium | High |
| **Primary Novel Contribution** | Asymmetric loss framing for clinical RAG configuration | Temporal provenance as a superior explanation dimension for retrieval AI |
| **Failure Condition Stringency** | Moderate (directional ratio threshold) | High (dual-sided: sensitivity AND specificity of trust) |

Both hypotheses are designed to be **immediately actionable** as pilot experiments that would either (a) generate publishable null results that constrain the design space, or (b) produce positive signals that justify the higher-cost empirical studies outlined in the synthesis prioritization table.