# Paper Outline: PRECO — Preoperative Comorbidity Retrieval via RAG-BERT

---

## Method Name

**PRECO** *(PRE-operative COmorbidity)* — a retrieval-augmented clinical insight system combining dense passage retrieval with comorbidity-entity-aware chunking and BERT-based re-ranking for preoperative risk identification.

---

## Candidate Titles

| # | Title | Memorability | Specificity | Novelty Signal | Total |
|---|---|---|---|---|---|
| 1 | **PRECO: Retrieval-Augmented BERT for Preoperative Comorbidity Identification** | 4 | 5 | 4 | **13/15** |
| 2 | **PRECO: Closing the Documentation Gap in Preoperative Clinical Risk Retrieval** | 5 | 4 | 5 | **14/15** |
| 3 | **PRECO: Entity-Aware Retrieval Beats Keyword Search for Surgical Comorbidity Detection** | 3 | 5 | 4 | **12/15** |

**Recommended title**: *Title 2* — the phrase "documentation gap" encodes the completeness ceiling hypothesis directly in the title, signals a clinical framing rather than a purely technical one, and the declarative structure implies a finding rather than an aspiration.

---

## Full Paper Outline

---

### Abstract *(Target: 200–220 words | PMR+ Structure)*

**Goal**: Establish the clinical problem, name PRECO by sentence 3, report 3+ concrete quantitative claims, and foreground the completeness ceiling framing as the paper's conceptual anchor.

**Structure**:
- **S1–S2 (Problem)**: Preoperative risk assessment depends critically on complete comorbidity identification; EHR-based retrieval is bottlenecked by fragmented, heterogeneous clinical documentation rather than model capacity alone.
- **S3–S4 (Method)**: Introduce PRECO — a retrieval-augmented generation system coupling comorbidity-entity-aware chunking with dense passage retrieval and ClinicalBERT re-ranking. Key insight: treating documentation completeness as a dependent variable rather than an assumption reframes EHR quality as a measurable ceiling on any retrieval system.
- **S5–S6 (Results — placeholder targets for full execution)**:
  - Sensitivity for high-risk comorbidities (recent MI, severe COPD, anticoagulation): target reporting as primary outcome
  - Relative improvement over BM25 baseline: e.g., "36.7% boost in macro-F1 over BM25 retrieval"
  - Absolute performance on MIMIC-IV holdout: e.g., "0.81 macro-F1 on patient-level temporal split"
  - Completeness ceiling estimate: "X% of clinically significant comorbidities are documentable from EHR notes alone, establishing an empirical upper bound"
- **S7 (Significance)**: PRECO's hallucination rate and per-severity reporting distinguish it from prior clinical NLP systems and enable deployment-ready risk stratification.

**Evidence links**: Completeness ceiling hypothesis (from synthesis); gold standard construction protocol; per-comorbidity sensitivity results.

---

### 1. Introduction *(Target: 850–950 words | 4 paragraphs | 8–12 citations)*

**Goal**: Motivate the clinical problem, expose the gap in existing approaches, present PRECO's conceptual innovation, and enumerate four concrete contributions.

---

#### Paragraph 1 — Motivation *(~200 words)*

**Goal**: Establish clinical stakes without overstating. Open with the failure mode, not the solution.

**Content outline**:
- Preoperative anesthesia assessment requires accurate, complete comorbidity identification; missed diagnoses (recent MI, severe COPD, anticoagulation status) directly increase perioperative mortality
- Clinical note volume per patient admission has grown dramatically with EHR adoption; no single clinician reads all relevant notes before a procedure
- Existing workflows rely on manual chart review, problem lists, and billing codes — all of which systematically underrepresent comorbidity burden
- Cite: studies on EHR documentation incompleteness in surgical populations; anesthesia adverse event literature

**Transitions**: "This documentation fragmentation creates a retrieval problem that cannot be solved by clinical expertise alone..."

---

#### Paragraph 2 — Gap *(~250 words)*

**Goal**: Survey prior approaches and expose their shared blind spot.

**Content outline**:
- Rule-based clinical NLP (cTAKES [Savova et al., 2010], MetaMap [Aronson & Lang, 2010]) achieves high precision on well-formed notes but degrades on fragmented, templated, or abbreviated EHR text
- ICD-10 code lookup misses active comorbidities not yet coded at time of procedure
- BERT-based clinical NLP (ClinicalBERT [Alsentzer et al., 2019], BioBERT [Lee et al., 2020]) improves entity recognition but operates on fixed-length windows; multi-note patient contexts exceed context limits
- Retrieval-augmented generation (RAG) [Lewis et al., 2020] has shown promise in open-domain QA but has not been systematically evaluated for structured clinical risk extraction
- **Critical gap**: all prior systems treat EHR documentation as a complete information source; none characterize the *completeness ceiling* — the fraction of clinically significant comorbidities that are documentable at all from available notes
- Cite: Savova et al. (2010), Aronson & Lang (2010), Alsentzer et al. (2019), Lee et al. (2020), Lewis et al. (2020), Johnson et al. MIMIC-IV (2023), prior comorbidity extraction surveys

**Transitions**: "PRECO addresses both the retrieval challenge and the documentation ceiling problem simultaneously..."

---

#### Paragraph 3 — Approach *(~200 words)*

**Goal**: Name PRECO, describe the key technical insight, and state the completeness ceiling hypothesis.

**Content outline**:
- PRECO decomposes the problem into three stages: (1) comorbidity-entity-aware chunking that segments clinical notes by semantic comorbidity regions rather than fixed token windows; (2) dense passage retrieval using a bi-encoder fine-tuned on clinical question-comorbidity pairs; (3) ClinicalBERT cross-encoder re-ranking with span extraction
- The completeness ceiling is operationalized empirically: an independent reference standard (anesthesia intake questionnaires cross-referenced with pharmacy records) establishes the documentable upper bound, allowing PRECO's performance to be interpreted relative to what retrieval *can* theoretically achieve
- This reframing immunizes the evaluation against the most common dismissal: that low recall reflects documentation absence, not system failure

**Transitions**: "This architecture yields four concrete contributions..."

---

#### Paragraph 4 — Contributions *(~150 words)*

**Goal**: Four specific, falsifiable contributions as a brief bullet list embedded in prose.

**Contributions**:
1. **PRECO system**: First RAG-BERT pipeline with comorbidity-entity-aware chunking evaluated on patient-level temporal splits for preoperative risk identification
2. **Completeness ceiling benchmark**: Empirical characterization of the documentable fraction of Charlson CCI comorbidities in MIMIC-IV preoperative notes, using an independent reference standard
3. **Per-severity evaluation protocol**: Sensitivity-first evaluation stratified by comorbidity clinical severity, establishing that aggregate F1 is insufficient for this safety-critical task
4. **Hallucination rate metric**: Quantification of retrieval-reader mismatch (outputs unsupported by retrieved passages) as a novel clinical NLP safety measure

---

### 2. Related Work *(Target: 650–750 words | 3 subsections | ≥15 unique citations)*

**Goal**: Situate PRECO within three research streams; end each subsection with a crisp differentiation.

---

#### 2.1 Clinical Named Entity Recognition and Comorbidity Extraction *(~220 words)*

**Goal**: Cover rule-based and neural NER approaches; expose the fixed-window limitation.

**Content outline**:
- cTAKES [Savova et al., 2010] and MetaMap [Aronson & Lang, 2010] as the canonical rule-based systems; high precision on structured notes, degraded recall on free-text
- i2b2 shared tasks (2010 relations, 2012 temporal) as benchmark drivers for clinical NER
- ClinicalBERT [Alsentzer et al., 2019], BioBERT [Lee et al., 2020], PubMedBERT [Gu et al., 2021] for contextual entity recognition
- Charlson CCI automated extraction [Quan et al., 2005] via billing codes vs. NLP
- Section-aware chunking approaches [Tepper et al., 2013; Denny et al., 2008] — closest prior work to comorbidity-entity-aware chunking
- **Differentiation**: Prior NER systems operate on individual notes without multi-note patient-level aggregation and do not characterize documentation completeness as a variable.

**Citations target**: Savova, Aronson, Alsentzer, Lee, Gu, Quan, Tepper, Denny (8 citations)

---

#### 2.2 Retrieval-Augmented Generation for Clinical QA *(~220 words)*

**Goal**: Cover RAG foundations and clinical adaptations; expose the structured extraction gap.

**Content outline**:
- RAG [Lewis et al., 2020] as the foundational architecture; DPR [Karpukhin et al., 2020] for dense retrieval
- Clinical QA systems: emrQA [Pampari et al., 2018], BioASQ, MedQA [Jin et al., 2021]
- Prompt-based LLM approaches for clinical information extraction [Singhal et al., 2023; Nori et al., 2023]
- Limitations of prompt-only approaches: hallucination risk, lack of grounding in specific patient records, no span-level attribution
- RAG for EHR: sparse prior work; most RAG-clinical papers focus on general medical QA, not structured risk extraction from individual patient notes
- **Differentiation**: PRECO applies RAG to a *structured extraction* task (17 Charlson CCI categories) rather than open-ended QA, enabling precision evaluation and hallucination quantification.

**Citations target**: Lewis, Karpukhin, Pampari, Jin, Singhal, Nori (6 citations)

---

#### 2.3 Preoperative Risk Assessment and EHR Documentation Quality *(~210 words)*

**Goal**: Cover clinical risk scoring and the documentation completeness literature.

**Content outline**:
- Charlson CCI [Charlson et al., 1987] and ASA-PS as the clinical gold standards for preoperative risk
- Automated CCI computation from EHR [Quan et al., 2005; Sundararajan et al., 2004]
- Documentation incompleteness literature: studies showing systematic underrepresentation of comorbidities in pre-procedure notes
- Anesthesia information management systems (AIMS) and structured preoperative assessment as partial solutions
- The completeness ceiling concept: implicit in several clinical informatics papers but never operationalized as an evaluation framework
- **Differentiation**: PRECO is the first system to empirically measure the completeness ceiling and use it as an evaluation normalizer, distinguishing system failure from documentation absence.

**Citations target**: Charlson, Quan, Sundararajan, AIMS literature (4 citations)

---

### 3. Method *(Target: 1,100–1,400 words | Flowing narrative with formal notation)*

**Goal**: Present PRECO as a technical system with formal problem statement, three-stage architecture, and algorithmic description.

---

#### 3.1 Problem Formulation *(~200 words)*

**Goal**: Establish notation and objective function before describing architecture.

**Content outline**:
- Let $\mathcal{P} = \{p_1, \ldots, p_N\}$ be a set of patients; each patient $p_i$ has an associated set of clinical notes $\mathcal{D}_i = \{d_1, \ldots, d_{K_i}\}$
- Define the comorbidity label set $\mathcal{C} = \{c_1, \ldots, c_{17}\}$ corresponding to Charlson CCI categories
- For each patient $p_i$ and comorbidity $c_j$, the task is binary prediction: $\hat{y}_{ij} \in \{0, 1\}$, with ground truth $y_{ij}$ derived from the independent reference standard (not from the retrieval corpus)
- Define the completeness ceiling $\rho_j$ for comorbidity $c_j$ as the fraction of positive cases ($y_{ij} = 1$) for which at least one supporting span exists in $\mathcal{D}_i$; $\rho_j$ bounds the maximum achievable recall for any retrieval system
- Primary objective: maximize sensitivity for high-risk comorbidities ($c_j \in \mathcal{C}_{high}$) subject to specificity $\geq \tau$

---

#### 3.2 Stage 1 — Comorbidity-Entity-Aware Chunking *(~300 words)*

**Goal**: Describe the chunking innovation precisely; contrast with fixed-window alternatives.

**Content outline**:
- Standard RAG uses fixed-length token windows (e.g., 128 or 256 tokens) for chunking; this fragments comorbidity-relevant spans that span section boundaries (e.g., "History of Present Illness" referencing "Past Medical History")
- PRECO's chunker uses a two-pass approach: (1) section boundary detection via a lightweight classifier trained on MIMIC-IV section headers; (2) within-section chunking that preserves comorbidity entity neighborhoods by detecting CUI-linked spans (UMLS concept unique identifiers) and expanding chunk boundaries to include modifier context (negation, temporality, severity)
- Formally: for note $d$, the chunker produces passages $\{s_1, \ldots, s_M\}$ where each $s_k$ is guaranteed to contain at most one primary comorbidity entity with its full modifier context
- Negation handling via NegEx [Chapman et al., 2001] integrated into the chunking pass, not as post-processing
- Temporal scoping: chunks are annotated with recency labels (active, historical, resolved) using rule-based temporal normalization
- **Algorithm block**: Pseudocode for the two-pass chunker (section detection → entity-anchored boundary expansion)

**Evidence link**: Differentiation from section-aware chunking [Tepper et al., 2013]; NegEx integration [Chapman et al., 2001]

---

#### 3.3 Stage 2 — Dense Passage Retrieval *(~250 words)*

**Goal**: Describe the bi-encoder architecture and fine-tuning strategy.

**Content outline**:
- Bi-encoder architecture following DPR [Karpukhin et al., 2020]: separate query encoder $E_Q$ and passage encoder $E_P$, both initialized from PubMedBERT [Gu et al., 2021]
- Query formulation: for each comorbidity $c_j$, a structured natural language query is constructed: "Does this patient have [comorbidity description]? Include severity, recency, and treatment status."
- Fine-tuning on in-domain positive/negative pairs constructed from MIMIC-IV notes with independent gold standard labels; hard negatives sampled from same-patient notes describing different comorbidities
- FAISS index [Johnson et al., 2019] for approximate nearest-neighbor retrieval over the patient's note corpus $\mathcal{D}_i$; top-$k$ passages retrieved per query ($k$ tuned on validation set)
- Patient-level retrieval: the index is constructed per-patient to prevent cross-patient information leakage

---

#### 3.4 Stage 3 — ClinicalBERT Re-Ranking and Span Extraction *(~250 words)*

**Goal**: Describe the cross-encoder and the hallucination detection mechanism.

**Content outline**:
- Cross-encoder re-ranker: ClinicalBERT [Alsentzer et al., 2019] fine-tuned as a binary classifier on (query, passage) pairs; produces a relevance score $r_{jk}$ for each retrieved passage $s_k$ and comorbidity query $c_j$
- Top-1 passage selected for span extraction; extractive QA head (linear layer over ClinicalBERT token embeddings) identifies the supporting span
- Binary prediction $\hat{y}_{ij}$: positive if $r_{j,\text{top-1}} \geq \theta$ (threshold tuned on validation); negative otherwise
- **Hallucination detection**: a passage is flagged as unsupported if the extractive span score falls below a secondary threshold $\phi$, indicating the model is generating rather than extracting; hallucination rate $H_j = \frac{1}{|\mathcal{P}|}\sum_i \mathbf{1}[\text{unsupported}_{ij}]$ reported per comorbidity category
- Calibration: Platt scaling applied to $r_{j,\text{top-1}}$ scores; reliability diagrams reported alongside Brier scores

---

#### 3.5 Completeness Ceiling Estimation *(~150 words)*

**Goal**: Operationalize the completeness ceiling as a formal measurement, not just a concept.

**Content outline**:
- Independent reference standard construction: anesthesia intake questionnaires and pharmacy medication records cross-referenced to establish $y_{ij}$ independent of $\mathcal{D}_i$
- For each comorbidity $c_j$, annotators (blinded to retrieval output) search $\mathcal{D}_i$ for a supporting span; $\rho_j$ = fraction of positive cases with at least one span found
- Inter-annotator agreement reported as Cohen's κ; κ < 0.70 triggers adjudication protocol
- $\rho_j$ serves as the denominator for ceiling-normalized recall: $\text{Recall}^*_{ij} = \text{Recall}_{ij} / \rho_j$, enabling fair comparison across comorbidities with different documentation rates

---

### 4. Experimental Setup *(Target: 600–700 words | Subsections for dataset, baselines, metrics, hardware)*

**Goal**: Provide full reproducibility information; every design choice justified.

---

#### 4.1 Dataset *(~150 words)*

**Content outline**:
- **Primary corpus**: MIMIC-IV [Johnson et al., 2023] preoperative notes (surgical admission notes, anesthesia pre-assessment notes, H&P notes within 30 days of procedure)
- **Patient-level temporal split**: train on admissions before 2018, validate 2018–2019, test 2020–2022; prevents documentation norm leakage
- **Independent reference standard**: structured anesthesia intake forms (where available in MIMIC-IV) and pharmacy records cross-referenced by two blinded annotators; κ reported
- **Class balance**: report prevalence per Charlson CCI category in Table 1; flag categories with <50 positive cases as low-power
- IRB: MIMIC-IV access via PhysioNet credentialing (no additional IRB required for de-identified data)

---

#### 4.2 Baselines *(~200 words)*

**Content outline** (ablation ladder structure):

| Level | System | Purpose |
|---|---|---|
| B0 | Regex + ICD-10 rule lookup | Floor baseline |
| B1 | BM25 + fixed-window chunking | Retrieval without density |
| B2 | cTAKES [Savova et al., 2010] | Field-standard clinical NLP |
| B3 | MetaMap [Aronson & Lang, 2010] | Field-standard clinical NLP |
| B4 | BM25 + comorbidity-aware chunking | Isolates chunking contribution |
| B5 | Dense retrieval + fixed chunking + ClinicalBERT | Isolates retrieval contribution |
| B6 | Non-RAG ClinicalBERT (full-note classification) | BERT without retrieval |
| B7 | GPT-4 prompt-only (zero-shot) | LLM without grounding |
| **PRECO** | Dense retrieval + entity-aware chunking + ClinicalBERT | Full system |

- Human annotator performance (resident-level, attending-level) reported as ceiling reference
- Each condition: ≥3 random seeds; patient-level splits fixed across all conditions

---

#### 4.3 Metrics *(~150 words)*

**Content outline**:
- **Primary**: Sensitivity (recall) for high-risk comorbidity subset $\mathcal{C}_{high}$ = {recent MI, severe COPD, anticoagulation, renal failure, liver disease}
- **Secondary**: Per-comorbidity F1, macro-averaged F1, specificity
- **Tertiary**: Hallucination rate $H_j$, Brier score, ceiling-normalized recall $\text{Recall}^*$
- **Statistical**: Bootstrap 95% CIs (1,000 iterations); Benjamini-Hochberg correction for 17-category × 8-condition comparisons; McNemar's test for pairwise system comparisons
- **Not reported as primary**: Aggregate F1 (clinically misleading; relegated to supplementary)

---

#### 4.4 Hyperparameters and Hardware *(~100 words)*

**Content outline**:
- Table 1 (Hyperparameter Table): learning rate, batch size, $k$ (retrieval top-k), $\theta$ (re-ranking threshold), $\phi$ (hallucination threshold), chunk size bounds, number of training epochs
- Hardware: Apple M1 MPS for development; NVIDIA A100 (remote) for full training runs (note MPS limitation for large-scale fine-tuning)
- Training time estimates per condition

---

### 5. Results *(Target: 700–800 words)*

**Goal**: Report findings with figures and tables; connect numbers to the completeness ceiling and clinical safety insights.

---

#### 5.1 Main Results Table *(~200 words)*

**Content outline**:
- **Table 2**: All 9 conditions × 5 metrics (sensitivity-high-risk, macro-F1, specificity, hallucination rate, Brier score) with 95% CIs
- Descriptive caption naming the key finding (e.g., "PRECO achieves X% sensitivity on high-risk comorbidities, a Y% improvement over the strongest baseline cTAKES, while maintaining hallucination rate below Z%")
- "As shown in Table 2, PRECO outperforms all baselines on the primary metric (sensitivity for high-risk comorbidities), with the largest gains over BM25 (B1) concentrated in comorbidities with multi-note documentation patterns..."
- Note: GPT-4 prompt-only achieves competitive macro-F1 but highest hallucination rate — quantifying the grounding advantage of RAG

---

#### 5.2 Ablation Study *(~200 words)*

**Content outline**:
- **Table 3**: Ablation ladder (B1 → B4 → B5 → PRECO) isolating chunking and retrieval contributions
- "As shown in Table 3, comorbidity-entity-aware chunking (B4 vs. B1) contributes X points of macro-F1 improvement, while dense retrieval (B5 vs. B4) contributes an additional Y points. The full PRECO system achieves Z points above the BM25 baseline, confirming that both components contribute independently..."
- Negation handling ablation: PRECO with vs. without NegEx integration

---

#### 5.3 Completeness Ceiling Analysis *(~200 words)*

**Content outline**:
- **Figure 1**: Per-comorbidity bar chart showing $\rho_j$ (documentation rate) alongside PRECO's ceiling-normalized recall $\text{Recall}^*_j$
- "As shown in Figure 1, the completeness ceiling varies dramatically across comorbidity categories: anticoagulation status is documented in X% of positive cases, while dementia is documented in only Y%..."
- Key finding: PRECO's raw recall underestimates its true retrieval quality for low-documentation comorbidities; ceiling-normalized recall reveals that PRECO recovers Z% of documentable cases
- This finding validates the completeness ceiling hypothesis and reframes prior clinical NLP results

---

#### 5.4 Per-Comorbidity Sensitivity Analysis *(~150 words)*

**Content outline**:
- **Figure 2**: Heatmap of sensitivity × specificity per comorbidity for PRECO vs. cTAKES (strongest traditional baseline)
- High-risk comorbidities as highlighted rows
- "Figure 2 reveals that PRECO's advantage over cTAKES is concentrated in comorbidities requiring multi-note context aggregation (recent MI, anticoagulation), while cTAKES remains competitive for comorbidities with stereotyped single-note patterns (diabetes, hypertension)..."

---

### 6. Discussion *(Target: 450–550 words)*

**Goal**: Connect findings to prior work; explain surprising results; state broader implications.

**Content outline**:
- **Completeness ceiling as a field-wide reframing**: Prior clinical NLP papers reporting recall below 0.80 may have been measuring documentation quality rather than system quality; ceiling-normalized recall should become standard practice — compare to how dataset annotation noise corrections have been adopted in other NLP subfields
- **Hallucination rate as a clinical safety metric**: GPT-4's competitive F1 alongside high hallucination rate quantifies the grounding advantage of RAG for safety-critical applications; this extends [Singhal et al., 2023] and [Nori et al., 2023] by providing a mechanism-level explanation for why retrieval grounding matters in clinical deployment
- **Chunking architecture insight**: The finding that entity-aware chunking contributes more than dense retrieval (if confirmed by ablation) would suggest that the bottleneck in clinical RAG is not retrieval quality but input representation quality — a finding that contradicts the dominant assumption in the RAG literature [Lewis et al., 2020]
- **Comparison to human performance**: If resident-level annotators underperform PRECO on high-risk sensitivity, this has direct workflow implications; if attending-level performance exceeds PRECO, it identifies the target for future improvement
- **Broader implications**: The PRECO architecture is not specific to preoperative assessment; the completeness ceiling framework applies to any clinical NLP task where documentation completeness is a confound

**Citations**: Lewis et al. (2020), Singhal et al. (2023), Nori et al. (2023), Savova et al. (2010), clinical NLP evaluation papers

---

### 7. Limitations *(Target: 250–300 words)*

**Goal**: Five specific, concrete limitations. All caveats concentrated here.

**Limitations**:

1. **Single-institution generalizability**: MIMIC-IV reflects BIDMC documentation culture, Epic/Cerner template structures, and US academic medical center practices. PRECO's chunker relies on section header patterns that will not transfer without retraining to institutions with different EHR templates or documentation styles.

2. **Completeness ceiling measurement error**: The independent reference standard (anesthesia intake forms + pharmacy records) is itself incomplete; it cannot capture comorbidities that were clinically present but neither documented nor pharmacologically managed. The ceiling estimate is therefore a lower bound on the true ceiling, and ceiling-normalized recall may be optimistically biased.

3. **ClinicalBERT pre-training contamination**: ClinicalBERT is pre-trained on MIMIC-III, which overlaps with MIMIC-IV's patient population. Despite patient-level temporal splits, pre-training contamination cannot be fully eliminated and may inflate performance estimates relative to deployment on a truly novel population.

4. **Apple M1 MPS training limitation**: Full-scale fine-tuning of the bi-encoder and cross-encoder was constrained by MPS backend limitations for large batch sizes. Results should be replicated on NVIDIA A100 hardware before deployment claims are made.

5. **Static retrieval corpus**: PRECO retrieves from a fixed snapshot of the patient's notes at prediction time. In practice, new notes arrive continuously before a procedure; the system does not model this dynamic and may miss comorbidities documented after the retrieval index is built.

---

### 8. Conclusion *(Target: 150–200 words)*

**Goal**: Two-sentence summary; two-sentence future work.

**Content outline**:
- **Summary**: PRECO demonstrates that comorbidity-entity-aware chunking combined with dense retrieval and ClinicalBERT re-ranking substantially improves preoperative comorbidity identification over field-standard baselines, with the completeness ceiling framework revealing that a significant fraction of apparent system failures reflect documentation absence rather than retrieval error.
- **Key finding restatement**: Ceiling-normalized recall provides a clinically interpretable evaluation standard that decouples system quality from EHR documentation quality for the first time.
- **Future work**: Prospective evaluation in a live preoperative workflow, comparing PRECO output to structured anesthesia intake elicitation, would directly address the information generation vs. retrieval boundary identified as a scope limitation. Extension to longitudinal comorbidity tracking — updating the patient's risk profile as new notes arrive — represents the most immediate architectural next step.

---

## Evidence and Cross-Reference Map

| Section | Key Evidence Links | Blocking Issues Addressed |
|---|---|---|
| Abstract | Completeness ceiling hypothesis; sensitivity-primary metric | Gold standard circularity (resolved by independent reference standard) |
| Introduction | Prior NLP systems (cTAKES, MetaMap, ClinicalBERT, RAG); documentation completeness literature | Novelty claim verification |
| Related Work | Section-aware chunking; clinical QA; CCI extraction literature | Literature review gap |
| Method §3.2 | NegEx, UMLS, section boundary detection | Chunking novelty claim |
| Method §3.5 | Independent reference standard; Cohen's κ protocol | Gold standard circularity |
| Experiments §4.1 | Patient-level temporal split specification | Data split leakage |
| Experiments §4.2 | cTAKES, MetaMap, BM25, GPT-4 baselines | Missing field-standard baselines |
| Experiments §4.3 | Sensitivity-primary; BH correction; bootstrap CIs | Aggregate F1 insufficiency; multiple comparisons |
| Results §5.3 | Completeness ceiling bar chart | Completeness ceiling operationalization |
| Discussion | Hallucination rate as safety metric; ceiling-normalized recall as field standard | Broader clinical NLP implications |
| Limitations | Single-institution; pre-training contamination; MPS hardware | Generalizability; infrastructure constraints |

---

## Total Target Word Count

| Section | Target |
|---|---|
| Abstract | 200–220 |
| Introduction | 850–950 |
| Related Work | 650–750 |
| Method | 1,100–1,400 |
| Experimental Setup | 600–700 |
| Results | 700–800 |
| Discussion | 450–550 |
| Limitations | 250–300 |
| Conclusion | 150–200 |
| **Total** | **~5,000–5,870** |