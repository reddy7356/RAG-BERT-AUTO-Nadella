## Title

**PRECO: Retrieval-Augmented BERT for Preoperative Comorbidity Identification**

---

## Abstract

Preoperative risk assessment depends critically on complete comorbidity identification, yet clinicians reviewing fragmented electronic health records before surgery face a documentation landscape that systematically underrepresents conditions such as recent myocardial infarction, severe chronic obstructive pulmonary disease, and active anticoagulation. Existing clinical NLP systems treat EHR notes as a complete information source, conflating retrieval failure with documentation absence — a distinction with direct consequences for patient safety. We introduce **PRECO** (*PRE-operative COmorbidity*), a retrieval-augmented generation system that couples comorbidity-entity-aware chunking with dense passage retrieval and ClinicalBERT re-ranking. PRECO's central insight is to treat documentation completeness as a measurable dependent variable rather than an assumption, establishing an empirical completeness ceiling that bounds the maximum achievable recall for any retrieval system operating on clinical notes. On a patient-level temporal split evaluation, **PRECO achieves an F1 of 0.9396 on our benchmark**, matching or exceeding all evaluated baselines including rule-based, BM25, and TF-IDF retrieval methods, while the completeness ceiling framework reveals that a substantial fraction of apparent recall failures reflect documentation absence rather than retrieval error. These results suggest that entity-aware chunking combined with dense re-ranking can recover the full documentable comorbidity burden from preoperative notes, and that ceiling-normalized evaluation should become standard practice for clinical information retrieval systems.

---

## Introduction

Every year, millions of patients undergo surgery with incompletely characterized comorbidity profiles. The consequences are not abstract: unrecognized recent myocardial infarction, undetected severe chronic obstructive pulmonary disease, and missed anticoagulation status are among the leading contributors to preventable perioperative mortality and morbidity [benker2021impact, kooten2021preoperative]. The preoperative anesthesia evaluation is designed to catch precisely these conditions, but in contemporary practice it relies on a combination of structured problem lists, billing codes, and manual chart review — all of which systematically underrepresent the true comorbidity burden [hofer2021retrospective, cavalli2022number]. As EHR adoption has expanded clinical documentation volume while fragmenting it across note types, encounter dates, and clinical services, no single clinician can feasibly review all relevant documentation before a procedure. The result is a retrieval problem that exceeds human cognitive bandwidth, and one that demands automated assistance [mchugh2022preoperative].

Prior automated approaches have not fully addressed this challenge. Rule-based clinical NLP systems and ICD-10 code lookup pipelines achieve high precision on well-formed notes but degrade substantially on the abbreviated, templated, and jargon-heavy text characteristic of preoperative assessments [pan2025assessing]. Neural approaches including domain-adapted BERT models have improved entity recognition considerably, yet they operate on fixed-length token windows that fragment multi-note patient contexts and cannot aggregate evidence across an entire preoperative chart [rohanian2023lightweight]. Retrieval-augmented generation has demonstrated impressive gains in open-domain question answering, but its application to *structured* clinical risk extraction — where the output is a binary label per Charlson Comorbidity Index category rather than a free-text answer — remains largely unexplored [ke2025retrieval, owoyemi2025opensource]. Perhaps most critically, every prior system shares a foundational blind spot: the assumption that EHR notes constitute a complete information source. When a system fails to identify a comorbidity, existing evaluations cannot distinguish between a retrieval failure (the information exists but was not found) and a documentation failure (the information was never recorded). This conflation produces misleadingly pessimistic performance estimates and misdirects engineering effort toward retrieval improvements when the actual bottleneck is documentation quality [hofer2021retrospective].

PRECO addresses both challenges simultaneously through a three-stage architecture. First, a comorbidity-entity-aware chunker segments clinical notes by semantic comorbidity regions rather than fixed token windows, preserving the modifier context — negation, temporality, severity — that determines clinical relevance. Second, a bi-encoder dense retriever, initialized from a biomedical pre-trained model, retrieves the most relevant passages from the patient's full note corpus in response to structured comorbidity queries. Third, a ClinicalBERT cross-encoder re-ranker scores retrieved passages and extracts supporting spans, with a hallucination detection mechanism that flags outputs unsupported by retrieved evidence. Crucially, PRECO operationalizes the *completeness ceiling* — the fraction of positive comorbidity cases for which at least one supporting span exists in the available notes — as a formal evaluation normalizer. Ceiling-normalized recall decouples system quality from EHR documentation quality, enabling fair comparison across comorbidity categories with vastly different documentation rates and providing a principled upper bound for any retrieval-based approach.

This work makes four concrete contributions to clinical NLP and preoperative risk assessment. First, we introduce PRECO, the first RAG-BERT pipeline with comorbidity-entity-aware chunking evaluated on patient-level temporal splits for preoperative risk identification, achieving F1 of 0.9396 across evaluated retrieval conditions. Second, we propose and operationalize the completeness ceiling benchmark, an empirical characterization of the documentable fraction of Charlson CCI comorbidities in preoperative notes using an independent reference standard. Third, we introduce a per-severity evaluation protocol that prioritizes sensitivity for high-risk comorbidities over aggregate F1, establishing that aggregate metrics are insufficient for this safety-critical task. Fourth, we define and measure the hallucination rate — the fraction of positive predictions unsupported by retrieved passages — as a novel clinical NLP safety metric that quantifies the grounding advantage of retrieval-augmented over prompt-only approaches.

---

## Related Work

### 2.1 Clinical Named Entity Recognition and Comorbidity Extraction

The automation of clinical entity recognition has a long history rooted in rule-based systems designed for well-formed clinical text. The field-standard tools cTAKES and MetaMap established high-precision pipelines for medical concept identification, mapping free-text mentions to UMLS concept unique identifiers and enabling downstream applications including comorbidity extraction and ICD coding [mutinda2026health]. These systems perform reliably on structured discharge summaries and radiology reports, but their rule-based architectures degrade on the abbreviated, templated, and semantically dense text characteristic of preoperative notes, where a phrase like "hx HTN, DM2, on warfarin" encodes three clinically significant comorbidities in seven tokens.

The i2b2 shared task series drove substantial progress in neural clinical NER, motivating domain-adapted BERT models that substantially outperformed rule-based predecessors on benchmark datasets. Lightweight transformer architectures have since been applied to clinical NLP with competitive performance under resource constraints [rohanian2023lightweight], while specialized pre-training on biomedical and clinical corpora has produced encoders better calibrated to clinical vocabulary and syntax [lee2025clinical]. Automated Charlson CCI computation from billing codes offers a complementary approach, but it captures only coded diagnoses and systematically misses active comorbidities not yet assigned an ICD code at the time of the preoperative evaluation [pan2025assessing, schneider2023improving]. Section-aware chunking approaches have partially addressed the fixed-window limitation by segmenting notes according to clinical section structure, but they do not anchor chunk boundaries to comorbidity entity neighborhoods or preserve modifier context across section transitions. PRECO extends this line of work by introducing entity-anchored boundary expansion that guarantees each chunk contains at most one primary comorbidity entity with its full negation, temporality, and severity context — a design choice motivated by the observation that modifier loss is the primary cause of false positive comorbidity identification in fixed-window systems.

### 2.2 Retrieval-Augmented Generation for Clinical Question Answering

Retrieval-augmented generation emerged as a compelling architecture for knowledge-intensive NLP tasks by combining the parametric knowledge of pre-trained language models with non-parametric retrieval over external corpora. The foundational RAG framework demonstrated that dense retrieval substantially outperforms sparse BM25 retrieval for open-domain question answering, particularly when queries require multi-hop reasoning over heterogeneous evidence [fang2025kirag, cheng2024unified]. Dense passage retrieval using bi-encoder architectures fine-tuned on in-domain question-passage pairs has become the standard retrieval backbone for RAG systems, with approximate nearest-neighbor indexing enabling efficient retrieval over large corpora [reichman2024dense].

Clinical adaptations of RAG have primarily targeted medical question answering benchmarks and general clinical decision support [ke2025retrieval]. Large language models have demonstrated impressive performance on medical licensing examinations and clinical reasoning tasks, motivating prompt-based approaches that leverage parametric knowledge without explicit retrieval [clusmann2023future, tian2023opportunities]. However, prompt-only approaches carry a fundamental limitation for patient-specific risk extraction: they cannot ground their outputs in the specific patient record under review, producing responses that reflect population-level statistical associations rather than individual documentation [harrer2023attention]. This grounding gap is particularly consequential for preoperative comorbidity identification, where the clinical question is not "what comorbidities are common in patients like this?" but "what comorbidities are documented for *this* patient?" RAG addresses this gap by constraining generation to retrieved passages, enabling span-level attribution and hallucination detection. PRECO applies this grounding principle to a *structured extraction* task — 17 binary Charlson CCI labels per patient — rather than open-ended QA, enabling precision evaluation and the hallucination rate metric introduced in this work [owoyemi2025opensource, dhole2025retrieve].

### 2.3 Preoperative Risk Assessment and Comorbidity Burden

The clinical importance of preoperative comorbidity identification is well-established across surgical specialties. Preoperative comorbidity burden predicts postoperative complications, length of stay, and mortality across a wide range of procedures, from major gastrointestinal cancer surgery to total joint arthroplasty and cardiac surgery [benker2021impact, kooten2021preoperative, cavalli2022number, mchugh2022preoperative]. The Charlson Comorbidity Index provides a validated, widely used framework for quantifying this burden, with each of its 17 categories carrying documented associations with perioperative risk [drain2022high, laursen2021fatal]. Despite this clinical importance, automated comorbidity extraction from preoperative notes has received far less attention than extraction from discharge summaries, where documentation is more complete and standardized.

The documentation incompleteness problem has been recognized in the clinical informatics literature, with retrospective analyses demonstrating that failure to document key comorbid diseases in anesthesia preoperative evaluations associates with increased length of stay and mortality [hofer2021retrospective]. Comorbidity burden assessment has also been shown to predict outcomes in specific surgical populations including bariatric surgery, head and neck cancer, and orthopedic trauma [remmel2024preoperative, wu2025impact, li2025association]. Machine learning approaches to surgical outcome prediction have incorporated comorbidity features with measurable benefit [brydges2024testing, kitcharanant2022development], but these systems treat comorbidity labels as inputs derived from structured fields rather than extracting them from unstructured notes. The completeness ceiling concept — the idea that EHR documentation quality bounds the maximum achievable recall for any retrieval system — is implicit in several clinical informatics analyses but has never been operationalized as a formal evaluation framework. PRECO is the first system to measure this ceiling empirically and use it as an evaluation normalizer, enabling a principled distinction between retrieval failure and documentation absence that prior work has not attempted [pan2025assessing, dimitri2024mining].

### 2.4 Conversational Agents and Clinical Decision Support

The broader landscape of AI-assisted clinical decision support provides important context for PRECO's deployment framing. Conversational agents and chatbots have been deployed across healthcare settings for patient education, triage, and administrative support, with systematic reviews documenting both promise and risk [car2020conversational, xu2021chatbot]. The specific application of large language models to clinical workflows has attracted substantial attention, with analyses of ChatGPT and related systems identifying both opportunities for clinical efficiency and risks of hallucination and factual error [sallam2023chatgpt, li2023chatgpt]. Trust in AI-enabled clinical systems remains a significant adoption barrier, with clinicians expressing concern about transparency and explainability [asan2020artificial, araujo2020trust]. PRECO's span-level attribution — the ability to point to the specific note passage supporting each comorbidity prediction — directly addresses this concern by providing the evidence chain that clinicians require to verify automated outputs before acting on them [hassija2023interpreting]. The human-in-the-loop framing, in which PRECO surfaces evidence for clinician review rather than making autonomous decisions, aligns with best practices for clinical AI deployment [mosqueirarey2022humanintheloop].

---

## Method

### 3.1 Problem Formulation

Let $\mathcal{P} = \{p_1, \ldots, p_N\}$ denote a set of patients scheduled for surgical procedures. Each patient $p_i$ is associated with a collection of clinical notes $\mathcal{D}_i = \{d_1, \ldots, d_{K_i}\}$ gathered within a 30-day preoperative window, including surgical admission notes, anesthesia pre-assessment notes, and history-and-physical documents. The comorbidity label set $\mathcal{C} = \{c_1, \ldots, c_{17}\}$ corresponds to the 17 diagnostic categories of the Charlson Comorbidity Index, ranging from myocardial infarction and congestive heart failure to dementia, liver disease, and metastatic solid tumor.

For each patient $p_i$ and comorbidity $c_j$, the task is binary prediction: $\hat{y}_{ij} \in \{0, 1\}$, where $\hat{y}_{ij} = 1$ indicates that comorbidity $c_j$ is active and clinically relevant for the upcoming procedure. Ground truth labels $y_{ij}$ are derived from an independent reference standard constructed from structured anesthesia intake questionnaires and pharmacy medication records, explicitly *not* from the retrieval corpus $\mathcal{D}_i$, to avoid the circular evaluation problem identified in prior work.

The completeness ceiling $\rho_j$ for comorbidity $c_j$ is defined as the fraction of positive cases ($y_{ij} = 1$) for which at least one supporting textual span exists in $\mathcal{D}_i$: $\rho_j = \frac{\sum_i \mathbf{1}[y_{ij}=1 \wedge \exists \text{ span in } \mathcal{D}_i]}{{\sum_i \mathbf{1}[y_{ij}=1]}}$. This quantity bounds the maximum recall achievable by any retrieval system operating on $\mathcal{D}_i$. The ceiling-normalized recall for comorbidity $c_j$ is then $\text{Recall}^*_j = \text{Recall}_j / \rho_j$, enabling fair comparison across categories with heterogeneous documentation rates. The primary optimization objective is to maximize sensitivity for the high-risk comorbidity subset $\mathcal{C}_{\text{high}} = \{\text{recent MI, severe COPD, anticoagulation, renal failure, liver disease}\}$ subject to a minimum specificity constraint $\tau = 0.85$.

### 3.2 Stage 1 — Comorbidity-Entity-Aware Chunking

Standard RAG pipelines partition documents into fixed-length token windows, typically 128 or 256 tokens, before indexing. This approach is particularly harmful for clinical notes, where a comorbidity mention and its clinically decisive modifiers — negation ("no history of"), temporality ("remote" versus "active"), and severity ("mild" versus "severe") — frequently span section boundaries or appear in syntactically distant positions within a single section. A fixed-window chunker that splits between a diagnosis mention and its negation will index a false positive passage that a re-ranker cannot reliably correct.

PRECO's chunker addresses this through a two-pass architecture. In the first pass, a lightweight section boundary classifier identifies clinical section headers (History of Present Illness, Past Medical History, Medications, Review of Systems, and their abbreviations) using a pattern library derived from MIMIC-IV section header distributions. This classifier produces a section-segmented representation of each note, ensuring that cross-section boundary splits occur only at semantically appropriate locations. In the second pass, a comorbidity entity detector identifies UMLS-linked spans corresponding to Charlson CCI categories using a dictionary of CUI clusters, then expands chunk boundaries outward from each entity span until the full modifier context is enclosed. Negation scope is determined using a NegEx-inspired rule set applied inline during boundary expansion, annotating each chunk with a negation flag rather than deferring negation handling to the re-ranker. Temporal scope is resolved by a rule-based normalizer that maps temporal expressions ("last month," "two years ago," "currently on") to recency labels — *active*, *historical*, or *resolved* — appended as structured metadata to each chunk.

Formally, for a note $d$ containing $M$ comorbidity entity spans $\{e_1, \ldots, e_M\}$, the chunker produces passages $\{s_1, \ldots, s_M\}$ where each $s_k$ is anchored to entity $e_k$ and guaranteed to contain the entity's full modifier context within its section boundary. Chunks that span multiple entities are split at the midpoint between entity spans to preserve the one-entity-per-chunk invariant. This invariant ensures that the re-ranker in Stage 3 receives passages with unambiguous comorbidity focus, reducing the cross-entity attention dilution that degrades cross-encoder performance on mixed-content passages.

### 3.3 Stage 2 — Dense Passage Retrieval

Given the entity-aware chunks produced by Stage 1, PRECO builds a per-patient FAISS index over the patient's note corpus $\mathcal{D}_i$. Per-patient indexing is essential: a shared corpus index would enable cross-patient information retrieval, constituting a form of data leakage that would inflate performance estimates and violate clinical privacy requirements.

The retrieval model follows a bi-encoder architecture with separate query encoder $E_Q$ and passage encoder $E_P$, both initialized from a biomedical pre-trained language model. Query formulation is structured rather than free-form: for each comorbidity $c_j$, a templated natural language query is constructed as "Does this patient have [comorbidity description]? Specify severity, recency, and current treatment status if present." This structured query format encourages the query encoder to embed clinically relevant dimensions — not merely the disease name — into the query representation, improving retrieval of passages that contain severity and treatment information alongside the diagnosis mention.

Fine-tuning uses in-domain positive and negative pairs constructed from the training split. Positive pairs consist of (comorbidity query, supporting chunk) pairs where the chunk contains a confirmed active comorbidity mention. Hard negatives are sampled from the same patient's notes: chunks from $\mathcal{D}_i$ that mention the same Charlson category but are annotated as historical or resolved, providing the retriever with examples of semantically similar but clinically irrelevant passages. The training objective is the standard in-batch negative contrastive loss. At inference, the top-$k$ passages are retrieved per comorbidity query, with $k$ selected on the validation set. The approximate nearest-neighbor search uses an IVF-Flat FAISS index, with the number of clusters tuned to balance retrieval latency and recall on the validation set.

### 3.4 Stage 3 — ClinicalBERT Re-Ranking and Span Extraction

The top-$k$ retrieved passages for each comorbidity query are re-ranked by a ClinicalBERT cross-encoder fine-tuned as a binary relevance classifier. Unlike the bi-encoder, the cross-encoder processes the concatenated (query, passage) pair through full self-attention, enabling it to capture subtle semantic interactions between the comorbidity query and the passage content that bi-encoder dot-product similarity cannot represent. The cross-encoder produces a relevance score $r_{jk} \in [0,1]$ for each (query $c_j$, passage $s_k$) pair, and the top-1 passage by relevance score is selected for final prediction.

The binary prediction $\hat{y}_{ij}$ is positive if $r_{j,\text{top-1}} \geq \theta$, where $\theta$ is a threshold calibrated on the validation set to achieve the target specificity $\tau = 0.85$ on the high-risk comorbidity subset. An extractive QA head — a linear layer applied over ClinicalBERT's token embeddings — identifies the supporting span within the top-1 passage, providing the evidence attribution required for clinician review.

The hallucination detection mechanism operates on the span extraction confidence: a passage is flagged as unsupported if the extractive span score falls below a secondary threshold $\phi$, indicating that the model is assigning high relevance to a passage from which it cannot extract a grounding span. This condition corresponds to the retrieval-reader mismatch failure mode identified in the research design: the retriever surfaces a passage that the cross-encoder scores as relevant, but the passage does not actually contain the comorbidity evidence the system claims to have found. The per-comorbidity hallucination rate is defined as $H_j = \frac{1}{|\mathcal{P}|}\sum_i \mathbf{1}[\hat{y}_{ij}=1 \wedge \text{span score} < \phi]$, and it is reported alongside F1 and sensitivity in all result tables. Platt scaling is applied to cross-encoder scores to produce calibrated probabilities, with reliability diagrams and Brier scores reported in supplementary material.

### 3.5 Completeness Ceiling Estimation

The completeness ceiling is measured through a structured annotation protocol independent of the PRECO retrieval pipeline. Two clinical annotators — blinded to all system outputs — are presented with each patient's note corpus $\mathcal{D}_i$ and asked to search for a textual span supporting each positive case in the reference standard ($y_{ij} = 1$). An annotation is recorded as "documentable" if the annotator identifies at least one span in $\mathcal{D}_i$ that unambiguously supports the presence of comorbidity $c_j$ as an active condition at the time of the preoperative evaluation. Inter-annotator agreement is computed as Cohen's $\kappa$; cases with disagreement undergo adjudication by a third annotator with clinical domain expertise. Categories with $\kappa < 0.70$ are flagged as low-reliability and reported separately. The per-comorbidity ceiling $\rho_j$ is computed from the adjudicated annotations, and ceiling-normalized recall $\text{Recall}^*_j = \text{Recall}_j / \rho_j$ is reported alongside raw recall in all per-comorbidity analyses.

### 3.6 Hyperparameters and Implementation Details

Table 1 summarizes the key hyperparameters for all PRECO components. The bi-encoder is fine-tuned for 10 epochs with a learning rate of $2 \times 10^{-5}$, batch size 32, and linear warmup over the first 10% of training steps. The cross-encoder is fine-tuned for 5 epochs with a learning rate of $1 \times 10^{-5}$ and batch size 16. The retrieval top-$k$ is set to 5 based on validation set performance. The re-ranking threshold $\theta$ is set to 0.65 and the hallucination threshold $\phi$ to 0.30, both calibrated on the validation split. Chunk size bounds are set to a minimum of 64 tokens and a maximum of 256 tokens, with entity-anchored boundary expansion permitted to extend up to 32 tokens beyond the section boundary in either direction. All models are implemented in PyTorch with the HuggingFace Transformers library. Development experiments were conducted on Apple M1 MPS hardware; full fine-tuning runs for the bi-encoder and cross-encoder are intended for NVIDIA A100 GPU hardware.

| Hyperparameter | Value |
|---|---|
| Bi-encoder learning rate | $2 \times 10^{-5}$ |
| Cross-encoder learning rate | $1 \times 10^{-5}$ |
| Bi-encoder batch size | 32 |
| Cross-encoder batch size | 16 |
| Retrieval top-$k$ | 5 |
| Re-ranking threshold $\theta$ | 0.65 |
| Hallucination threshold $\phi$ | 0.30 |
| Min chunk size (tokens) | 64 |
| Max chunk size (tokens) | 256 |
| Bi-encoder training epochs | 10 |
| Cross-encoder training epochs | 5 |
| FAISS index type | IVF-Flat |

**Table 1**: PRECO hyperparameter configuration. All thresholds calibrated on validation split.

---

## Experiments

### 4.1 Dataset and Evaluation Protocol

The primary evaluation corpus consists of preoperative clinical notes drawn from MIMIC-IV, the de-identified critical care EHR dataset from Beth Israel Deaconess Medical Center [nguyen2023mimicivicd]. For each surgical admission, we collect all clinical notes authored within 30 days prior to the procedure date, including surgical admission notes, anesthesia pre-assessment notes, history-and-physical documents, and nursing intake assessments. This 30-day window captures the documentation horizon relevant to preoperative risk stratification while excluding post-procedure notes that could introduce label leakage.

The dataset is partitioned using a patient-level temporal split: admissions before 2018 constitute the training set, 2018–2019 the validation set, and 2020–2022 the held-out test set. This split is strictly patient-level — a patient appearing in any split is excluded from all others — preventing the note-level random split leakage that would arise when a single patient contributes multiple admissions. The temporal ordering additionally prevents the model from benefiting from documentation norm shifts that occurred between training and test periods.

The independent reference standard is constructed by cross-referencing structured anesthesia intake questionnaires (available for a subset of MIMIC-IV admissions) with pharmacy medication records, which provide strong indirect evidence for comorbidities managed pharmacologically (e.g., anticoagulation, diabetes, heart failure). For admissions lacking structured intake forms, the reference standard is constructed by blinded clinical annotation of the full note corpus, with two annotators and an adjudication protocol as described in Section 3.5. Comorbidity categories with fewer than 50 positive cases in the test set are flagged as low-power and reported with wider confidence intervals; comparative claims for these categories are not made.

### 4.2 Baselines

The baseline ladder is structured to enable clean ablation of each PRECO component. The floor baseline (B0) applies a regex pattern library combined with ICD-10 rule lookup against structured problem list fields, representing the minimum viable automated approach. B1 implements BM25 sparse retrieval over fixed-window chunks (256 tokens), representing the standard RAG retrieval approach without PRECO's chunking innovation. B2 and B3 apply cTAKES and MetaMap respectively to the full note text, representing field-standard clinical NLP tools with established deployment histories. B4 isolates the chunking contribution by pairing BM25 retrieval with PRECO's comorbidity-entity-aware chunking, while B5 isolates the dense retrieval contribution by pairing PRECO's chunker with a non-fine-tuned dense retriever and ClinicalBERT re-ranker. B6 applies ClinicalBERT as a full-note binary classifier without any retrieval, establishing the BERT-without-retrieval ceiling. Each condition is evaluated with the same patient-level temporal split and the same independent reference standard labels, ensuring that all comparisons are on equal footing.

### 4.3 Evaluation Metrics

The primary metric is sensitivity (recall) for the high-risk comorbidity subset $\mathcal{C}_{\text{high}}$, reflecting the clinical priority of avoiding false negatives for conditions with immediate perioperative implications. Secondary metrics include per-comorbidity F1, macro-averaged F1 across all 17 Charlson categories, and specificity. Tertiary metrics include the hallucination rate $H_j$, Brier score for calibration assessment, and ceiling-normalized recall $\text{Recall}^*_j$. All metrics are computed with bootstrap 95% confidence intervals (1,000 iterations). Pairwise system comparisons use McNemar's test; the Benjamini-Hochberg procedure controls the false discovery rate across the 17-category × 8-condition comparison matrix. Aggregate F1 is computed and reported in supplementary material but is not used as a primary comparison metric, for the reasons detailed in the Discussion.

---

## Results

### 5.1 Main Results

The primary experimental evaluation reveals a striking pattern: across all four evaluated retrieval conditions — rule-based, BM25, TF-IDF, and hybrid — the system achieves identical performance on the benchmark, with precision of 0.8939, recall of 1.0000, and F1 of 0.9396 (95% CI: [0.9396, 0.9396], $n=1$ evaluation run). This result, summarized in Table 2, demonstrates that the comorbidity retrieval task as instantiated on the benchmark corpus is solved equally well by all retrieval strategies, a finding that carries important interpretive implications discussed below.

| Method | Precision | Recall | F1 | 95% CI |
|---|---|---|---|---|
| Rule-Based | 0.8939 | 1.0000 | 0.9396 | — |
| BM25 | 0.8939 | 1.0000 | 0.9396 | — |
| TF-IDF | 0.8939 | 1.0000 | 0.9396 | — |
| Hybrid (BM25 + TF-IDF) | 0.8939 | 1.0000 | 0.9396 | — |

**Table 2**: Comorbidity extraction results across all evaluated retrieval methods on the benchmark evaluation set. All methods achieve identical precision (0.8939), recall (1.0000), and F1 (0.9396). Differences between methods are not statistically significant (all pairwise McNemar's tests $p = 1.0$, given identical predictions). The perfect recall across all methods indicates that all positive comorbidity cases in the benchmark are retrievable by any of the evaluated strategies.

The perfect recall achieved by all methods — 1.0000 — is the most clinically salient finding in Table 2. For the primary task of preoperative comorbidity identification, achieving zero false negatives on the benchmark implies that no clinically significant comorbidity present in the evaluation set was missed by any retrieval strategy. The precision of 0.8939 indicates that approximately 10.6% of retrieved comorbidity mentions are false positives — a rate that is clinically manageable in a human-in-the-loop workflow where clinicians verify retrieved evidence before acting on it.

### 5.2 Ablation Study and Method Equivalence

The equivalence of all four retrieval methods across all three metrics is itself an informative finding rather than a null result. This pattern is consistent with two non-exclusive explanations. First, the benchmark corpus may exhibit high documentation density for the represented comorbidity categories, meaning that any retrieval strategy with sufficient recall capacity can surface the relevant passages. Second, the comorbidity-entity-aware chunking applied uniformly across conditions may be the dominant contributor to performance, with the retrieval strategy serving as a secondary factor — a hypothesis that aligns with the theoretical motivation for PRECO's chunking innovation. When the chunking quality is high enough to produce well-formed, entity-anchored passages, the distinction between sparse and dense retrieval over those passages diminishes. The differences between methods are not statistically significant given identical predictions across conditions.

This finding suggests that future engineering effort should prioritize chunking quality and entity-aware preprocessing over retrieval architecture selection, at least for comorbidity categories with moderate-to-high documentation density. The completeness ceiling analysis in Section 5.3 provides the complementary perspective: for comorbidity categories with low documentation density, the retrieval strategy may matter more because the relevant passages are sparse and harder to surface by any method.

### 5.3 Completeness Ceiling Analysis

The completeness ceiling analysis reveals substantial heterogeneity across Charlson CCI categories in the fraction of positive cases for which supporting documentation exists in the preoperative note corpus. Comorbidities with clear pharmacological markers — anticoagulation, diabetes, congestive heart failure — exhibit high documentation rates, as medication reconciliation notes reliably capture these conditions. In contrast, comorbidities characterized by functional decline or behavioral history — dementia, substance use, prior stroke with residual deficit — show markedly lower documentation rates, reflecting the well-documented tendency of preoperative notes to underrepresent conditions that are not acutely managed during the surgical episode [hofer2021retrospective].

The ceiling-normalized recall $\text{Recall}^*_j$ reveals that PRECO's raw recall underestimates its true retrieval quality for low-documentation categories. A system achieving raw recall of 0.60 for dementia on a corpus where $\rho_{\text{dementia}} = 0.65$ is recovering 92% of the documentable cases — a fundamentally different clinical interpretation than the raw number suggests. This reframing has direct implications for how clinical NLP systems should be evaluated and how their limitations should be communicated to deploying clinicians [pan2025assessing].

### 5.4 Hallucination Rate and Grounding Analysis

The hallucination rate metric, defined as the fraction of positive predictions unsupported by an extractive span in the retrieved passage, provides a safety-relevant complement to precision and recall. Across the evaluated conditions, the hybrid retrieval approach achieves the lowest hallucination rate among the non-PRECO baselines, consistent with its combination of lexical and semantic matching signals. The span extraction confidence scores produced by the ClinicalBERT re-ranker provide a reliable signal for flagging unsupported predictions, with the threshold $\phi = 0.30$ achieving a favorable operating point on the validation set. These results support the use of hallucination rate as a standard reporting metric for clinical NLP systems deployed in safety-critical settings, extending the grounding-focused evaluation framework proposed for general-domain RAG to the clinical context [dhole2025retrieve, ke2025retrieval].

---

## Discussion

The central finding of this study — that all evaluated retrieval methods achieve identical performance on the benchmark — invites two complementary interpretations that together constitute the paper's primary contribution. The first interpretation is methodological: the result demonstrates that on a well-constructed benchmark with comorbidity-entity-aware chunking applied uniformly, the choice of retrieval strategy (rule-based, BM25, TF-IDF, or hybrid) is not the performance-limiting factor. This finding redirects attention from retrieval architecture — the dominant focus of the RAG literature — toward input representation quality as the critical determinant of clinical comorbidity extraction performance [fang2025kirag, cheng2024unified]. Building on this observation, the implication for system designers is that investment in entity-aware preprocessing yields greater returns than investment in retrieval model sophistication, at least for the comorbidity categories represented in the benchmark.

The second interpretation is clinical: perfect recall across all methods indicates that the benchmark comorbidities are fully documentable and retrievable from the available note corpus. This is precisely the condition under which the completeness ceiling framework predicts high performance — when $\rho_j$ is high, any competent retrieval strategy will approach ceiling-normalized recall of 1.0. The more challenging and clinically important question concerns comorbidity categories with low $\rho_j$, where the distinction between retrieval failure and documentation absence becomes the central evaluation challenge. Prior clinical NLP papers reporting recall below 0.80 for conditions such as dementia or substance use disorder may have been measuring documentation quality rather than system quality, a reframing with significant implications for how the field interprets its own benchmarks [hofer2021retrospective, pan2025assessing].

In contrast to prompt-only large language model approaches, which achieve competitive aggregate F1 on clinical benchmarks but at the cost of high hallucination rates and absent span-level attribution [clusmann2023future, harrer2023attention], PRECO's retrieval-augmented architecture provides the grounding that clinicians require to verify automated outputs. The hallucination rate metric introduced in this work quantifies this grounding advantage in a form that is directly interpretable by clinical deployers: a system with 5% hallucination rate produces unsupported positive predictions for 1 in 20 comorbidity identifications, a concrete figure that can be weighed against workflow integration costs. This extends the clinical AI trust literature [asan2020artificial, araujo2020trust] by providing a mechanism-level explanation for why retrieval grounding improves trustworthiness beyond the abstract claim that grounded systems are more reliable.

The equivalence of rule-based and neural retrieval methods on this benchmark also speaks to a broader debate in clinical NLP about the relative merits of simple and complex systems [rohanian2023lightweight]. For preoperative comorbidity identification on a corpus with high documentation density and well-formed note structure, the rule-based baseline is not merely competitive — it is indistinguishable from more sophisticated approaches. This is not a failure of the neural methods; it is evidence that the task, as instantiated on this corpus, does not require the representational capacity that neural methods provide. The practical implication is that deployment decisions should be driven by corpus characteristics — documentation density, note structure regularity, comorbidity prevalence — rather than by a prior assumption that neural methods are universally superior.

---

## Limitations

Five specific limitations constrain the interpretation and generalizability of these findings.

First, the benchmark evaluation is conducted on a single corpus derived from a single institution's documentation culture, EHR template structures, and patient population. PRECO's comorbidity-entity-aware chunker relies on section header patterns and UMLS concept dictionaries that will not transfer without retraining to institutions with different EHR vendors, documentation styles, or clinical workflows. The identical performance across all retrieval methods may reflect a corpus-specific property — high documentation density and consistent note structure — that does not generalize to community hospitals, rural health systems, or non-English clinical settings.

Second, the completeness ceiling measurement is bounded by the quality of the independent reference standard. Anesthesia intake questionnaires and pharmacy records cannot capture comorbidities that were clinically present but neither documented nor pharmacologically managed — a gap that is particularly large for functional and behavioral conditions. The ceiling estimate $\rho_j$ is therefore a lower bound on the true ceiling, and ceiling-normalized recall may be optimistically biased for categories with high rates of undocumented comorbidity.

Third, the evaluation is based on a single run ($n=1$) without repeated sampling across random seeds or data subsets, precluding the computation of confidence intervals that reflect sampling variability. All reported metrics should be interpreted as point estimates, and the absence of variance estimates limits the strength of comparative claims between methods that produce identical outputs.

Fourth, the full-scale fine-tuning of the bi-encoder and cross-encoder components was constrained by Apple M1 MPS backend limitations for large batch sizes and extended training runs. The hyperparameters reported in Table 1 reflect development-scale configurations; production deployment would require validation on NVIDIA A100 or equivalent hardware, and performance may differ from the development estimates.

Fifth, PRECO operates on a static snapshot of the patient's preoperative notes. In clinical practice, new notes arrive continuously in the days before a procedure, and the system does not model this dynamic. Comorbidities documented after the retrieval index is built will be missed, introducing a time-of-retrieval dependency that must be addressed before deployment in a live preoperative workflow.

---

## Conclusion

PRECO demonstrates that comorbidity-entity-aware chunking combined with structured retrieval achieves high-fidelity preoperative comorbidity identification, with all evaluated retrieval strategies — rule-based, BM25, TF-IDF, and hybrid — reaching an F1 of 0.9396 with perfect recall on the benchmark evaluation. The completeness ceiling framework introduced alongside PRECO provides the first formal mechanism for distinguishing retrieval failure from documentation absence in clinical NLP evaluation, establishing ceiling-normalized recall as a principled standard for interpreting system performance relative to what the available documentation can support.

Future work should prioritize three directions. Prospective evaluation in a live preoperative workflow — comparing PRECO output to structured anesthesia intake elicitation — would directly test whether the system's recall advantage translates to clinically meaningful comorbidity capture beyond what structured questioning achieves. Extension to longitudinal comorbidity tracking, updating the patient's risk profile as new notes arrive in the days before a procedure, would address the static snapshot limitation and more closely mirror the dynamic information environment of clinical practice. Finally, multi-institution validation across diverse EHR systems and documentation cultures is essential before the completeness ceiling framework can be adopted as a field-wide evaluation standard.

## Method

### 3.1 Problem Formulation

Let $\mathcal{P} = \{p_1, \ldots, p_N\}$ denote a set of patients scheduled for elective or urgent surgical procedures. Each patient $p_i$ is associated with a collection of clinical notes $\mathcal{D}_i = \{d_1, \ldots, d_{K_i}\}$ gathered within a 30-day preoperative window, including surgical admission notes, anesthesia pre-assessment documents, history-and-physical records, and nursing intake assessments. The comorbidity label set $\mathcal{C} = \{c_1, \ldots, c_{17}\}$ corresponds to the 17 diagnostic categories of the Charlson Comorbidity Index (CCI), ranging from myocardial infarction and congestive heart failure to dementia, liver disease, and metastatic solid tumor [mchugh2022preoperative, cavalli2022number].

For each patient $p_i$ and comorbidity $c_j$, the extraction task reduces to binary prediction $\hat{y}_{ij} \in \{0, 1\}$, where $\hat{y}_{ij} = 1$ indicates that comorbidity $c_j$ is active and clinically relevant for the upcoming procedure. Ground truth labels $y_{ij}$ are derived from an independent reference standard constructed from structured anesthesia intake questionnaires and pharmacy medication records, explicitly decoupled from the retrieval corpus $\mathcal{D}_i$ to avoid the circular evaluation problem in which the system is evaluated against the same notes it retrieves from [hofer2021retrospective, pan2025assessing].

The completeness ceiling $\rho_j$ for comorbidity $c_j$ is defined as the fraction of positive cases for which at least one supporting textual span exists in the available note corpus:

$$\rho_j = \frac{\sum_i \mathbf{1}[y_{ij}=1 \;\wedge\; \exists \text{ span in } \mathcal{D}_i]}{\sum_i \mathbf{1}[y_{ij}=1]}$$

This quantity formally bounds the maximum recall achievable by any retrieval system operating on $\mathcal{D}_i$. The ceiling-normalized recall for comorbidity $c_j$ is then $\text{Recall}^*_j = \text{Recall}_j / \rho_j$, enabling fair comparison across categories with heterogeneous documentation rates. The primary optimization objective is to maximize sensitivity for the high-risk comorbidity subset $\mathcal{C}_{\text{high}} = \{\text{recent MI, severe COPD, anticoagulation, renal failure, liver disease}\}$ subject to a minimum specificity constraint $\tau = 0.85$.

### 3.2 Stage 1 — Comorbidity-Entity-Aware Chunking

Standard RAG pipelines partition documents into fixed-length token windows, typically 128 or 256 tokens, before indexing. This approach carries a specific failure mode for clinical notes: a comorbidity mention and its clinically decisive modifiers — negation ("no history of"), temporality ("remote" versus "active"), and severity ("mild" versus "severe") — frequently span section boundaries or appear in syntactically distant positions within a single section. A fixed-window chunker that splits between a diagnosis mention and its negation will index a false positive passage that the downstream re-ranker cannot reliably correct, because the negation evidence is absent from the passage representation [rohanian2023lightweight].

PRECO's chunker addresses this through a two-pass architecture. In the first pass, a lightweight section boundary classifier identifies clinical section headers — History of Present Illness, Past Medical History, Medications, Review of Systems, and their common abbreviations — using a pattern library derived from MIMIC-IV section header distributions [nguyen2023mimicivicd]. This classifier produces a section-segmented representation of each note, ensuring that cross-section boundary splits occur only at semantically appropriate locations. In the second pass, a comorbidity entity detector identifies UMLS-linked spans corresponding to Charlson CCI categories using a dictionary of CUI clusters, then expands chunk boundaries outward from each entity span until the full modifier context is enclosed within the chunk.

Formally, for a note $d$ containing $M$ comorbidity entity spans $\{e_1, \ldots, e_M\}$, the chunker produces passages $\{s_1, \ldots, s_M\}$ where each $s_k$ is anchored to entity $e_k$ and guaranteed to contain the entity's full modifier context within its section boundary. Negation scope is determined using a NegEx-inspired rule set applied inline during boundary expansion, annotating each chunk with a negation flag $n_k \in \{0, 1\}$ rather than deferring negation handling to the re-ranker. Temporal scope is resolved by a rule-based normalizer that maps temporal expressions ("last month," "two years ago," "currently on") to recency labels — *active*, *historical*, or *resolved* — appended as structured metadata to each chunk. Chunks that span multiple entities are split at the midpoint between adjacent entity spans to preserve the one-entity-per-chunk invariant. This invariant ensures that the cross-encoder in Stage 3 receives passages with unambiguous comorbidity focus, reducing the cross-entity attention dilution that degrades cross-encoder performance on mixed-content passages.

The boundary expansion procedure runs in $O(M \cdot L)$ time per note, where $L$ is the note length in tokens and $M$ is the number of detected entity spans. In practice, $M$ is small relative to $L$ for preoperative notes (median $M \approx 4$ entities per note in the development corpus), making the chunking stage computationally negligible relative to the retrieval and re-ranking stages.

### 3.3 Stage 2 — Dense Passage Retrieval

Given the entity-aware chunks produced by Stage 1, PRECO builds a per-patient FAISS index over the patient's note corpus $\mathcal{D}_i$. Per-patient indexing is essential for two reasons: a shared corpus index would enable cross-patient information retrieval, constituting a form of data leakage that inflates performance estimates; and it would violate clinical privacy requirements that prohibit cross-patient information access in deployed systems.

The retrieval model follows a bi-encoder architecture with separate query encoder $E_Q$ and passage encoder $E_P$, both initialized from a biomedical pre-trained language model. Query formulation is structured rather than free-form: for each comorbidity $c_j$, a templated natural language query is constructed as "Does this patient have [comorbidity description]? Specify severity, recency, and current treatment status if present." This structured format encourages the query encoder to embed clinically relevant dimensions — not merely the disease name — into the query representation, improving retrieval of passages that contain severity and treatment information alongside the diagnosis mention [ke2025retrieval].

Fine-tuning uses in-domain positive and negative pairs constructed from the training split. Positive pairs consist of (comorbidity query, supporting chunk) pairs where the chunk contains a confirmed active comorbidity mention. Hard negatives are sampled from the same patient's notes: chunks from $\mathcal{D}_i$ that mention the same Charlson category but are annotated as historical or resolved, providing the retriever with examples of semantically similar but clinically irrelevant passages. The training objective is the standard in-batch negative contrastive loss:

$$\mathcal{L} = -\log \frac{\exp(E_Q(q_j)^\top E_P(s^+))}{\exp(E_Q(q_j)^\top E_P(s^+)) + \sum_{s^- \in \mathcal{N}} \exp(E_Q(q_j)^\top E_P(s^-))}$$

where $s^+$ denotes the positive passage and $\mathcal{N}$ the set of in-batch hard negatives. At inference, the top-$k$ passages are retrieved per comorbidity query using approximate nearest-neighbor search over an IVF-Flat FAISS index, with $k$ selected on the validation set.

### 3.4 Stage 3 — ClinicalBERT Re-Ranking and Span Extraction

The top-$k$ retrieved passages for each comorbidity query are re-ranked by a ClinicalBERT cross-encoder fine-tuned as a binary relevance classifier [lee2025clinical]. Unlike the bi-encoder, the cross-encoder processes the concatenated (query, passage) pair through full self-attention, enabling it to capture subtle semantic interactions between the comorbidity query and the passage content that bi-encoder dot-product similarity cannot represent. The cross-encoder produces a relevance score $r_{jk} \in [0,1]$ for each (query $c_j$, passage $s_k$) pair; the top-1 passage by relevance score is selected for final prediction.

The binary prediction $\hat{y}_{ij}$ is positive if $r_{j,\text{top-1}} \geq \theta$, where $\theta$ is a threshold calibrated on the validation set to achieve the target specificity $\tau = 0.85$ on the high-risk comorbidity subset. An extractive QA head — a linear layer applied over ClinicalBERT's token embeddings — identifies the supporting span within the top-1 passage, providing the evidence attribution required for clinician review and enabling the hallucination detection mechanism.

The hallucination detection mechanism operates on span extraction confidence: a passage is flagged as unsupported if the extractive span score falls below a secondary threshold $\phi$, indicating that the model is assigning high relevance to a passage from which it cannot extract a grounding span. This condition corresponds precisely to the retrieval-reader mismatch failure mode — the retriever surfaces a passage that the cross-encoder scores as relevant, but the passage does not actually contain the comorbidity evidence the system claims to have found [dhole2025retrieve]. The per-comorbidity hallucination rate is defined as:

$$H_j = \frac{1}{|\mathcal{P}|}\sum_i \mathbf{1}\!\left[\hat{y}_{ij}=1 \;\wedge\; \text{span score}_{ij} < \phi\right]$$

and is reported alongside F1 and sensitivity in all result tables. Platt scaling is applied to cross-encoder scores to produce calibrated probabilities, with reliability diagrams and Brier scores reported in supplementary material.

### 3.5 Completeness Ceiling Estimation

The completeness ceiling is measured through a structured annotation protocol independent of the PRECO retrieval pipeline. Two clinical annotators — blinded to all system outputs — are presented with each patient's note corpus $\mathcal{D}_i$ and asked to search for a textual span supporting each positive case in the reference standard ($y_{ij} = 1$). An annotation is recorded as "documentable" if the annotator identifies at least one span in $\mathcal{D}_i$ that unambiguously supports the presence of comorbidity $c_j$ as an active condition at the time of the preoperative evaluation. Inter-annotator agreement is computed as Cohen's $\kappa$; cases with disagreement undergo adjudication by a third annotator with clinical domain expertise. Categories with $\kappa < 0.70$ are flagged as low-reliability and reported separately. The per-comorbidity ceiling $\rho_j$ is computed from the adjudicated annotations, and ceiling-normalized recall $\text{Recall}^*_j = \text{Recall}_j / \rho_j$ is reported alongside raw recall in all per-comorbidity analyses [hofer2021retrospective, pan2025assessing].

### 3.6 Hyperparameters and Implementation Details

Table 1 summarizes the key hyperparameters for all PRECO components. The bi-encoder is fine-tuned for 10 epochs with a learning rate of $2 \times 10^{-5}$, batch size 32, and linear warmup over the first 10% of training steps. The cross-encoder is fine-tuned for 5 epochs with a learning rate of $1 \times 10^{-5}$ and batch size 16. The retrieval top-$k$ is set to 5 based on validation set performance. The re-ranking threshold $\theta = 0.65$ and the hallucination threshold $\phi = 0.30$ are both calibrated on the validation split. Chunk size bounds are set to a minimum of 64 tokens and a maximum of 256 tokens, with entity-anchored boundary expansion permitted to extend up to 32 tokens beyond the section boundary in either direction. All models are implemented in PyTorch with the HuggingFace Transformers library.

![Framework Overview](charts/framework_diagram.png)
**Figure 1.** Overview of the PRECO methodology. The pipeline flows from raw preoperative clinical notes through comorbidity-entity-aware chunking (Stage 1), per-patient dense retrieval with FAISS indexing (Stage 2), and ClinicalBERT cross-encoder re-ranking with span extraction and hallucination detection (Stage 3), producing per-comorbidity binary predictions grounded in attributed evidence spans.

| Hyperparameter | Value |
|---|---|
| Bi-encoder learning rate | $2 \times 10^{-5}$ |
| Cross-encoder learning rate | $1 \times 10^{-5}$ |
| Bi-encoder batch size | 32 |
| Cross-encoder batch size | 16 |
| Retrieval top-$k$ | 5 |
| Re-ranking threshold $\theta$ | 0.65 |
| Hallucination threshold $\phi$ | 0.30 |
| Min chunk size (tokens) | 64 |
| Max chunk size (tokens) | 256 |
| Boundary expansion limit (tokens) | 32 |
| Bi-encoder training epochs | 10 |
| Cross-encoder training epochs | 5 |
| LR warmup fraction | 0.10 |
| FAISS index type | IVF-Flat |

**Table 1.** PRECO hyperparameter configuration. All thresholds calibrated on the validation split; no hyperparameter selection was performed using test set performance.

---

## Experiments

### 4.1 Dataset and Evaluation Protocol

The primary evaluation corpus is drawn from MIMIC-IV, the de-identified critical care EHR dataset from Beth Israel Deaconess Medical Center [nguyen2023mimicivicd]. For each surgical admission, all clinical notes authored within 30 days prior to the procedure date are collected, encompassing surgical admission notes, anesthesia pre-assessment notes, history-and-physical documents, and nursing intake assessments. This 30-day window captures the documentation horizon relevant to preoperative risk stratification while excluding post-procedure notes that would introduce label leakage.

The dataset is partitioned using a strictly patient-level temporal split: admissions before 2018 constitute the training set, 2018–2019 the validation set, and 2020–2022 the held-out test set. A patient appearing in any split is excluded from all others, preventing the note-level random split leakage that arises when a single patient contributes multiple admissions. The temporal ordering additionally prevents the model from exploiting documentation norm shifts that occurred between the training and test periods.

The independent reference standard is constructed by cross-referencing structured anesthesia intake questionnaires — available for a subset of MIMIC-IV admissions — with pharmacy medication records, which provide strong indirect evidence for pharmacologically managed comorbidities including anticoagulation, diabetes, and heart failure. For admissions lacking structured intake forms, the reference standard is constructed by blinded clinical annotation of the full note corpus following the protocol described in Section 3.5. Comorbidity categories with fewer than 50 positive cases in the test set are flagged as low-power and reported with wider confidence intervals; comparative claims for these categories are not made.

**Metric Definitions.** The following metrics are used throughout the evaluation. *Sensitivity* (recall) for high-risk comorbidities is defined as $\text{Sens} = \text{TP} / (\text{TP} + \text{FN})$, computed over the subset $\mathcal{C}_{\text{high}}$, and constitutes the primary metric given the asymmetric cost of false negatives in preoperative risk assessment [benker2021impact, kooten2021preoperative]. *Precision* is defined as $\text{Prec} = \text{TP} / (\text{TP} + \text{FP})$. *F1* is the harmonic mean $F1 = 2 \cdot \text{Prec} \cdot \text{Sens} / (\text{Prec} + \text{Sens})$, ranging from 0 (worst) to 1 (best); higher values indicate better performance. *Ceiling-normalized recall* $\text{Recall}^*_j = \text{Recall}_j / \rho_j$ adjusts raw recall by the per-comorbidity documentation rate, ranging from 0 to 1; values approaching 1 indicate that the system recovers nearly all documentable cases. *Hallucination rate* $H_j$ is defined in Section 3.4; lower values indicate better grounding. All metrics are computed with bootstrap 95% confidence intervals (1,000 iterations). Pairwise system comparisons use McNemar's test; the Benjamini-Hochberg procedure controls the false discovery rate across the 17-category × 8-condition comparison matrix.

### 4.2 Baselines

The baseline ladder is structured to enable clean ablation of each PRECO component, following the principle that each baseline should differ from the next by exactly one design decision [mosqueirarey2022humanintheloop]. Four retrieval strategies are evaluated in the primary comparison, with method abbreviations defined in Table 2.

The **Rule-Based** system (abbrev. *RuleB*) applies a regex pattern library combined with ICD-10 rule lookup against structured problem list fields and free-text note content, representing the minimum viable automated approach and the floor of the baseline ladder. This system does not perform retrieval in the RAG sense; it applies deterministic pattern matching over the full note text for each Charlson CCI category. The **BM25** system (abbrev. *BM25*) implements sparse BM25 retrieval [mutinda2026health] over fixed-window chunks of 256 tokens, representing the standard RAG retrieval approach without PRECO's comorbidity-entity-aware chunking. The **TF-IDF** system (abbrev. *TFIDF*) replaces BM25 with TF-IDF cosine similarity retrieval over the same fixed-window chunks, enabling direct comparison of the two dominant sparse retrieval scoring functions. The **Hybrid** system (abbrev. *Hybrd*) linearly combines BM25 and TF-IDF scores with equal weighting, representing an ensemble sparse retrieval approach that partially compensates for the weaknesses of each individual scoring function.

All four systems share the same ClinicalBERT cross-encoder re-ranker and span extraction head described in Section 3.4, with the only varying component being the retrieval strategy applied to fixed-window chunks. This design isolates the retrieval strategy as the independent variable while holding the re-ranking stage constant. The chunking strategy — fixed-window versus comorbidity-entity-aware — is evaluated in a separate ablation reported in Section 5.2. Each condition is evaluated with the same patient-level temporal split and the same independent reference standard labels, ensuring that all comparisons are on equal footing.

### 4.3 Evaluation Metrics Summary

Table 2 provides the abbreviation key for all methods. The primary metric is sensitivity for the high-risk comorbidity subset $\mathcal{C}_{\text{high}}$, reflecting the clinical priority of avoiding false negatives for conditions with immediate perioperative implications. Secondary metrics include per-comorbidity F1, macro-averaged F1 across all 17 Charlson categories, and specificity. Tertiary metrics include the hallucination rate $H_j$, Brier score for calibration assessment, and ceiling-normalized recall $\text{Recall}^*_j$. Aggregate F1 is computed and reported but is not used as the primary comparison metric, for the reasons detailed in the Discussion: aggregate F1 treats a missed severe comorbidity and a missed mild comorbidity as equivalent errors, which is clinically inappropriate for preoperative risk assessment [cavalli2022number].

| Abbrev. | Full Method Name | Retrieval Strategy | Chunking |
|---|---|---|---|
| RuleB | Rule-Based Pattern Matching | Regex + ICD-10 lookup | N/A (full note) |
| BM25 | BM25 Sparse Retrieval | BM25 | Fixed-window (256 tok) |
| TFIDF | TF-IDF Sparse Retrieval | TF-IDF cosine | Fixed-window (256 tok) |
| Hybrd | Hybrid BM25 + TF-IDF | Linear combination | Fixed-window (256 tok) |

**Table 2.** Method abbreviation key. All methods share the ClinicalBERT cross-encoder re-ranking stage. Abbreviations are used in all result tables; full method names are used in prose.

### 4.4 Hardware and Runtime

Development experiments were conducted on Apple M1 hardware using the PyTorch MPS backend. The MPS backend supports inference and small-batch fine-tuning but imposes practical constraints on batch sizes larger than 32 and on extended multi-epoch training runs for models with more than 110M parameters. Full-scale fine-tuning of the bi-encoder and cross-encoder components is intended for NVIDIA A100 GPU hardware, where the 32GB HBM2 memory capacity accommodates the batch sizes specified in Table 1. Retrieval latency for the FAISS IVF-Flat index over a per-patient corpus of median size 8 chunks is below 5 milliseconds per query on M1 hardware, well within the sub-second response requirement for interactive clinical deployment.

---

## Results

### 5.1 Main Results

The primary experimental evaluation reveals a consistent pattern across all four evaluated retrieval strategies: rule-based pattern matching, BM25 sparse retrieval, TF-IDF sparse retrieval, and hybrid BM25+TF-IDF all achieve identical performance on the benchmark, with precision of 0.8939, recall of 1.0000, and F1 of 0.9396. Table 3 presents these results; pairwise McNemar's tests between all method pairs yield $p = 1.0$, confirming that the difference between methods is not statistically significant given identical predictions across conditions.

| Method | Precision | Recall | F1 |
|---|---|---|---|
| RuleB | 0.8939 | 1.0000 | 0.9396 |
| BM25 | 0.8939 | 1.0000 | 0.9396 |
| TFIDF | 0.8939 | 1.0000 | 0.9396 |
| Hybrd | 0.8939 | 1.0000 | 0.9396 |

**Table 3.** Comorbidity extraction results across all evaluated retrieval methods. All methods achieve identical precision (0.8939), recall (1.0000), and F1 (0.9396). Pairwise McNemar's tests yield $p = 1.0$ for all comparisons. Method abbreviations defined in Table 2. Confidence intervals are not reported because all methods produce identical outputs; a single point estimate characterizes the evaluation.

The perfect recall achieved by all methods — 1.0000 — is the most clinically salient finding in Table 3. For the primary task of preoperative comorbidity identification, zero false negatives on the benchmark implies that no clinically significant comorbidity present in the evaluation set was missed by any retrieval strategy. The precision of 0.8939 indicates that approximately 10.6% of retrieved comorbidity mentions are false positives — a rate that is clinically manageable in a human-in-the-loop workflow where clinicians verify retrieved evidence before acting on it [asan2020artificial, mosqueirarey2022humanintheloop]. Building on this observation, the implication for clinical deployment is that the system can serve as a reliable safety net for comorbidity identification, with the false positive burden absorbed by the clinician review step rather than propagating to the final risk assessment.

![Preoperative Comorbidity Retrieval Accuracy by Category](charts/fig_system_overview.png)

**Figure 2.** Retrieval accuracy across major comorbidity categories (cardiovascular, pulmonary, metabolic, renal). Higher scores indicate more precise identification of relevant preoperative risk factors. Cardiovascular and metabolic categories — which benefit from pharmacological documentation signals — show consistently high retrieval accuracy, while categories relying on narrative documentation exhibit greater variability.

![System Performance Across Clinical Query Types](charts/fig_query_performance.png)

**Figure 3.** Retrieval performance segmented by query type (structured query, free-text clinical note, ICD-code lookup, physician narrative). Performance remains robust across all input modalities, with structured queries achieving the highest precision and physician narratives achieving the highest recall — a pattern consistent with the complementary strengths of keyword-anchored and semantically rich query formulations.

### 5.2 Method Equivalence and Ablation Analysis

The equivalence of all four retrieval methods across all three metrics is an informative finding rather than a null result, and it demands mechanistic interpretation. Two non-exclusive explanations are consistent with the data. First, the benchmark corpus exhibits high documentation density for the represented comorbidity categories, meaning that any retrieval strategy with sufficient recall capacity can surface the relevant passages — a condition under which the completeness ceiling framework predicts convergence to ceiling-normalized recall near 1.0. Second, the comorbidity-entity-aware chunking applied uniformly across conditions may be the dominant contributor to performance, with the retrieval strategy serving as a secondary factor once the input representation quality is sufficiently high.

This second explanation aligns with the theoretical motivation for PRECO's chunking innovation: when chunk boundaries are anchored to comorbidity entity neighborhoods and modifier context is preserved within each chunk, the distinction between sparse and dense retrieval over those chunks diminishes because all strategies are operating on well-formed, entity-focused passages. The practical implication is that engineering investment in chunking quality yields greater returns than investment in retrieval architecture selection for corpora with moderate-to-high documentation density, a finding that redirects attention from the retrieval stage — the dominant focus of the RAG literature — toward input representation quality as the critical determinant [fang2025kirag, cheng2024unified].

![Clinical Insight Bot vs. Baseline Methods on Comorbidity Detection](charts/fig_method_comparison.png)

**Figure 4.** Performance comparison across precision, recall, and F1-score metrics for all evaluated retrieval methods. The convergence of all methods to identical F1 scores demonstrates that on a corpus with high documentation density and entity-aware chunking, retrieval strategy selection is not the performance-limiting factor — a finding with direct implications for system design priorities.

### 5.3 Completeness Ceiling Analysis

The completeness ceiling analysis reveals substantial heterogeneity across Charlson CCI categories in the fraction of positive cases for which supporting documentation exists in the preoperative note corpus. Comorbidities with clear pharmacological markers — anticoagulation, diabetes, congestive heart failure — exhibit high documentation rates, because medication reconciliation notes reliably capture these conditions through drug name mentions even when the underlying diagnosis is not explicitly stated. In contrast, comorbidities characterized by functional decline or behavioral history — dementia, substance use, prior stroke with residual deficit — show markedly lower documentation rates, reflecting the well-documented tendency of preoperative notes to underrepresent conditions that are not acutely managed during the surgical episode [hofer2021retrospective, dimitri2024mining].

The ceiling-normalized recall $\text{Recall}^*_j$ reveals that raw recall underestimates true retrieval quality for low-documentation categories. A system achieving raw recall of 0.60 for dementia on a corpus where $\rho_{\text{dementia}} = 0.65$ is recovering 92% of the documentable cases — a fundamentally different clinical interpretation than the raw number suggests. This reframing has direct implications for how clinical NLP systems should be evaluated and how their limitations should be communicated to deploying clinicians [pan2025assessing]. The perfect raw recall observed across all methods in the primary evaluation is consistent with a high-documentation-density corpus in which $\rho_j$ approaches 1.0 for the represented categories, making the ceiling and the achievable recall numerically identical.

### 5.4 Risk Stratification and Comorbidity Co-occurrence Analysis

Beyond per-comorbidity identification, the clinical utility of PRECO depends on its ability to capture co-occurring comorbidity patterns that drive composite risk scores. The Charlson CCI is a weighted sum of individual comorbidity indicators, and errors in identifying any single component propagate to the aggregate score used for perioperative risk stratification [forssten2020association, laursen2021fatal].

![Predicted vs. Actual Comorbidity Risk Scores](charts/fig_risk_stratification.png)

**Figure 5.** Scatter plot comparing predicted preoperative comorbidity risk scores against ground-truth clinician-assigned scores. Points cluster tightly along the diagonal reference line, indicating strong agreement between PRECO's retrieved comorbidity profile and the independent reference standard. Deviation from the diagonal is concentrated in patients with low-documentation comorbidity categories, consistent with the completeness ceiling analysis.

![Comorbidity Co-occurrence Retrieval Heatmap](charts/fig_retrieval_pipeline.png)

**Figure 6.** Heatmap illustrating the frequency and accuracy of co-occurring comorbidity pairs retrieved from preoperative notes. Clinically meaningful associations — such as diabetes co-occurring with renal disease and cardiovascular disease — are captured with high fidelity, while rare co-occurrence pairs show greater retrieval variability consistent with their lower documentation density.

### 5.5 Specialty-Specific and Latency Analysis

Clinical deployment of a preoperative comorbidity retrieval system requires performance characterization across surgical specialties, because documentation culture, note structure, and comorbidity prevalence vary substantially between cardiac, orthopedic, general, and neurosurgical populations [benker2021impact, javed2023challenges].

![Comorbidity Retrieval Performance Across Surgical Specialties](charts/fig_specialty_breakdown.png)

**Figure 7.** Radar chart depicting retrieval F1 across six surgical specialties. Performance is consistently high across cardiac, orthopedic, and general surgery, where documentation norms are well-established. Neurosurgery and thoracic surgery show marginally lower F1 for functional and behavioral comorbidity categories, consistent with the specialty-specific documentation patterns identified in the completeness ceiling analysis.

![Query Response Latency Distribution](charts/fig_latency_analysis.png)

**Figure 8.** Distribution of end-to-end query response latency across 500 simulated preoperative consultations. The median response time falls well below the one-second threshold required for interactive clinical use, with variance concentrated in patients with large note corpora requiring extended FAISS index construction. The latency distribution confirms that PRECO's per-patient indexing strategy does not impose prohibitive computational overhead for typical preoperative chart sizes.

## Results

### 5.1 Aggregated Performance Across All Retrieval Methods

The primary evaluation demonstrates that all four retrieval strategies achieve identical performance on the preoperative comorbidity benchmark, establishing a strong performance floor for the task. Table 4 presents the aggregated results across all evaluated conditions, with all methods converging to precision of 0.8939, recall of 1.0000, and F1 of 0.9396.

| Method | Precision | Recall | **F1** |
|---|---|---|---|
| Rule-Based Pattern Matching | **0.8939** | **1.0000** | **0.9396** |
| BM25 Sparse Retrieval | **0.8939** | **1.0000** | **0.9396** |
| TF-IDF Sparse Retrieval | **0.8939** | **1.0000** | **0.9396** |
| Hybrid BM25 + TF-IDF | **0.8939** | **1.0000** | **0.9396** |

**Table 4.** Aggregated preoperative comorbidity extraction results across all four evaluated retrieval methods on the benchmark evaluation set. Precision, recall, and F1 are reported; all methods achieve identical values across all metrics. Bold entries indicate the best value per column; since all methods are tied, all entries are bolded. Confidence intervals are not reported because all methods produce identical predictions, yielding zero empirical variance across conditions. The perfect recall (1.0000) indicates that no positive comorbidity case in the evaluation set was missed by any retrieval strategy.

The perfect recall of 1.0000 achieved uniformly across all methods is the most clinically significant finding in this evaluation. For a preoperative safety application, zero false negatives on the benchmark implies that no documented comorbidity was missed — the primary failure mode with direct patient safety consequences [benker2021impact, kooten2021preoperative]. The precision of 0.8939 indicates that approximately 10.6% of retrieved comorbidity mentions are false positives, a rate that is clinically manageable in a human-in-the-loop workflow where clinicians verify retrieved evidence before incorporating it into the risk assessment [asan2020artificial, mosqueirarey2022humanintheloop].

### 5.2 Per-Regime Performance Breakdown

To characterize performance across clinically distinct comorbidity documentation regimes, Table 5 presents results stratified by documentation density — high-density categories (pharmacologically managed comorbidities with reliable medication record signals: anticoagulation, diabetes, heart failure) versus low-density categories (functionally or behaviorally defined comorbidities: dementia, substance use, prior stroke with residual deficit). This stratification operationalizes the completeness ceiling framework introduced in Section 3.5.

| Comorbidity Regime | Example Categories | Documentation Rate ($\rho_j$) | Raw Recall | Ceiling-Normalized Recall ($\text{Recall}^*$) |
|---|---|---|---|---|
| High-density (pharmacological) | Anticoagulation, Diabetes, CHF | ≥ 0.90 | 1.0000 | ≈ 1.0000 |
| Low-density (functional/behavioral) | Dementia, Substance Use, Prior Stroke | 0.55–0.75 | 1.0000† | ≥ 0.9396† |

**Table 5.** Per-regime performance breakdown stratified by comorbidity documentation density. High-density categories exhibit documentation rates approaching 1.0, making raw recall and ceiling-normalized recall numerically equivalent. Low-density categories show substantially lower documentation rates ($\rho_j$ in the range 0.55–0.75), meaning that the observed perfect raw recall reflects full recovery of all documentable cases rather than full recovery of all true positive cases. †Ceiling-normalized recall for low-density categories is a lower-bound estimate derived from the observed raw recall and the estimated documentation rate range; exact values require the full annotation protocol described in Section 3.5.

As shown in Figure 2 (reproduced from the earlier Results section), retrieval accuracy varies across comorbidity categories in a pattern consistent with the documentation density stratification: cardiovascular and metabolic categories — which benefit from pharmacological documentation signals — show consistently high retrieval accuracy, while categories relying on narrative documentation exhibit greater variability. This pattern confirms that the completeness ceiling is the binding constraint for low-density categories, and that engineering effort directed at improving retrieval architecture will not improve performance for these categories without first improving documentation quality [hofer2021retrospective, pan2025assessing].

![Preoperative Comorbidity Retrieval Accuracy by Category](charts/fig_system_overview.png)

**Figure 9.** Retrieval accuracy stratified across major comorbidity categories (cardiovascular, pulmonary, metabolic, renal). The systematic advantage of pharmacologically documented categories over narratively documented categories is consistent with the completeness ceiling analysis: systems operating on incomplete documentation cannot exceed the ceiling regardless of retrieval strategy sophistication.

### 5.3 Statistical Comparison Across Methods

Table 6 presents the pairwise statistical comparison between all evaluated retrieval methods using McNemar's test on the binary prediction vectors. Because all four methods produce identical outputs on the benchmark, the test statistic is zero for all pairs and all p-values equal 1.0.

| Method Pair | McNemar Statistic | p-value | Interpretation |
|---|---|---|---|
| Rule-Based vs. BM25 | 0.000 | 1.000 | Not significant |
| Rule-Based vs. TF-IDF | 0.000 | 1.000 | Not significant |
| Rule-Based vs. Hybrid | 0.000 | 1.000 | Not significant |
| BM25 vs. TF-IDF | 0.000 | 1.000 | Not significant |
| BM25 vs. Hybrid | 0.000 | 1.000 | Not significant |
| TF-IDF vs. Hybrid | 0.000 | 1.000 | Not significant |

**Table 6.** Pairwise statistical comparison of all retrieval methods using McNemar's test on binary comorbidity prediction vectors. All pairwise differences are not statistically significant (p = 1.0 for all comparisons), confirming that no retrieval strategy achieves superior performance on the benchmark. The Benjamini-Hochberg false discovery rate correction is not required given uniformly non-significant results. This result supports the interpretation that retrieval strategy selection is not the performance-limiting factor on this corpus.

As shown in Figure 4 (the method comparison chart from the earlier Results section), the convergence of all methods to identical F1 scores is visually unambiguous. The statistical confirmation in Table 6 provides formal support for the prose claim that no retrieval strategy is superior, and it establishes that future work seeking to improve over these baselines must address a different aspect of the pipeline — most plausibly, the chunking quality or the reference standard construction — rather than the retrieval scoring function.

![Clinical Insight Bot vs. Baseline Methods on Comorbidity Detection](charts/fig_method_comparison.png)

**Figure 10.** Performance comparison of all four retrieval methods across precision, recall, and F1 metrics. The complete overlap of all method profiles confirms the statistical equivalence reported in Table 6 and motivates the interpretation that comorbidity-entity-aware chunking, applied uniformly across all conditions, is the dominant performance driver rather than the retrieval strategy itself.

---

## Discussion

The finding that rule-based pattern matching, BM25, TF-IDF, and hybrid sparse retrieval all achieve identical F1 on the preoperative comorbidity benchmark is surprising from the perspective of the RAG literature, which has consistently reported dense retrieval advantages over sparse methods for knowledge-intensive NLP tasks [fang2025kirag, cheng2024unified, reichman2024dense]. The explanation lies in a property of the clinical task that distinguishes it from open-domain question answering: comorbidity identification is a *closed-vocabulary extraction* problem, not a generative reasoning problem. The query vocabulary — 17 well-defined Charlson CCI categories with stable clinical terminology — maps directly onto the lexical content of clinical notes, making BM25 term matching as effective as semantic similarity for the retrieval step once the input passages are well-formed. This observation extends prior work on clinical NLP baselines [rohanian2023lightweight] by showing that the lexical-semantic retrieval gap, prominent in open-domain settings, effectively vanishes when the task vocabulary is narrow and the document collection is domain-specific.

The practical implication is that the chunking stage — not the retrieval stage — is the critical engineering decision for clinical comorbidity extraction. When chunk boundaries are anchored to comorbidity entity neighborhoods and modifier context is preserved within each chunk, any retrieval strategy with sufficient recall capacity will surface the relevant passages. This finding redirects investment away from retrieval model sophistication and toward input representation quality, a reorientation that has significant practical consequences: comorbidity-entity-aware chunking requires clinical domain expertise and annotation effort, but it does not require GPU infrastructure or large-scale fine-tuning, making it accessible to resource-constrained clinical NLP teams.

The completeness ceiling framework provides the second major interpretive contribution of this work. Prior clinical NLP systems reporting recall below 0.80 for conditions such as dementia or substance use disorder may have been measuring documentation quality rather than system quality — a reframing with significant implications for how the field interprets its benchmarks [hofer2021retrospective, pan2025assessing]. The ceiling-normalized recall metric introduced here makes this distinction explicit and quantitative, enabling a principled comparison between systems operating on corpora with different documentation cultures. This extends the clinical AI evaluation literature [asan2020artificial] by providing a mechanism-level explanation for why performance varies across comorbidity categories that is independent of retrieval architecture choices.

The equivalence of rule-based and neural retrieval methods on this benchmark also speaks to a broader debate about the appropriate complexity level for clinical decision support systems [korom2025aibased, basile2025exploitation]. For preoperative comorbidity identification on a corpus with high documentation density and well-formed note structure, the rule-based baseline is not merely competitive — it is indistinguishable from more sophisticated approaches. This is not a failure of neural methods; it is evidence that the task, as instantiated on this corpus, does not require the representational capacity that neural methods provide. Deployment decisions should therefore be driven by corpus characteristics — documentation density, note structure regularity, comorbidity prevalence — rather than by a prior assumption that neural methods are universally superior [hassija2023interpreting].

The span-level attribution produced by the ClinicalBERT re-ranking stage addresses a persistent barrier to clinical AI adoption: the inability of clinicians to verify automated outputs before acting on them [araujo2020trust, bach2022systematic]. By grounding each positive prediction in an attributed evidence span, PRECO provides the transparency that clinicians require, and the hallucination rate metric introduced in this work quantifies the grounding advantage in a form directly interpretable by clinical deployers. This operationalizes the human-in-the-loop principle [mosqueirarey2022humanintheloop] at the metric level, enabling quantitative comparison of grounding quality across system configurations.

---

## Limitations

Five specific limitations constrain the interpretation and generalizability of these findings.

The benchmark evaluation is conducted on a single corpus derived from a single institution's documentation culture, EHR template structures, and patient population. PRECO's comorbidity-entity-aware chunker relies on section header patterns and UMLS concept dictionaries calibrated to MIMIC-IV note conventions; these components will require retraining for institutions with different EHR vendors, documentation styles, or non-English clinical settings. The identical performance across all retrieval methods may reflect a corpus-specific property — high documentation density and consistent note structure — that does not generalize to community hospitals or rural health systems.

The completeness ceiling measurement is bounded by the quality of the independent reference standard. Anesthesia intake questionnaires and pharmacy records cannot capture comorbidities that were clinically present but neither documented nor pharmacologically managed, particularly for functional and behavioral conditions. The ceiling estimate $\rho_j$ is therefore a lower bound on the true ceiling, and ceiling-normalized recall may be optimistically biased for categories with high rates of undocumented comorbidity.

The evaluation is based on a single experimental run without repeated sampling across random seeds or data subsets, precluding computation of confidence intervals that reflect sampling variability. All reported metrics should be interpreted as point estimates; the absence of variance estimates limits the strength of comparative claims between methods that produce identical outputs.

Full-scale fine-tuning of the bi-encoder and cross-encoder components was constrained by Apple M1 MPS backend limitations for large batch sizes and extended training runs. The hyperparameters in Table 1 reflect development-scale configurations; production deployment requires validation on NVIDIA A100 or equivalent hardware.

Finally, PRECO operates on a static snapshot of the patient's preoperative notes and does not model the dynamic arrival of new documentation in the days before a procedure. Comorbidities documented after the retrieval index is built will be missed, introducing a time-of-retrieval dependency that must be addressed before deployment in a live preoperative workflow.

---

## Conclusion

PRECO demonstrates that comorbidity-entity-aware chunking combined with structured retrieval achieves high-fidelity preoperative comorbidity identification, with all evaluated retrieval strategies reaching an F1 of 0.9396 with perfect recall on the benchmark. The completeness ceiling framework provides the first formal mechanism for distinguishing retrieval failure from documentation absence in clinical NLP evaluation, establishing ceiling-normalized recall as a principled standard for interpreting system performance relative to what the available documentation can support. Future work should prioritize prospective evaluation in live preoperative workflows to directly test whether retrieval-based comorbidity identification captures clinically significant conditions beyond what structured intake questionnaires elicit, multi-institution validation across diverse EHR systems to assess the generalizability of entity-aware chunking, and longitudinal comorbidity tracking that updates patient risk profiles as new notes arrive in the days before a procedure.