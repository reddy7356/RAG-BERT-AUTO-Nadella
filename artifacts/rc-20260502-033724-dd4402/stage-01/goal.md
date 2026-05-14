> **Note (Stage 01 — unverified draft):** Benchmark names and SOTA claims in this file are LLM-generated estimates. They will be verified during the literature search stage.

# SMART Research Goal: RAG-BERT for Preoperative Comorbidity Retrieval

---

## **Topic**
Clinical Insight Bot for Automated Preoperative Comorbidity Identification Using Retrieval-Augmented Generation with Domain-Adapted BERT

---

## **Novel Angle**

### What Has NOT Been Well-Studied?
While BERT-based models have been applied to clinical NLP tasks (e.g., named entity recognition, ICD coding), and RAG frameworks have gained traction in general-domain QA, the **intersection of RAG architectures with structured comorbidity retrieval in the preoperative context** remains largely unexplored. Specifically:

1. **Preoperative-specific retrieval grounding**: Most clinical NLP work focuses on discharge summaries or radiology reports. Preoperative notes have a distinct temporal structure (risk stratification language, ASA classification cues, medication reconciliation) that standard models are not tuned for.

2. **Comorbidity-aware retrieval chunking**: Existing RAG pipelines use naive text chunking (fixed token windows). No work has systematically studied **comorbidity-entity-aware chunking** — segmenting clinical notes around disease mentions (e.g., Charlson Comorbidity Index categories) to improve retrieval precision before BERT re-ranking.

3. **Faithfulness vs. recall trade-off in sparse clinical corpora**: General RAG literature focuses on open-domain QA with abundant retrieval corpora. Preoperative records are sparse, short, and jargon-heavy — creating a unique failure mode where the retriever surfaces irrelevant passages that BERT then hallucinate-confirms. This **retrieval-reader mismatch in low-document-density clinical settings** has not been characterized.

### Why Is This Timely?
- The shift toward **AI-assisted surgical risk assessment** (driven by regulatory interest in AI-enabled clinical decision support) creates immediate demand for reliable comorbidity extraction tools.
- Recent advances in **lightweight dense retrievers** (e.g., bi-encoder architectures fine-tunable on a single GPU) make domain-specific clinical RAG feasible without large compute budgets.
- The emergence of **structured clinical benchmarks** (MIMIC-IV, n2c2 challenges) now provides reproducible evaluation ground for comorbidity extraction that was previously unavailable.

### How Does This Differ from Standard Approaches?
| Dimension | Standard Approach | This Work |
|---|---|---|
| Retrieval unit | Fixed token chunks | Comorbidity-entity-anchored segments |
| Reader model | General BERT / GPT | BERT fine-tuned on preoperative note style |
| Evaluation | F1 on broad clinical NER | Comorbidity-class recall + ASA alignment |
| Failure analysis | Rarely reported | Explicit retrieval-reader mismatch audit |

---

## **Scope**
This project focuses on a **single, well-defined pipeline**: given a preoperative clinical note, retrieve and classify the patient's comorbidities (mapped to Charlson Comorbidity Index categories) using a RAG pipeline where:
- The **retriever** uses entity-aware chunking guided by a comorbidity lexicon.
- The **reader** is a BERT variant fine-tuned on clinical text for extractive QA over retrieved passages.
- Evaluation is limited to **one benchmark dataset** (MIMIC-IV or n2c2 2008 obesity/comorbidity task).

This is scoped for a **single paper** with one ablation axis: chunking strategy (naive vs. entity-aware) × retrieval depth (top-k passages).

---

## **SMART Goal**

> **Specific**: Design, implement, and evaluate a RAG-BERT pipeline (the "Nadella" system) that retrieves preoperative comorbidity information from clinical notes using comorbidity-entity-aware chunking, and compare it against a naive fixed-window RAG baseline and a BERT-only (no retrieval) baseline across Charlson Comorbidity Index categories.

> **Measurable**: Achieve a statistically significant improvement (p < 0.05, paired bootstrap) in **comorbidity-class micro-F1** and **recall** over both baselines on the held-out test split of the chosen benchmark. Target: ≥5 percentage points improvement in recall over the BERT-only baseline.

> **Achievable**: The full pipeline (retriever fine-tuning, BERT reader fine-tuning, inference, evaluation) is executable on a **single NVIDIA GPU (≥16GB VRAM)** within 8–12 hours of training. Pre-trained clinical BERT checkpoints (e.g., from public HuggingFace repositories) reduce training overhead.

> **Relevant**: Automated preoperative comorbidity identification directly supports anesthesiologists and surgical teams in risk stratification, reducing manual chart review time and improving patient safety documentation.

> **Time-bound**: Complete within **10 weeks**:
> - Weeks 1–2: Data preprocessing, comorbidity lexicon construction, chunking module
> - Weeks 3–4: Retriever fine-tuning and evaluation
> - Weeks 5–6: BERT reader fine-tuning and integration
> - Weeks 7–8: Full pipeline evaluation, ablations, failure analysis
> - Weeks 9–10: Paper writing and revision

---

## **Constraints**

| Constraint | Detail |
|---|---|
| **Compute** | Single GPU (≥16GB VRAM, e.g., A100 40GB or RTX 3090); no multi-node training |
| **Training time** | ≤12 hours total for all experiments |
| **Data access** | MIMIC-IV (PhysioNet credentialed access required) or n2c2 2008 dataset (publicly available via i2b2 portal) |
| **Tools** | HuggingFace Transformers, FAISS (retrieval index), spaCy (NER for chunking), scikit-learn (evaluation) |
| **Model size** | BERT-base or BERT-large variants only; no GPT-4-class models (cost and reproducibility) |
| **Privacy** | All experiments on de-identified datasets; no real patient data outside approved access |

---

## **Success Criteria**

A result set sufficient for publication (targeting venues such as JAMIA, AMIA, ACL BioNLP workshop, or EMNLP clinical NLP track) would include:

1. **Quantitative**: Entity-aware RAG-BERT achieves ≥5 pp improvement in micro-F1 and ≥5 pp improvement in recall over BERT-only baseline on ≥8 Charlson comorbidity categories.
2. **Ablation validity**: Chunking strategy ablation shows statistically significant contribution of entity-aware segmentation (vs. naive chunking at same retrieval depth).
3. **Failure analysis**: A documented taxonomy of retrieval-reader mismatch errors (≥3 error categories) with frequency counts — a novel contribution to clinical RAG literature.
4. **Efficiency**: Inference latency ≤2 seconds per note on a single GPU (clinically deployable).
5. **Reproducibility**: Full code and preprocessing scripts released publicly (excluding raw MIMIC data).

---

## **Benchmark**

| Field | Detail |
|---|---|
| **Name** | n2c2 2008 Obesity and Comorbidity Challenge (primary); MIMIC-IV Preoperative Notes (secondary validation) |
| **Source** | n2c2: Harvard DBMI i2b2 portal (publicly available upon registration); MIMIC-IV: PhysioNet (credentialed access) |
| **Task** | Multi-label classification of 16 comorbidity categories (n2c2); extractive comorbidity QA (MIMIC-IV) |
| **Metrics** | Micro-F1, Macro-F1, Per-class Recall, Precision; Retrieval metrics: MRR, Recall@k |
| **SOTA tracking** | n2c2 2008 is a community benchmark with historically tracked results; MIMIC-IV comorbidity extraction is an emerging evaluation target without a single canonical leaderboard — results will be compared to reproduced baselines within this work |

---

## **Generated**
*Timestamp: 2025-01-31 | Project: RAG-BERT (Nadella) | Quality Threshold: 4.0/5.0*