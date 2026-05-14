---
created: '2026-05-02T12:03:11+00:00'
evidence:
- stage-02/problem_tree.md
id: problem_decompose-rc-20260502-115459-dd4402
run_id: rc-20260502-115459-dd4402
stage: 02-problem_decompose
tags:
- problem_decompose
- stage-02
- run-rc-20260
title: 'Stage 02: Problem Decompose'
---

# Stage 02: Problem Decompose

# Research Problem Decomposition: RAG-BERT Clinical Insight Bot for Preoperative Comorbidity Retrieval

> **Stage 02 — Problem Decomposition (Draft)**
> Inherits unverified benchmark/SOTA estimates from Stage 01. All empirical claims flagged with ⚠️ will be verified during literature search.

---

## Source

**Project**: RAG-BERT/Nadella
**Parent Goal**: Design and evaluate a RAG-BERT pipeline that retrieves preoperative comorbidity evidence from clinical notes with temporal relevance decay scoring, benchmarked against BERT-only and naive RAG baselines.
**Decomposition Basis**: SMART goal constraints (single GPU, ≤110M params, MIMIC-IV/n2c2 data, 10-week timeline), three identified novel angles (comorbidity-aware grounding, temporal reasoning, low-resource retrieval fusion), and the lesson that prior pipeline runs failed at this stage due to under-specification of sub-problem boundaries.

---

## Sub-questions

### SQ-1 · Data Representation & Knowledge Base Construction
> *What is the optimal structure for a preoperative-specific clinical knowledge base, and how should comorbidity entities be extracted and normalized from raw MIMIC-IV/n2c2 notes to serve as both retrieval documents and evaluation ground truth?*

**Rationale**: The entire RAG pipeline is downstream of KB quality. If comorbidity mentions are poorly extracted, temporally misaligned, or inconsistently normalized (e.g., "DM2" vs. "Type 2 Diabetes Mellitus" vs. ICD-10 E11), retrieval and generation quality collapse regardless of model sophistication. This is the **foundational dependency** for all other sub-questions.

**Specific Tasks**:
- Identify and extract preoperative note subsets from MIMIC-IV (admission notes, anesthesia pre-op assessments) and n2c2 2018 Track 2 annotated records
- Align comorbidity labels to a controlled vocabulary (ICD-10, SNOMED-CT, or Unified Medical Language System (UMLS)) using tools such as QuickUMLS or MetaMap
- Construct a dual-layer KB: (a) **document layer** — chunked note segments indexed for retrieval; (b) **entity layer** — structured comorbidity records with timestamps, source note IDs, and confidence scores
- Define the **temporal metadata schema**: each KB entry must carry `note_date`, `comorbidity_onset_date` (if parseable), and `note_type` fields required by SQ-3's decay function

**Key Unknowns**:
- What proportion of MIMIC-IV preoperative notes contain parseable temporal comorbidity markers? ⚠️ *Unverified — requires exploratory data analysis in Week 1*
- Is n2c2 2018 Track 2 sufficiently aligned with preoperative comorbidity labels, or does it require re-annotation? ⚠️

**Outputs Required by Downstream SQs**:
- Indexed FAISS + BM25 corpus (→ SQ-2)
- Timestamped comorbidity entity records (→ SQ-3)
- Gold-standard label set for evaluation (→ SQ-4)

---

### SQ-2 · Hybrid Retrieval Architecture Under Low-Resource Conditions
> *How should sparse (BM25) and dense (FAISS + ClinicalBERT embeddings) retrieval be fused to maximize comorbidity recall in a small, domain-narrow preoperative knowledge base, and what fusion strategy minimizes the performance degradation typical of low-resource retrieval regimes?*

**Rationale**: Standard RAG benchmarks assume large retrieval corpora (Wikipedia, PubMed abstracts). The preoperative comorbidity KB will be orders of magnitude smaller and institutionally narrow. This creates a distinct retrieval challenge — dense retrievers trained on general biomedical text may underperform sparse methods on rare or abbreviated clinical terminology, while BM25 alone misses semantic paraphrases. The optimal fusion strategy in this regime is the **core technical uncertainty** of the retrieval component.

**Specific Tasks**:
- Implement three retrieval configurations: (a) BM25-only, (b) FAISS dense-only (ClinicalBERT embeddings), (c) hybrid reciprocal rank fusion (RRF) of BM25 + FAISS
- Conduct retrieval-only ablation: measure Recall@k (k ∈ {1, 3, 5, 10}) for each configuration against gold comorbidity mentions
- Test sensitivity to KB size: simulate low-resource degradation by progressively subsampling the KB to 10%, 25%, 50%, 100% of documents
- Evaluate whether domain-adaptive fine-tuning of the dense encoder (on in-domain preoperative notes) meaningfully improves dense retrieval over frozen ClinicalBERT ⚠️ *Compute feasibility to be verified — must remain within single-GPU constraint*

**Key Unknowns**:
- ⚠️ What is the empirically optimal BM25-to-dense weight ratio for clinical comorbidity retrieval? (Literature suggests RRF is robust to this, but clinical domain behavior is unverified)
- Does chunk size (sentence vs. paragraph vs. note section) materially affect retrieval quality for comorbidity-specific queries?

**Dependencies**: SQ-1 (indexed KB must exist before retrieval can be benchmarked)

**Outputs Required by Downstream SQs**:
- Best-performing retrieval configuration (→ SQ-3, SQ-4)
- Retrieval Recall@k baselines for ablation table (→ SQ-4)

---

### SQ-3 · Temporal Relev

... (truncated, see full artifact)
