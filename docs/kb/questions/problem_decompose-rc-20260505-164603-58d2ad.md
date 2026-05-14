---
created: '2026-05-05T16:48:28+00:00'
evidence:
- stage-02/problem_tree.md
id: problem_decompose-rc-20260505-164603-58d2ad
run_id: rc-20260505-164603-58d2ad
stage: 02-problem_decompose
tags:
- problem_decompose
- stage-02
- run-rc-20260
title: 'Stage 02: Problem Decompose'
---

# Stage 02: Problem Decompose

# Research Problem Decomposition: RAG-BERT(Nadella)
## Clinical Retrieval-Augmented Generation with ClinicalBERT + Neon pgvector

---

> **Stage 01 Note (Unverified Draft):** Benchmark names, SOTA claims, latency targets, and retrieval metric thresholds below are LLM-generated estimates pending literature search verification.

---

## Source

**Primary Research Goal:** Build and evaluate a production Flask RAG server (port 5557) using ClinicalBERT embeddings stored in Neon PostgreSQL via pgvector, serving preoperative comorbidity retrieval from MIMIC-III cases across three REST endpoints (`POST /api/medical_query`, `GET /api/health`, `GET /api/system_stats`).

**Goal Document:** RAG-BERT(Nadella) SMART Research Goal, initialized `2025-07-14T00:00:00Z`

**Decomposition Rationale:** The research problem spans four distinct disciplinary layers — clinical data engineering, embedding science, systems architecture, and evaluation methodology — each of which contains independent failure modes and open questions that must be resolved in dependency order before the next layer can proceed reliably.

---

## Sub-questions

---

### SQ-1 · Data Pipeline & Clinical Corpus Construction
**Can a reproducible, IRB-compliant MIMIC-III preprocessing pipeline extract, filter, and label preoperative comorbidity cases at sufficient scale and quality to support meaningful retrieval evaluation?**

**Elaboration:**
This sub-question addresses the foundational data layer. The MIMIC-III `NOTEEVENTS` table contains heterogeneous free-text clinical notes across many categories. Preoperative notes must be isolated (by `CATEGORY` field values such as "Nursing/other", "Physician", or anesthesia-specific note types), temporally aligned to surgical admissions via `ADMISSIONS` and `PROCEDURES_ICD`, and linked to ground-truth comorbidity labels from `DIAGNOSES_ICD`. Key unknowns include:

- What proportion of MIMIC-III admissions have identifiable preoperative notes (estimated: 30–60K records, unverified)?
- How are comorbidity relevance judgments operationalized? (Proposed: Jaccard similarity ≥ 0.5 on ICD-9 label sets between query note and candidate note)
- Can the evaluation set of ~500 held-out queries be constructed with sufficient label density to support Precision@k measurement without manual annotation?
- How are temporal leakage risks handled (i.e., ensuring retrieved cases do not postdate the query case's admission)?

**Deliverables:**
- Preprocessing scripts for `NOTEEVENTS` → preoperative note corpus
- ICD-9 comorbidity label alignment schema
- 500-query held-out evaluation set with ground-truth relevance judgments
- Data card documenting corpus statistics (note count, ICD-9 coverage, temporal span)

---

### SQ-2 · Embedding Quality & Domain Specialization Ablation
**Does ClinicalBERT produce measurably superior retrieval fidelity for preoperative comorbidity cases compared to general-domain BERT and non-neural baselines, when evaluated within an identical vector database architecture?**

**Elaboration:**
This is the core scientific question that justifies domain-specialized embeddings over commodity alternatives. It requires a controlled ablation where embedding model choice is the sole variable, holding architecture (pgvector, HNSW index, cosine similarity) constant. Sub-questions include:

- What is the optimal embedding extraction strategy for ClinicalBERT on clinical notes? (CLS token vs. mean pooling vs. last-four-layer mean — each has different properties for sentence-level retrieval)
- How does ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`, 768-dim) compare against: (a) `bert-base-uncased`, (b) `dmis-lab/biobert-v1.1`, (c) TF-IDF BM25 baseline, and (d) `text-embedding-ada-002` (if budget permits)?
- Does the 512-token context window of ClinicalBERT create truncation artifacts on long preoperative notes, and does chunking strategy (sliding window vs. first-512 vs. summary extraction) materially affect Precision@5?
- Is the claimed ≥5% Precision@5 advantage of ClinicalBERT over general BERT achievable on this specific task, or is the domain gap smaller than hypothesized for structured comorbidity retrieval?

**Deliverables:**
- Embedding generation pipeline (GPU batch inference, estimated 2–4 hours on T4/A100)
- Ablation table: Precision@1/5/10, NDCG@10, MRR across ≥4 embedding conditions
- Chunking strategy sensitivity analysis
- Embedding dimensionality and storage cost comparison

---

### SQ-3 · Production System Architecture & Latency Characterization
**What Flask + Neon pgvector architecture configuration achieves the target latency-recall tradeoff (p95 ≤ 800ms, Precision@5 ≥ 0.75) under realistic concurrent clinical query loads, and how does it compare against alternative index strategies and managed vector databases?**

**Elaboration:**
This sub-question treats the production system as the research artifact. It encompasses three interacting technical concerns:

**3a. pgvector Index Strategy:**
- HNSW (available in

... (truncated, see full artifact)
