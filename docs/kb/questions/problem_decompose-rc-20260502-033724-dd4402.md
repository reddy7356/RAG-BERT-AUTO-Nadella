---
created: '2026-05-02T03:41:53+00:00'
evidence:
- stage-02/problem_tree.md
id: problem_decompose-rc-20260502-033724-dd4402
run_id: rc-20260502-033724-dd4402
stage: 02-problem_decompose
tags:
- problem_decompose
- stage-02
- run-rc-20260
title: 'Stage 02: Problem Decompose'
---

# Stage 02: Problem Decompose

# Research Problem Decomposition: RAG-BERT for Preoperative Comorbidity Retrieval

> **Provenance Note (Stage 01 — unverified draft):** All benchmark names, SOTA claims, dataset statistics, and model performance figures cited below are LLM-generated estimates. All items flagged with ⚠️ require verification during the literature search stage (Weeks 1–2).

---

## Source

**Research Goal:** Design, implement, and evaluate the "Nadella" RAG-BERT pipeline for automated preoperative comorbidity identification from clinical notes, using comorbidity-entity-aware chunking and a domain-adapted BERT reader, evaluated against Charlson Comorbidity Index categories on n2c2 2008 and MIMIC-IV benchmarks.

**Decomposition rationale:** The SMART goal contains four structurally distinct technical dependencies — data representation, retrieval architecture, reader fine-tuning, and evaluation — each of which constitutes a researchable sub-problem with its own literature, failure modes, and methodological choices. Decomposition follows a **pipeline-dependency ordering**: sub-questions are sequenced so that each answer is a prerequisite input to the next.

---

## Sub-questions

### SQ-1 · Data Representation & Comorbidity-Aware Chunking
**How should preoperative clinical notes be segmented to maximize comorbidity-entity coverage in retrieved passages, and what lexicon design choices govern chunking quality?**

This sub-question addresses the foundational representation problem. Before any retrieval or reading can occur, the raw note must be transformed into retrievable units. The central tension is between **granularity** (fine chunks preserve entity context but fragment multi-sentence clinical reasoning) and **completeness** (coarse chunks preserve reasoning but dilute entity signal for the retriever).

Key investigative threads:
- Construction and coverage audit of the comorbidity lexicon (mapping Charlson categories to surface forms, ICD synonyms, abbreviations, and negation patterns)
- Comparative chunking strategies: fixed-window (128/256/512 tokens), sentence-boundary, entity-anchor-expand (entity ± N sentences), and section-header-delimited (e.g., "Past Medical History" section isolation)
- Measurement of **entity recall per chunk** and **chunk boundary error rate** (comorbidity mention split across chunk boundary) as intrinsic metrics prior to downstream evaluation
- Handling of preoperative-specific linguistic structures: ASA classification cues ("ASA III due to..."), medication reconciliation lists, problem list enumerations, and negated comorbidities ("no history of diabetes")

**Deliverable:** A chunking module with a documented lexicon, a chunk-quality evaluation protocol, and a justified selection of the primary chunking strategy for downstream experiments.

---

### SQ-2 · Retrieval Architecture & Dense Retriever Adaptation
**Which retrieval architecture and fine-tuning strategy best surfaces comorbidity-relevant passages from sparse preoperative note corpora, and how does retrieval depth (top-k) interact with downstream reader accuracy?**

This sub-question isolates the retrieval component as an independently evaluable module. The core challenge identified in the SMART goal — **retrieval-reader mismatch in low-document-density clinical settings** — must be characterized at the retriever level before attributing errors to the reader.

Key investigative threads:
- Baseline comparison: BM25 sparse retrieval vs. bi-encoder dense retrieval (e.g., ⚠️ MedCPT, PubMedBERT-based bi-encoder) vs. hybrid (BM25 + dense re-ranking)
- Fine-tuning data construction for the bi-encoder: generating comorbidity-anchored (query, positive passage, hard negative) triplets from annotated n2c2 data using in-batch negatives and BM25-mined hard negatives
- Retrieval evaluation metrics independent of the reader: MRR@k, Recall@k (k ∈ {1, 3, 5, 10}), and **comorbidity-class retrieval coverage** (fraction of gold comorbidity categories for which at least one relevant passage is retrieved)
- Characterization of the **sparse-corpus failure mode**: how retrieval degrades when the note corpus contains fewer than 10 passages per patient (typical of preoperative notes vs. discharge summaries)
- FAISS index configuration choices: flat vs. IVF vs. HNSW, and their latency-accuracy trade-offs within the ≤2-second inference constraint

**Deliverable:** A retrieval module with a documented fine-tuning protocol, a retrieval-only evaluation table (MRR, Recall@k by comorbidity class), and a characterization of retrieval failure modes prior to reader integration.

---

### SQ-3 · BERT Reader Fine-tuning for Extractive Comorbidity QA
**What fine-tuning strategy and query formulation enable a BERT-variant reader to accurately extract and classify comorbidity evidence from retrieved passages in the preoperative note domain?**

This sub-question addresses the reader component in isolation. Even with perfect retrieval, the reader must solve a non-trivial problem: d

... (truncated, see full artifact)
