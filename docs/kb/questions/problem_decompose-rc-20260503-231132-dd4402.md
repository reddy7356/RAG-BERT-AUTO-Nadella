---
created: '2026-05-03T23:13:39+00:00'
evidence:
- stage-02/problem_tree.md
id: problem_decompose-rc-20260503-231132-dd4402
run_id: rc-20260503-231132-dd4402
stage: 02-problem_decompose
tags:
- problem_decompose
- stage-02
- run-rc-20260
title: 'Stage 02: Problem Decompose'
---

# Stage 02: Problem Decompose

# Research Problem Decomposition: RAG-BERT Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## Source

**Topic:** Automated retrieval and synthesis of preoperative comorbidity information from unstructured clinical narratives using Retrieval-Augmented Generation (RAG) combined with domain-adapted BERT-family models.

**Project Codename:** Nadella (Stage 01 — unverified draft; benchmark claims require literature verification)

**Primary Evaluation Resource:** MIMIC-IV Clinical Notes + ICD-10 Elixhauser Comorbidity Labels (PhysioNet)

**Target Venues:** EMNLP Clinical NLP Workshop, AMIA Annual Symposium, CHIL

**Planning Date:** `2025-07-14T00:00:00Z`

---

## Sub-questions

### SQ-1 — Biomedical Retrieval Fidelity in Fragmented Multi-Document EHR Corpora

> *Can a frozen or LoRA-adapted biomedical bi-encoder (e.g., BioBERT, ClinicalBERT) reliably retrieve comorbidity-relevant passages from fragmented, multi-note EHR narratives at a quality sufficient to support downstream generation — and what chunking, indexing, and query formulation strategies maximize retrieval MRR@5 for this clinical sub-domain?*

**Scope:** Covers FAISS vector index construction, passage chunking granularity (sentence vs. paragraph vs. note-section), query expansion with clinical synonyms via scispaCy/medspaCy, and bi-encoder selection from the ClinicalBERT family.

**Inputs:** Raw MIMIC-IV discharge summaries, operative notes, preoperative assessment notes for the target surgical cohort.

**Output:** A retrieval subsystem with measured MRR@5 and Recall@10 per Elixhauser category, serving as the foundation for all downstream sub-questions.

**Why it is foundational:** Every downstream component — graph re-ranking, temporal scoping, faithfulness verification — operates on the retrieved candidate set. If base retrieval recall is low (< 0.70), graph re-ranking cannot recover missed evidence; the entire pipeline degrades. This must be solved and benchmarked first.

---

### SQ-2 — Comorbidity Co-occurrence Graph Construction and Re-ranking Effectiveness

> *Can a comorbidity co-occurrence graph derived from published Elixhauser/Charlson statistics and/or MIMIC-IV ICD co-occurrence patterns be used to re-rank retrieved EHR passages in a way that measurably improves comorbidity classification F1 over flat dense retrieval — and what graph traversal and scoring mechanism (e.g., edge-weighted propagation, graph attention re-ranker) is most effective within single-GPU constraints?*

**Scope:** Covers graph construction methodology (edge weights from published co-occurrence tables vs. data-driven from MIMIC-IV ICD pairs), integration of graph signals into chunk re-ranking scores, and ablation of graph re-ranking as an isolated component against the flat-RAG baseline.

**Inputs:** Output of SQ-1 (candidate retrieved passages); Elixhauser co-occurrence statistics; NetworkX graph implementation.

**Output:** A re-ranking module with ablation results demonstrating the independent F1 contribution of graph-guided retrieval, and a documented graph construction protocol reusable by the community.

**Why it follows SQ-1:** Re-ranking is meaningless without a well-characterized candidate pool. The graph module is the primary novel technical contribution of this work and must be isolated cleanly from temporal scoping (SQ-3) to satisfy the ablation requirement in the success criteria.

---

### SQ-3 — Temporal Scoping: Discriminating Active Preoperative Comorbidities from Historical Resolved Conditions

> *What temporal reasoning and annotation strategy — applied either at the retrieval stage (passage filtering), the encoding stage (temporal expression tagging via medspaCy), or the generation stage (prompt-level temporal constraints) — most accurately restricts comorbidity evidence to the 30-day preoperative window, and how does this affect precision and recall for active vs. resolved condition discrimination?*

**Scope:** Covers temporal expression extraction (TIMEX3/DocTimeRel annotations), surgery-date anchoring logic, strategies for handling implicit temporality (e.g., "history of" vs. "currently managed"), and evaluation against a manually annotated temporal gold standard subset of MIMIC-IV notes.

**Inputs:** Retrieved and re-ranked passages from SQ-1/SQ-2; surgery admission timestamps from MIMIC-IV structured tables; medspaCy/scispaCy temporal tagger outputs.

**Output:** A temporal scoping module with measured temporal precision (active vs. historical discrimination rate); ≥ 3 qualitative case studies demonstrating resolution of the active/resolved ambiguity that flat retrieval fails on.

**Why it is third in priority:** Temporal scoping is a critical correctness requirement for preoperative clinical safety, but it operates as a filter/constraint layer on top of retrieval. Its contribution can only be cleanly ablated after the retrieval (SQ-1) and re-ranking (SQ-2) components are stable. Attempting temporal scoping before retrieval qu

... (truncated, see full artifact)
