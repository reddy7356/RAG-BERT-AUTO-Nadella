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

This sub-question addresses the reader component in isolation. Even with perfect retrieval, the reader must solve a non-trivial problem: distinguishing **affirmed** from **negated**, **historical** from **active**, and **incidental** from **clinically significant** comorbidity mentions — distinctions that are critical for surgical risk stratification but underspecified in general clinical BERT pre-training.

Key investigative threads:
- BERT variant selection and justification: ⚠️ ClinicalBERT, BioBERT, PubMedBERT, or discharge-note-specific variants — evaluated on zero-shot comorbidity extraction before fine-tuning to establish the best pre-training starting point
- Query formulation strategy for extractive QA: natural language queries ("Does this patient have diabetes mellitus?"), category-label queries ("diabetes mellitus"), and structured slot-filling prompts — and their effect on span extraction vs. classification performance
- Fine-tuning task design: framing as multi-label classification over retrieved passages vs. extractive QA (span prediction) vs. a two-stage pipeline (span extraction → classification)
- Handling of **assertion/negation** in preoperative language: integration of a negation detection layer (e.g., NegEx rules or a fine-tuned negation classifier) as a post-processing step vs. encoding negation cues directly in fine-tuning examples
- Compute constraint validation: confirming that BERT-base/large fine-tuning on n2c2 training data completes within the ≤12-hour total budget on a single ≥16GB GPU

**Deliverable:** A fine-tuned BERT reader with documented query formulation, a reader-only evaluation table (micro-F1, per-class recall on gold passages), and a negation/assertion error analysis.

---

### SQ-4 · End-to-End Pipeline Evaluation, Ablation, and Failure Taxonomy
**Does the integrated entity-aware RAG-BERT pipeline achieve statistically significant improvements over baselines, and what systematic failure modes characterize retrieval-reader mismatch in this clinical setting?**

This sub-question addresses the full system evaluation and constitutes the primary scientific contribution. It is placed last because it depends on answers to SQ-1 through SQ-3 as inputs, but it is also the sub-question most directly tied to the paper's novel claims.

Key investigative threads:
- Ablation design: 2×3 factorial (chunking strategy: naive vs. entity-aware) × (retrieval depth: top-1, top-3, top-5) with BERT-only (no retrieval) as a sixth condition — all evaluated on the same held-out test split
- Statistical significance testing: paired bootstrap resampling (10,000 iterations) for micro-F1 and recall comparisons; Bonferroni correction for multiple comorbidity-class comparisons
- **Failure taxonomy construction**: systematic error analysis of cases where the pipeline fails despite correct retrieval (reader error), fails due to retrieval miss (retriever error), and fails due to chunking fragmentation (representation error) — targeting ≥3 documented error categories with frequency counts
- Cross-dataset generalization: evaluating the n2c2-trained pipeline on MIMIC-IV preoperative notes as a secondary validation, with documented domain shift analysis
- Inference latency profiling: end-to-end latency measurement (chunking + retrieval + reading) per note on target hardware, with bottleneck identification and optimization if the ≤2-second threshold is not met
- Comparison to ⚠️ reported SOTA on n2c2 2008 (to be verified in literature search): contextualizing results within the community benchmark history

**Deliverable:** A complete results table (micro-F1, macro-F1, per-class recall, MRR), ablation table, failure taxonomy with examples, latency profile, and a reproducibility package (code + preprocessing scripts).

---

## Priority Ranking

| Rank | Sub-question | Rationale | Dependency | Risk if Skipped |
|------|-------------|-----------|------------|-----------------|
| **1 (Highest)** | **SQ-1 · Chunking & Lexicon** | All downstream components consume chunks as input; a flawed chunking strategy propagates errors through the entire pipeline and cannot be corrected at the retrieval or reading stage | None — this is the root input | Pipeline produces systematically incomplete comorbidity coverage regardless of retriever/reader quality; the novel contribution (entity-aware chunking) is undermined |
| **2** | **SQ-2 · Retrieval Architecture** | The retriever determines which evidence reaches the reader; retrieval recall is an upper bound on reader recall — no reader can recover comorbidities that were never retrieved | Requires SQ-1 (chunks as retrieval corpus) | Reader performance is incorrectly attributed to reader quality when failures are actually retrieval failures; the retrieval-reader mismatch characterization — a core novel claim — is impossible |
| **3** | **SQ-3 · BERT Reader Fine-tuning** | The reader converts retrieved evidence into structured comorbidity labels; its fine-tuning quality determines whether retrieved evidence is correctly interpreted, including negation and assertion handling | Requires SQ-1 (chunks) and SQ-2 (retrieved passages as training context) | End-to-end F1 is dominated by reader errors; the system cannot meet the ≥5 pp recall improvement target even with strong retrieval |
| **4 (Integrative)** | **SQ-4 · End-to-End Evaluation & Failure Taxonomy** | Validates the complete system against baselines and generates the publishable scientific contribution; the failure taxonomy is the novel empirical contribution that differentiates this work from prior clinical NLP papers | Requires SQ-1, SQ-2, SQ-3 as completed components | No publishable result; no characterization of when and why the system fails; no reproducibility package; the paper's central claim (entity-aware RAG-BERT outperforms baselines) cannot be substantiated |

**Priority logic summary:** The ranking follows strict pipeline dependency order, with SQ-1 as the highest priority because it is the only sub-question with no upstream dependency. Importantly, SQ-4 is ranked last in execution order but is the **highest in scientific value** — it is the sub-question that produces the paper's contribution. This tension between execution priority and scientific priority is a key project management risk (see Risks section).

---

## Risks

### R-1 · Lexicon Coverage Incompleteness (affects SQ-1 → cascades to all)
**Description:** The comorbidity lexicon may fail to cover abbreviations, misspellings, and institution-specific terminology present in MIMIC-IV preoperative notes (e.g., "DM2" vs. "T2DM" vs. "non-insulin-dependent diabetes"). Since chunking is lexicon-driven, uncovered mentions will not anchor chunks, causing those comorbidities to be unretrievable regardless of retriever quality.

**Likelihood:** High — clinical notes are notoriously heterogeneous in surface form.

**Mitigation:**
- Conduct a coverage audit on a held-out sample (50–100 notes) before finalizing the lexicon, measuring the fraction of gold comorbidity mentions that match at least one lexicon entry
- Supplement rule-based lexicon matching with a lightweight NER model (e.g., ⚠️ scispaCy `en_core_sci_lg`) as a fallback entity detector for OOV mentions
- Document uncovered mention types as a limitation with quantified impact on chunk-level entity recall

---

### R-2 · Data Access Delays for MIMIC-IV (affects SQ-1, SQ-4)
**Description:** PhysioNet credentialed access for MIMIC-IV requires CITI training completion and institutional approval, which can take 2–6 weeks. If access is delayed, the secondary validation experiment (SQ-4) and the preoperative-note-specific preprocessing (SQ-1) cannot proceed on schedule.

**Likelihood:** Medium — approval timelines vary by institution.

**Mitigation:**
- Submit PhysioNet access request in Week 1, Day 1, in parallel with n2c2 registration
- Treat n2c2 2008 as the primary benchmark (publicly available upon i2b2 portal registration, typically faster) so that the core paper contribution does not depend on MIMIC-IV access
- If MIMIC-IV access is delayed beyond Week 4, descope the secondary validation to a "future work" section and document the planned protocol for reproducibility

---

### R-3 · Retrieval-Reader Mismatch Misattribution (affects SQ-2, SQ-3, SQ-4)
**Description:** When the end-to-end pipeline fails on a comorbidity category, the failure may be caused by chunking fragmentation (SQ-1), retrieval miss (SQ-2), or reader misclassification (SQ-3). Without a systematic error attribution protocol, ablation results may lead to incorrect conclusions — for example, improving the reader when the actual bottleneck is retrieval, or vice versa.

**Likelihood:** High — this is identified as a core novel failure mode in the SMART goal itself.

**Mitigation:**
- Implement a **three-level diagnostic pipeline**: (1) chunk-level entity recall audit, (2) retrieval-level passage coverage audit (does at least one retrieved passage contain the gold comorbidity mention?), (3) reader-level classification audit (given a gold passage, does the reader correctly classify it?)
- Run each diagnostic on the test set before running ablations, so that the dominant failure mode is known prior to designing ablation experiments
- Report the three-level diagnostic as a standalone table in the paper — this is itself a novel methodological contribution

---

### R-4 · Compute Budget Overrun (affects SQ-2, SQ-3)
**Description:** Fine-tuning a bi-encoder retriever and a BERT reader sequentially on a single GPU within ≤12 total training hours may be infeasible if the n2c2 training set requires multiple epochs of contrastive training (retriever) combined with multi-label fine-tuning (reader). BERT-large variants in particular may exceed the 16GB VRAM constraint during training with standard batch sizes.

**Likelihood:** Medium — depends on dataset size and batch size configuration.

**Mitigation:**
- Profile memory and time for a single training epoch on the retriever and reader before committing to full training runs (complete in Week 3, Day 1)
- If BERT-large exceeds VRAM, fall back to BERT-base with gradient checkpointing enabled; document the trade-off
- Use mixed-precision training (FP16) throughout to reduce memory footprint by approximately 40%
- If total training time approaches 10 hours, reduce ablation conditions from 6 to 4 (drop top-1 and top-5 retrieval depth, retain top-3 and BERT-only baseline) to preserve time for failure analysis

---

### R-5 · Overfitting to n2c2 2008 Annotation Conventions (affects SQ-3, SQ-4)
**Description:** The n2c2 2008 dataset uses a specific annotation schema (present/absent/questionable/unmentioned for each comorbidity) that may not generalize to MIMIC-IV preoperative notes or real clinical deployment. A model fine-tuned to predict "unmentioned" as a valid label may learn annotation artifacts rather than clinical reasoning, inflating in-distribution F1 while failing on out-of-distribution notes.

**Likelihood:** Medium — benchmark overfitting is a known problem in clinical NLP.

**Mitigation:**
- Treat the n2c2 "questionable" and "unmentioned" categories with explicit handling: map "questionable" to a low-confidence output flag rather than a hard classification label
- During MIMIC-IV secondary validation, re-annotate a small sample (n=50 notes) using the n2c2 schema to measure annotation-shift independently of model performance
- Report per-label F1 separately for "present" vs. "absent" vs. "questionable" categories to expose annotation-dependent performance patterns

---

### R-6 · Insufficient Statistical Power for Per-Class Significance Testing (affects SQ-4)
**Description:** The n2c2 2008 test set contains ⚠️ approximately 200–300 