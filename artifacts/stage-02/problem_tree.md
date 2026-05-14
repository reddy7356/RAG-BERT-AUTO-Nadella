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

**Why it is third in priority:** Temporal scoping is a critical correctness requirement for preoperative clinical safety, but it operates as a filter/constraint layer on top of retrieval. Its contribution can only be cleanly ablated after the retrieval (SQ-1) and re-ranking (SQ-2) components are stable. Attempting temporal scoping before retrieval quality is characterized risks conflating retrieval errors with temporal reasoning failures.

---

### SQ-4 — Faithfulness Verification Against Comorbidity Ontologies and Hallucination Auditing

> *Can an automated faithfulness scoring mechanism — based on passage citation overlap and ontology-grounded claim verification against Elixhauser/Charlson structured definitions — reliably detect hallucinated or unsupported comorbidity claims in generated summaries, and does it achieve ≥ 75% attribution coverage without requiring a separate large verifier model that exceeds single-GPU constraints?*

**Scope:** Covers attribution scoring methodology (token overlap, BERTScore, or entailment-based), ontology-grounded claim decomposition (mapping generated claims to Elixhauser category definitions), lightweight verifier design (rule-based vs. small fine-tuned NLI model), and failure mode taxonomy for hallucination types specific to clinical comorbidity generation.

**Inputs:** Generated comorbidity summaries from the full RAG-BERT pipeline; retrieved source passages; Elixhauser ontology definitions; MIMIC-IV ICD ground truth labels.

**Output:** A faithfulness scoring layer with ≥ 75% attribution coverage; a hallucination taxonomy for this clinical sub-domain; and a reusable evaluation protocol that constitutes a secondary contribution of the paper.

**Why it is fourth:** Faithfulness evaluation is a post-generation verification layer — it presupposes a functioning generation pipeline. It is also the component most dependent on the outputs of all three prior sub-questions. However, it is not merely downstream; the faithfulness framework shapes what "correctness" means for the overall system and must be designed in parallel with SQ-3 to avoid evaluation methodology being an afterthought.

---

### SQ-5 — End-to-End System Integration, Ablation Design, and Generalizability Boundary Conditions

> *When all components are integrated into the full RAG-BERT pipeline, does the system achieve macro-F1 ≥ 0.80 across 5 Elixhauser categories with statistically significant improvement over both flat-RAG and fine-tuned ClinicalBERT baselines — and what are the failure modes, edge cases, and generalizability limits (e.g., note sparsity, rare comorbidities, surgical cohort specificity) that bound the claims made in publication?*

**Scope:** Covers full pipeline integration, baseline implementation (flat-RAG and ClinicalBERT classifier), statistical significance testing (McNemar's test or bootstrap confidence intervals), ablation study design (2×2 factorial: graph re-ranking ✕ temporal scoping), failure mode analysis, and honest characterization of scope limitations for the paper's discussion section.

**Inputs:** All outputs from SQ-1 through SQ-4; MIMIC-IV structured ICD ground truth; baseline model implementations.

**Output:** Final reported metrics table; ablation results table; failure mode taxonomy; paper-ready discussion of generalizability boundaries and future work directions.

**Why it is last:** This sub-question is the integration and validation gate. It cannot be meaningfully addressed until all component sub-questions are resolved. Its primary role is to ensure the research claims are defensible, the ablation is clean, and the paper's scope is honestly bounded — protecting against overclaiming, which is a known risk in high-stakes clinical NLP.

---

## Priority Ranking

| Rank | Sub-question | Rationale | Timeline (Weeks) | Blocking Dependency |
|------|-------------|-----------|-----------------|-------------------|
| **1** | SQ-1 — Biomedical Retrieval Fidelity | Foundational infrastructure; all other components depend on retrieval quality; must be characterized before any re-ranking or filtering is designed | Weeks 1–4 | None (entry point) |
| **2** | SQ-2 — Comorbidity Co-occurrence Graph Re-ranking | Primary novel technical contribution; must be isolated and ablated cleanly; graph construction is data-intensive and requires iteration | Weeks 4–7 | SQ-1 complete |
| **3** | SQ-3 — Temporal Scoping of Active Comorbidities | Critical for clinical correctness and case study generation; operates as a filter layer on retrieval output; ablation requires SQ-2 to be stable | Weeks 6–9 | SQ-1 stable; SQ-2 in progress |
| **4** | SQ-4 — Faithfulness Verification and Hallucination Auditing | Post-generation verification layer; evaluation methodology must be finalized before final metrics are reported; design can begin in parallel with SQ-3 | Weeks 7–10 | SQ-1, SQ-2 stable; SQ-3 in progress |
| **5** | SQ-5 — Integration, Ablation, and Generalizability | Terminal validation gate; requires all components to be stable; generates final reportable results and paper-ready claims | Weeks 10–12 | SQ-1 through SQ-4 complete |

> **Note on parallelism:** SQ-3 and SQ-4 have partial overlap in Weeks 7–9 and can be developed in parallel by splitting effort — temporal scoping implementation (SQ-3) can proceed while faithfulness scoring methodology (SQ-4) is being designed. This is the primary schedule compression opportunity within the 12-week window.

---

## Risks

### 🔴 High Severity Risks

**R-1 — Retrieval Recall Ceiling Due to Clinical Language Variability**
- *Description:* Comorbidities in EHR notes are expressed through highly variable clinical shorthand, abbreviations, and implicit references (e.g., "on metformin" implying T2DM without explicit mention). A frozen biomedical bi-encoder may fail to retrieve relevant passages at acceptable recall, making graph re-ranking and temporal scoping irrelevant.
- *Probability:* High — clinical language variability is well-documented; frozen encoders may not generalize to MIMIC-IV note styles.
- *Impact:* Catastrophic — invalidates SQ-2, SQ-3, SQ-4, and the primary F1 claim.
- *Mitigation:* (a) Evaluate multiple bi-encoders (BioBERT, ClinicalBERT, MedCPT) in SQ-1 before committing; (b) implement query expansion with clinical synonym dictionaries via scispaCy as a retrieval augmentation fallback; (c) define a minimum acceptable Recall@10 threshold (≥ 0.65) as a go/no-go gate before proceeding to SQ-2.

**R-2 — Temporal Annotation Sparsity in MIMIC-IV Notes**
- *Description:* Many clinical notes in MIMIC-IV lack explicit temporal markers or use relative time expressions ("last month," "prior to admission") that are difficult to anchor to surgery dates without additional context. This may make the 30-day temporal scoping window unenforceable for a substantial fraction of notes.
- *Probability:* Medium-High — MIMIC-IV notes are known to have variable documentation quality across note types.
- *Impact:* High — undermines the temporal scoping novelty claim and the active/resolved discrimination case studies.
- *Mitigation:* (a) Restrict the temporal scoping evaluation to note types with higher temporal annotation density (e.g., preoperative assessment notes, anesthesia notes) rather than all note types; (b) treat implicit temporality as a separate failure category in the hallucination taxonomy (SQ-4); (c) scope the temporal precision claim conservatively in the paper.

---

### 🟡 Medium Severity Risks

**R-3 — Elixhauser ICD Ground Truth Label Noise**
- *Description:* ICD-10 codes in MIMIC-IV are assigned for billing purposes and may not accurately reflect the clinical comorbidity status at the time of surgery. Coding lag, upcoding, and omission introduce systematic noise into the ground truth, potentially suppressing F1 scores in ways unrelated to model quality.
- *Probability:* Medium — ICD coding noise is a known limitation in clinical NLP literature.
- *Impact:* Medium — may prevent reaching the ≥ 0.80 F1 threshold and complicate interpretation of results.
- *Mitigation:* (a) Apply Elixhauser coding algorithms (e.g., HCUP SAS macros adapted for ICD-10) as a preprocessing step to reduce coding inconsistencies; (b) report confidence intervals alongside point estimates; (c) include a dedicated subsection in the paper discussing ground truth limitations as a contribution to methodological transparency.

**R-4 — Hallucination Scoring Methodology Validity**
- *Description:* The ≥ 75% faithfulness target relies on an automated attribution scoring mechanism whose validity for clinical comorbidity claims has not been established. Token overlap or BERTScore metrics may not capture clinically meaningful faithfulness (e.g., a paraphrase of a retrieved passage may score low on overlap but be clinically faithful).
- *Probability:* Medium — automated faithfulness metrics are known to be imperfect proxies for human judgment.
- *Impact:* Medium — undermines the faithfulness contribution claim; may require expensive human annotation to validate.
- *Mitigation:* (a) Conduct a small human annotation study (≥ 50 generated summaries rated by a clinical annotator or domain expert) to validate the automated metric against human judgment; (b) report Pearson/Spearman correlation between automated and human scores; (c) frame the faithfulness metric as a "practical approximation" with documented limitations rather than a ground truth measure.

**R-5 — Compute Budget Overrun for Generative Decoder**
- *Description:* Even with 4-bit quantization, a 7B-parameter generative decoder may exceed the 40GB A100 memory budget when combined with FAISS retrieval, graph re-ranking, and batch inference over MIMIC-IV surgical cohort size.
- *Probability:* Low-Medium — depends on cohort size and batch configuration.
- *Impact:* Medium — may require reducing model size (e.g., to 3B parameters) or switching to an extractive rather than abstractive generation strategy, weakening the generative summarization claim.
- *Mitigation:* (a) Profile memory usage in Week 3 (baseline pipeline construction) before committing to a generative architecture; (b) prepare a fallback extractive summarization variant (passage extraction + template-based assembly) that preserves the retrieval novelty while eliminating the generative memory bottleneck; (c) document the compute constraint explicitly in the paper's reproducibility section.

---

### 🟢 Low Severity / Manageable Risks

**R-6 — MIMIC-IV Data Access Delay**
- *Description:* PhysioNet credentialing and data use agreement approval may introduce a 1–3 week delay at project start.
- *Mitigation:* Initiate credentialing immediately; use publicly available MIMIC-III demo data or synthetic clinical notes for pipeline prototyping during the waiting period.

**R-7 — Comorbidity Co-occurrence Graph Sparsity for Rare Elixhauser Categories**
- *Description:* Some of the 5–8 target Elixhauser categories may have sparse co-occurrence edges in published statistics, limiting graph re-ranking signal.
- *Mitigation:* Supplement published co-occurrence statistics with data-driven edge weights computed from the MIMIC-IV ICD training split; treat graph sparsity as a documented limitation and exclude categories with fewer than a defined minimum edge count from the graph re-ranking ablation.

**R-8 — Benchmark Claim Inflation (Stage 01 Unverified Estimates)**
- *Description:* Per the Stage 01 draft note, SOTA claims and benchmark characterizations in the research goal are LLM-generated estimates and have not been verified against the literature.
- *Mitigation:* Conduct a systematic literature search (ACL Anthology, PubMed, AMIA proceedings) in Weeks 1–2 to verify all