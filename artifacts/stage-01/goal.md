> **Note (Stage 01 — unverified draft):** Benchmark names and SOTA claims in this file are LLM-generated estimates. They will be verified during the literature search stage.

# SMART Research Goal: RAG-BERT Clinical Insight Bot for Preoperative Comorbidity Retrieval

---

## **Topic**
Automated retrieval and synthesis of preoperative comorbidity information from unstructured clinical narratives using Retrieval-Augmented Generation (RAG) combined with domain-adapted BERT-family models (RAG-BERT, Project: Nadella).

---

## **Novel Angle**

### What has NOT been well-studied?
While BERT-based models have been applied broadly to clinical NLP (named entity recognition, ICD coding, discharge summarization), and RAG frameworks have gained traction in open-domain QA, **the intersection of RAG with comorbidity-aware preoperative risk stratification from fragmented, multi-document EHR narratives remains largely unexplored**. Specifically:

1. **Comorbidity co-occurrence graph-guided retrieval**: Existing RAG pipelines treat retrieved chunks as independent. No work has systematically exploited *known clinical comorbidity co-occurrence structure* (e.g., diabetes → CKD → cardiovascular risk chains) to **re-rank and filter retrieved evidence** before generation — a gap distinct from generic dense retrieval.

2. **Preoperative temporal specificity**: Most clinical NLP work retrieves *any* mention of a condition. Preoperative assessment demands *temporally scoped* retrieval — conditions active *at the time of surgery*, not historical resolved conditions. This temporal grounding in RAG for surgical risk has not been systematically addressed.

3. **Hallucination auditing in high-stakes surgical contexts**: General RAG hallucination mitigation is studied, but domain-specific faithfulness scoring against structured comorbidity ontologies (e.g., Elixhauser, Charlson) as a post-retrieval verification layer is novel in the surgical NLP context.

### Why is this timely?
- The clinical NLP community is actively moving from fine-tuned classifiers toward **generative retrieval pipelines** following the success of RAG in general QA, but clinical adoption lags due to trust and faithfulness concerns.
- Recent advances in **biomedical dense retrievers** (domain-adapted bi-encoders trained on PubMed/MIMIC corpora) make high-quality clinical retrieval feasible without massive compute.
- Regulatory and institutional pressure for **explainable preoperative AI** creates demand for systems that can cite specific EHR passages — exactly what RAG enables.
- The availability of **MIMIC-IV** (with structured preoperative notes and linked surgical outcomes) creates a new evaluation opportunity that did not exist at scale until recently.

### How does this differ from standard approaches?
| Dimension | Standard Approach | This Work |
|---|---|---|
| Retrieval | Flat dense retrieval over all notes | Comorbidity co-occurrence graph re-ranking |
| Temporal scope | All historical mentions | Surgery-date-anchored temporal window |
| Faithfulness | None or generic | Elixhauser/Charlson ontology verification |
| Output | Classification label | Cited, traceable comorbidity summary |

---

## **Scope**
Focused on a **single surgical cohort** (e.g., elective cardiac or orthopedic surgery) within MIMIC-IV, targeting **5–8 Elixhauser comorbidity categories**, using a RAG pipeline built on a frozen biomedical BERT retriever + a lightweight generative decoder, evaluated against structured comorbidity ground truth extracted from ICD codes.

---

## **SMART Goal**

| Criterion | Detail |
|---|---|
| **Specific** | Build and evaluate a RAG-BERT pipeline (Project Nadella) that retrieves preoperative comorbidity evidence from unstructured clinical notes, re-ranks chunks using a comorbidity co-occurrence graph, applies temporal scoping to the 30-day preoperative window, and generates cited comorbidity summaries verified against Elixhauser ontology labels |
| **Measurable** | Achieve ≥ 0.80 macro-F1 on comorbidity presence/absence classification across 5 target categories; achieve ≥ 75% faithfulness score (passage citation overlap) measured by automated attribution scoring; compare against a flat-RAG baseline and a fine-tuned BERT classifier baseline |
| **Achievable** | Uses MIMIC-IV (publicly available with credentialing); retriever is a frozen pre-trained biomedical bi-encoder (no full fine-tuning required); graph construction uses published Elixhauser co-occurrence statistics; fits on a single A100/V100 GPU within 6–8 hours of inference + lightweight fine-tuning |
| **Relevant** | Directly addresses preoperative risk assessment automation, a high-value clinical NLP application with clear translational impact and active publication interest at venues such as EMNLP Clinical NLP, AMIA, and CHIL |
| **Time-bound** | Completed within **12 weeks**: Weeks 1–2 data prep, Weeks 3–5 baseline RAG-BERT pipeline, Weeks 6–8 graph re-ranking + temporal scoping, Weeks 9–10 faithfulness evaluation, Weeks 11–12 ablation study + paper writing |

---

## **Constraints**

| Resource | Constraint |
|---|---|
| **Compute** | Single GPU (A100 40GB or V100 32GB); no multi-node training |
| **Data** | MIMIC-IV (PhysioNet credentialed access required; de-identified); no proprietary EHR data |
| **Models** | Frozen or LoRA-adapted biomedical BERT variants (e.g., BioBERT, ClinicalBERT family); lightweight generative decoder (≤ 7B parameters, 4-bit quantized if needed) |
| **Tools** | HuggingFace Transformers, LangChain/LlamaIndex for RAG orchestration, FAISS for vector indexing, NetworkX for comorbidity graph, Python clinical NLP libraries (medspaCy, scispaCy) |
| **Time** | 12-week project window |
| **Regulatory** | Must comply with MIMIC data use agreement; no patient re-identification |

---

## **Success Criteria**

Results would be considered **publishable at a quality threshold of 4.0+** if:

1. **Primary metric**: Macro-F1 ≥ 0.80 on comorbidity classification, **statistically significantly outperforming** both (a) a flat-RAG baseline and (b) a standard fine-tuned ClinicalBERT classifier — demonstrating that graph-guided re-ranking and temporal scoping add measurable value.

2. **Faithfulness**: ≥ 75% of generated comorbidity claims are traceable to a retrieved source passage (automated attribution scoring), demonstrating the system's explainability advantage over black-box classifiers.

3. **Ablation study**: Demonstrates the **independent contribution** of (a) comorbidity co-occurrence graph re-ranking and (b) temporal window scoping — isolating the novel components.

4. **Qualitative analysis**: ≥ 3 case studies showing the system correctly resolves *resolved vs. active* comorbidities that a flat-retrieval baseline fails on — a compelling clinical narrative.

5. **Scope of novelty**: The paper makes a clear contribution claim that no prior work has combined comorbidity co-occurrence graph re-ranking with temporally scoped RAG for preoperative risk — supported by a literature review section.

---

## **Benchmark**

| Field | Detail |
|---|---|
| **Name** | MIMIC-IV Clinical Notes + ICD-10 Comorbidity Labels |
| **Source** | PhysioNet / MIMIC-IV (Johnson et al., MIT Laboratory for Computational Physiology) |
| **Ground Truth** | Elixhauser Comorbidity Index categories derived from ICD-10 codes linked to surgical admissions |
| **Primary Metrics** | Macro-F1, Precision, Recall per comorbidity category; Attribution Faithfulness Score (passage overlap) |
| **Secondary Metrics** | Temporal precision (active vs. historical condition discrimination); Retrieval MRR@5 for comorbidity-relevant passages |
| **SOTA Tracking** | Active but fragmented — clinical comorbidity extraction benchmarks lack a single canonical leaderboard; this work would contribute a reproducible evaluation protocol as a secondary contribution |

---

## **Generated**
`2025-07-14T00:00:00Z` — Timestamp reflects planning date; literature search and SOTA verification to follow in subsequent project phases.