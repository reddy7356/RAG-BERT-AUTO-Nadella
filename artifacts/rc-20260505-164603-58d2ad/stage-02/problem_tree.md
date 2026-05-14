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
- HNSW (available in pgvector 0.5+) vs. IVFFlat: HNSW offers lower query latency with higher build cost and memory; IVFFlat offers faster builds but requires tuning `lists` parameter. Which performs better on ~50K 768-dim vectors for clinical retrieval?
- What HNSW parameters (`m`, `ef_construction`, `ef_search`) optimize the latency-recall Pareto frontier for this workload?

**3b. Neon Serverless Behavior:**
- What is the cold-start latency penalty of Neon's serverless architecture (estimated: 100–500ms, unverified) and how does it affect p95 measurements?
- Does Neon's connection pooling behavior under 10 concurrent users require PgBouncer or application-level pooling?
- Can Neon's branching feature be operationalized for experiment-isolated database states, enabling reproducible ablation runs?

**3c. Flask Server Design:**
- Is synchronous Flask (with threading) sufficient for 10 concurrent users at the target latency, or does async (Flask + asyncpg) provide measurable benefit?
- What caching strategy (in-memory LRU on embedding vectors vs. query result caching) achieves meaningful cache hit rates on realistic clinical query distributions?
- How should `GET /api/system_stats` aggregate real-time metrics (query count, rolling average latency, cache hit rate, vector index size) without introducing measurement overhead that distorts the metrics being measured?

**Deliverables:**
- Flask server implementation with all three endpoints
- pgvector schema with HNSW and IVFFlat index variants
- Load test results (locust/k6): p50/p95/p99 latency, throughput (queries/sec), error rate
- Latency breakdown by component (embedding lookup, vector search, response serialization)
- Comparative table: pgvector HNSW vs. IVFFlat vs. (optionally) Pinecone/Weaviate

---

### SQ-4 · Evaluation Harness, Reproducibility Infrastructure & Generalizability Validation
**Can the retrieval quality and system performance results be reproducibly measured, externally validated on secondary benchmarks, and packaged as a community-reusable research artifact?**

**Elaboration:**
This sub-question addresses the meta-scientific layer — ensuring results are not artifacts of evaluation design choices and that the system can be reproduced independently. It also validates that ClinicalBERT embeddings generalize beyond MIMIC-III.

**4a. Evaluation Harness Design:**
- Are the 500 held-out queries genuinely held out (no embedding-time data leakage from the index corpus)?
- Is the Jaccard ≥ 0.5 relevance threshold for ICD-9 label overlap clinically meaningful, or does it introduce systematic bias toward patients with high comorbidity burden (who have more ICD-9 codes and thus higher Jaccard scores with any match)?
- How sensitive are Precision@k and NDCG@10 results to the choice of k and the relevance threshold? (Sensitivity analysis needed)

**4b. Secondary Benchmark Validation:**
- Do ClinicalBERT embeddings generated in this pipeline achieve competitive Precision@5 and MRR on MedQA or BioASQ subsets, validating that the system is not overfit to MIMIC-III's specific note style?
- What is the performance gap between the MIMIC-III-optimized system and a general clinical IR baseline on these secondary benchmarks?

**4c. Reproducibility Packaging:**
- Does the Docker Compose setup + Neon schema migration scripts enable a credentialed MIMIC-III user to reproduce all results within a defined time budget (target: < 8 hours end-to-end)?
- Are all stochastic elements (HNSW index construction, embedding batch ordering) seeded for deterministic reproduction?
- Does the Neon branching strategy provide genuinely isolated experimental states, or do shared compute resources introduce cross-experiment contamination?

**Deliverables:**
- `pytest` test suite for all three endpoints (unit + integration)
- Evaluation harness with configurable k and relevance threshold
- Sensitivity analysis tables for evaluation design choices
- Secondary benchmark results (MedQA/BioASQ subset)
- Docker Compose + migration scripts with reproduction time estimate
- Public GitHub repository with reproducibility checklist

---

## Priority Ranking

| Rank | Sub-question | Priority | Justification | Blocking Dependency |
|------|-------------|----------|---------------|---------------------|
| **1** | **SQ-1** — Data Pipeline & Corpus Construction | 🔴 **Critical / Immediate** | All subsequent sub-questions are blocked without a validated corpus. Evaluation set construction determines what "success" means for the entire project. MIMIC-III access approval (~2 weeks) must be initiated on Day 1. | None — initiates the dependency chain |
| **2** | **SQ-2** — Embedding Quality & Ablation | 🟠 **High / Week 1–3** | Embedding choice directly determines both retrieval quality (the ML contribution) and storage requirements (768-dim × 50K vectors = ~150M floats). Must be resolved before index construction. Ablation design must be finalized before any vectors are written to Neon to avoid costly re-embedding. | Requires SQ-1 corpus output |
| **3** | **SQ-3** — Production Architecture & Latency | 🟡 **High / Week 3–6** | The systems contribution — latency profiling, index strategy comparison, Neon behavior characterization — requires finalized embeddings in the database. However, Flask skeleton and Neon schema can be developed in parallel with SQ-2. | Requires SQ-2 embeddings; Flask scaffolding parallelizable |
| **4** | **SQ-4** — Evaluation Harness & Reproducibility | 🟢 **Medium / Week 5–8** | Evaluation harness design should be specified early (to prevent leakage), but execution and packaging occur last. Secondary benchmark validation and Docker packaging are the final integration tasks. Reproducibility infrastructure is a publication prerequisite but not a system prerequisite. | Requires SQ-1 held-out set design (early); full execution requires SQ-3 completion |

**Dependency Graph:**
```
SQ-1 (Data) ──► SQ-2 (Embeddings) ──► SQ-3 (System) ──► SQ-4 (Evaluation)
                                  │                          ▲
                                  └──────────────────────────┘
                              (Evaluation set design specified at SQ-1/SQ-2 boundary)
```

**Parallelization Opportunities:**
- Flask server scaffolding (SQ-3) can begin in Week 2 using synthetic vectors while SQ-2 embedding generation runs
- Docker Compose and Neon schema migrations (SQ-4) can be drafted in Week 3
- MIMIC-III access approval (SQ-1) must be initiated before any technical work to avoid blocking the critical path

---

## Risks

### 🔴 Critical Risks (Project-Threatening)

| Risk | Sub-question Affected | Probability | Impact | Mitigation |
|------|----------------------|-------------|--------|------------|
| **MIMIC-III access delay or denial** | SQ-1 | Medium (15–30%) | Critical — blocks entire project | Apply for PhysioNet access on Day 0; prepare MIMIC-III demo dataset (publicly available subset) as fallback for development; identify co-investigator with existing access |
| **Insufficient preoperative note density in MIMIC-III** | SQ-1 | Medium (20–35%) | Critical — if <5K preoperative notes exist with ICD-9 alignment, evaluation set cannot reach 500 queries | Pre-validate corpus size using published MIMIC-III statistics before committing to scope; define fallback to "surgical admission notes" if preoperative-specific notes are too sparse |
| **ClinicalBERT shows no measurable advantage over general BERT** | SQ-2 | Medium (25–40%) | High — undermines the core scientific claim; paper becomes a null result | Frame null result as a contribution (domain specialization does not generalize to structured comorbidity retrieval); include BioBERT as intermediate comparison; pre-register hypothesis to prevent p-hacking |
| **Neon free tier storage/connection limits block production testing** | SQ-3 | Medium (20–30%) | High — 3GB limit may be insufficient for 50K × 768-dim vectors (~150MB) + indexes (~2–5x overhead) | Calculate exact storage before committing: 50K × 768 × 4 bytes = ~150MB raw, HNSW index ~3–10x = up to 1.5GB; upgrade to Neon paid tier (~$19/mo) if needed; alternatively reduce corpus to 20K records |

### 🟠 High Risks (Significant Impact on Results)

| Risk | Sub-question Affected | Probability | Impact | Mitigation |
|------|----------------------|-------------|--------|------------|
| **Neon cold-start latency violates p95 ≤ 800ms target** | SQ-3 | High (40–60%) | High — invalidates latency claims; requires architectural revision | Implement connection warming via health-check keepalives; measure and report cold-start separately from warm-query latency; reframe as "characterizing cold-start penalty" rather than hiding it |
| **ICD-9 Jaccard relevance metric introduces systematic bias** | SQ-1, SQ-4 | Medium (30–45%) | High — evaluation results may not reflect clinical utility | Conduct sensitivity analysis with Jaccard thresholds 0.3, 0.5, 0.7; consider secondary relevance metric (e.g., CCS category overlap); consult clinical collaborator for face validity check on 50 sample judgments |
| **512-token truncation causes systematic information loss in long preoperative notes** | SQ-2 | High (50–70%) | Medium-High — embedding quality degraded for complex comorbidity cases (high note length correlates with high comorbidity burden, exactly the cases that matter most) | Benchmark three chunking strategies (first-512, sliding window with mean pooling, clinical section extraction); report per-strategy results; adopt best-performing strategy as primary |
| **Flask synchronous threading insufficient for 10 concurrent users** | SQ-3 | Medium (25–40%) | Medium — p95 target missed; requires async rewrite mid-project | Build async-ready architecture from Week 3 using Flask + gevent or migrate to FastAPI if latency targets are missed; load test early (Week 4) to detect before Week 6 |

### 🟡 Medium Risks (Manageable with Planning)

| Risk | Sub-question Affected | Probability | Impact | Mitigation |
|------|----------------------|-------------|--------|------------|
| **MIMIC-III data use agreement prevents sharing embeddings publicly** | SQ-4 | Certain (100%) | Medium — limits reproducibility for non-credentialed researchers | Share only code + schema + synthetic example vectors; provide clear reproduction instructions for credentialed users; this is standard practice and not a publication blocker |
| **Secondary benchmark (MedQA/BioASQ) performance is poor** | SQ-4 | Medium (30–45%) | Medium — generalizability claim weakened | Scope secondary benchmarks as "exploratory" rather than primary claims; focus paper on MIMIC-III results as the core contribution |
| **HNSW index build time exceeds compute budget** | SQ-3 | Low (10–