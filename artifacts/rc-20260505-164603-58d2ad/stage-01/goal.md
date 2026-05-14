> **Note (Stage 01 — unverified draft):** Benchmark names and SOTA claims in this file are LLM-generated estimates. They will be verified during the literature search stage.

# SMART Research Goal: RAG-BERT(Nadella)

---

## **Topic**
Clinical Retrieval-Augmented Generation with Domain-Specific Embeddings for Preoperative Comorbidity Risk Stratification

---

## **Novel Angle**

### What Has NOT Been Well-Studied?

While Retrieval-Augmented Generation (RAG) systems have proliferated in general-domain NLP and even broad clinical NLP, **the intersection of three specific underexplored dimensions remains largely unaddressed**:

1. **Preoperative comorbidity retrieval as a structured RAG task**: Most clinical RAG work targets discharge summaries, radiology reports, or general Q&A. Preoperative risk stratification — which requires *temporally-ordered*, *multi-comorbidity-aware* retrieval from historical cases — has not been formalized as a RAG benchmark task. The clinical reasoning chain (e.g., "retrieve cases with similar ASA scores + cardiac history before retrieving the comorbidity narrative") differs fundamentally from single-hop retrieval.

2. **ClinicalBERT embeddings in pgvector-backed production pipelines**: Existing work benchmarks embedding quality in isolation or uses general-purpose encoders (e.g., `text-embedding-ada-002`) in RAG pipelines. The **systematic effect of domain-specialized embeddings (ClinicalBERT vs. BioBERT vs. general BERT) on retrieval fidelity within a vector-database-backed production architecture** — specifically measured at the comorbidity retrieval level — is unstudied in a reproducible, deployable system.

3. **Serverless PostgreSQL (Neon) + pgvector for real-time clinical RAG latency profiling**: The emergence of serverless Postgres backends (Neon, Supabase) with native `pgvector` support creates a new deployment paradigm. No published work has characterized the **latency-recall tradeoff** of this stack under realistic clinical query loads, nor compared it against managed vector databases (Pinecone, Weaviate) for MIMIC-III-scale data.

### Why Is This Timely?
- The FDA and ONC are actively pushing for AI-assisted clinical decision support interoperability (post-2023 HTI-1 rule), making deployable, auditable RAG servers a near-term clinical need.
- `pgvector` 0.5+ introduced HNSW indexing (late 2023), enabling approximate nearest-neighbor search at production scale within Postgres — a capability that did not exist when most clinical embedding papers were written.
- Neon's serverless branching model (2023–2024) enables reproducible, isolated database states per experiment — a novel affordance for ML research reproducibility.

### How Does This Differ From Standard Approaches?
Standard clinical NLP RAG work: (a) uses proprietary APIs, (b) evaluates on general clinical Q&A benchmarks, (c) does not expose production endpoints, and (d) does not measure system-level metrics (latency, throughput, cold-start). This work treats the **production system itself as the research artifact**, measuring both ML quality (retrieval precision) and systems quality (p95 latency, cache hit rate) simultaneously.

---

## **Scope**

Focused on a single, well-bounded contribution:

> **Design, implement, and evaluate a production Flask RAG server** that uses ClinicalBERT embeddings stored in Neon PostgreSQL with pgvector to retrieve preoperative comorbidity cases from MIMIC-III, measuring both retrieval quality and real-time system performance across three REST endpoints.

The paper scope excludes: LLM generation quality (retrieval only), fine-tuning ClinicalBERT, and multi-modal data. It is a **systems + retrieval quality** paper.

---

## **SMART Goal**

| Dimension | Detail |
|-----------|--------|
| **Specific** | Build and evaluate a Flask RAG server (port 5557) with `POST /api/medical_query`, `GET /api/health`, `GET /api/system_stats` endpoints; embed MIMIC-III preoperative notes using ClinicalBERT; store vectors in Neon PostgreSQL via pgvector; measure retrieval precision@k and system latency |
| **Measurable** | Achieve ≥0.75 Precision@5 on comorbidity retrieval; p95 query latency ≤800ms under 10 concurrent users; system uptime ≥99% during 1-hour load test; `GET /api/health` returns 200 in ≤50ms |
| **Achievable** | MIMIC-III access via PhysioNet (free academic); ClinicalBERT via HuggingFace; Neon free tier (3GB storage); Flask + pgvector stack runnable on single GPU (A100 or T4) for embedding generation; inference CPU-only |
| **Relevant** | Directly addresses the gap in deployable, domain-specialized clinical RAG systems with measurable production characteristics; aligns with clinical AI deployment research trends |
| **Time-bound** | 8-week timeline: Weeks 1–2 (data pipeline + embedding); Weeks 3–4 (Flask server + pgvector integration); Weeks 5–6 (evaluation harness + load testing); Weeks 7–8 (ablations + write-up) |

---

## **Constraints**

### Compute Budget
- **Embedding generation**: Single GPU (NVIDIA T4 or A100, 16GB VRAM) — ClinicalBERT inference over MIMIC-III preoperative notes (~50K records estimated); estimated 2–4 hours
- **Inference/serving**: CPU-only Flask server; no GPU required at query time
- **Database**: Neon PostgreSQL free tier (3GB vector storage); HNSW index on `pgvector`

### Available Tools
- `transformers` (HuggingFace) for ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`)
- `Flask` + `psycopg2`/`asyncpg` for server
- `pgvector` Python client
- `Neon` serverless PostgreSQL (branching for experiment isolation)
- `locust` or `k6` for load testing
- `pytest` for endpoint unit testing

### Data Access
- **MIMIC-III**: Requires PhysioNet credentialed access (free, ~2-week approval); specifically `NOTEEVENTS` table filtered to preoperative/anesthesia notes and `DIAGNOSES_ICD` for comorbidity labels
- **No proprietary data required**

### Known Risks
- MIMIC-III data use agreement restricts public sharing of raw embeddings (mitigated by sharing only code + schema)
- Neon free tier connection limits may require connection pooling (PgBouncer)

---

## **Success Criteria**

### Publishable Results Would Include:

| Criterion | Target |
|-----------|--------|
| **Retrieval Quality** | Precision@5 ≥ 0.75 and NDCG@10 ≥ 0.70 on held-out preoperative comorbidity queries |
| **Embedding Ablation** | ClinicalBERT demonstrably outperforms general BERT and TF-IDF baseline by ≥5% Precision@5 (justifies domain specialization) |
| **Latency Profile** | p50 ≤ 300ms, p95 ≤ 800ms for `POST /api/medical_query` under realistic load |
| **System Stats Endpoint** | `GET /api/system_stats` returns meaningful real-time metrics (query count, avg latency, cache hit rate, vector index size) |
| **Reproducibility** | Full Docker Compose setup + Neon schema migration scripts publicly available |
| **Novelty Validation** | Quantitative comparison of pgvector HNSW vs. IVFFlat index strategies on this clinical workload |

### Venue Targets
- **Primary**: AMIA Annual Symposium, ACL BioNLP Workshop, EMNLP (Systems Track)
- **Secondary**: arXiv preprint (cs.IR + cs.CL) for immediate community impact

---

## **Benchmark**

### Primary Benchmark
| Field | Detail |
|-------|--------|
| **Name** | MIMIC-III Preoperative Comorbidity Retrieval (custom evaluation set) |
| **Source** | MIMIC-III Clinical Database (PhysioNet), `NOTEEVENTS` + `DIAGNOSES_ICD` tables |
| **Construction** | ~500 held-out preoperative note queries with ground-truth comorbidity ICD-9 label sets; relevance judged by ICD-9 overlap (Jaccard ≥ 0.5 = relevant) |
| **Primary Metrics** | Precision@k (k=1,5,10), NDCG@10, Mean Reciprocal Rank (MRR) |
| **Secondary Metrics** | Query latency (p50/p95/p99), throughput (queries/sec), index build time, cold-start latency (Neon serverless) |
| **SOTA Tracking** | No established SOTA on this exact task — this work establishes the first reproducible baseline, which is itself a contribution |

### Secondary Benchmark (Validation)
| Field | Detail |
|-------|--------|
| **Name** | MedQA / BioASQ (subset) |
| **Purpose** | Validate that ClinicalBERT embeddings generalize beyond MIMIC-III to standard clinical IR benchmarks |
| **Metrics** | Precision@5, MRR |

---

## **Generated**
`2025-07-14T00:00:00Z` — RAG-BERT(Nadella) Project Initialization

---

> **Reviewer Pre-emption**: A skeptical reviewer might ask *"Isn't this just a systems engineering paper?"* The rebuttal: the **core scientific contribution** is the first systematic measurement of domain-specialized embedding quality (ClinicalBERT) within a serverless vector database architecture on a clinically meaningful retrieval task, with an ablation that isolates the effect of embedding choice from architecture choice — a decomposition not present in any existing clinical RAG paper.