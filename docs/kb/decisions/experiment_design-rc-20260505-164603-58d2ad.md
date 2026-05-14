---
created: '2026-05-05T17:09:44+00:00'
evidence:
- stage-09/exp_plan.yaml
id: experiment_design-rc-20260505-164603-58d2ad
run_id: rc-20260505-164603-58d2ad
stage: 09-experiment_design
tags:
- experiment_design
- stage-09
- run-rc-20260
title: 'Stage 09: Experiment Design'
---

# Stage 09: Experiment Design

ablations:
- Compare HNSW vs IVFFlat pgvector index types on retrieval latency and recall@10
- 'Ablate embedding dimensionality: full 768-dim vs PCA-reduced 256-dim ClinicalBERT
  vectors'
baselines:
- Full Fine-Tuning
- LoRA
compute_budget:
- 'ClinicalBERT embedding inference: 1x NVIDIA T4 GPU instance at $0.35/hour for batch
  ingestion'
- 'Neon PostgreSQL Pro tier: $69/month for 10GB storage and 1000 compute hours'
- 'Flask production server: 2x vCPU 8GB RAM cloud instance at $40/month on port 5557'
- 'Redis cache instance: 1GB managed Redis at $15/month for embedding query caching'
- 'MIMIC-III embedding preprocessing: estimated 8 GPU-hours at $2.80 total one-time
  cost'
- 'Load testing infrastructure: 4-hour burst compute for 100-user concurrent simulation
  at $5'
- 'Total monthly operational budget: approximately $130/month for production RAG deployment'
- 'Development and staging environment: 50% of production cost at $65/month additional'
- 'Monitoring stack (Prometheus plus Grafana): $20/month for metrics on all three
  endpoints'
datasets:
- MMLU
- HellaSwag
metrics:
- Retrieval Recall@k (k=5,10) for relevant comorbidity cases from MIMIC-III corpus
- Mean Reciprocal Rank (MRR) for preoperative comorbidity document ranking
- API endpoint P50 and P95 latency in milliseconds under simulated clinical load
- Comorbidity identification F1 score compared to ICD-9 ground truth labels
- PostgreSQL pgvector query throughput in queries-per-second on Neon serverless
- ClinicalBERT embedding inference latency on CPU vs GPU in milliseconds per note
- System uptime and availability percentage across 30-day production deployment
- Redis cache hit rate percentage for repeated comorbidity query patterns
- NDCG@10 for ranked retrieval of preoperative risk factor documentation
objectives:
- Achieve sub-200ms P95 latency on POST /api/medical_query for clinical workflow integration
- Maintain 99.9% uptime on Flask server port 5557 for production hospital deployment
- Retrieve top-10 relevant MIMIC-III preoperative cases with Recall@10 greater than
  0.85
- Support concurrent load of 50 simultaneous clinician queries without degradation
- Ensure HIPAA-compliant data handling with encrypted Neon PostgreSQL connections
  via SSL
- Reduce comorbidity identification time from 15 minutes manual review to under 30
  seconds
- Provide explainable retrieval results with similarity scores and source note citations
- Enable zero-downtime deployment updates using blue-green strategy on port 5557
proposed_methods:
- Deploy ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT) for domain-specific clinical
  text embeddings
- Neon PostgreSQL serverless instance with pgvector extension for 768-dimensional
  vector storage
- Flask production server on port 5557 with Gunicorn WSGI and 4 worker processes
- POST /api/medical_query endpoint accepting JSON with patient_notes and comorbidity_filters
  fields
risks:
- Neon PostgreSQL cold-start latency on serverless tier causing P95 spike above 500ms
- ClinicalBERT model loading time of 2-4 seconds causing Flask startup delays
- MIMIC-III data access requires PhysioNet credentialing with 2-4 week approval timeline
- pgvector HNSW index memory consumption scaling to 4GB+ for 52K clinical note embeddings
- HIPAA compliance risk if patient identifiers inadvertently stored in vector metadata
- ClinicalBERT GPU memory requirements 4GB VRAM conflicting with shared inference
  servers
- Neon free tier connection limits of 100 concurrent connections insufficient for
  production
- Flask GIL limitations under CPU-bound embedding workloads requiring multiprocessing
  workaround
- Vector index rebuild time of 30+ minutes when adding new MIMIC-III note batches
- LLM hallucination risk in RAG responses for critical preoperative comorbidity decisions
topic: Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings
  and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health,
  GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III
  cases.
