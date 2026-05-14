# Experiment Specification

## Topic
Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health, GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III cases.

## Project Structure
Multi-file experiment project with 2 file(s): `embeddings.py`, `main.py`

## Entry Point
`main.py` — executed directly via sandbox

## Outputs
- `main.py` emits metric lines in `name: value` format
- Primary metric key: `primary_metric`

## Topic-Experiment Alignment
MISALIGNED: The research topic specifies building a production Flask RAG server on port 5557 with ClinicalBERT embeddings, Neon PostgreSQL pgvector, and three specific API endpoints (POST /api/medical_query, GET /api/health, GET /api/system_stats) for preoperative comorbidity retrieval from MIMIC-III cases. However, main.py contains only a synthetic MIMIC-III-like data generator — it has no Flask application, no server setup, no port binding, no API endpoints, no database connection, and no RAG pipeline. The embeddings.py file shows ClinicalBERT embedding classes (which are relevant), but there is no evidence of: (1) a Flask app instantiation, (2) route definitions for the three required endpoints, (3) Neon PostgreSQL/pgvector integration, (4) a retrieval-augmented generation pipeline, or (5) any server configuration. The code as presented implements only the data generation component, which would be a preprocessing step, not the core experiment described in the research topic.

## Constraints
- Time budget per run: 1800s
- Max iterations: 5
- Self-contained execution (no external data, no network)
- Validated: Code validation passed.

## Generated
2026-05-05T17:35:09+00:00
