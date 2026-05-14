---
created: '2026-05-05T16:49:21+00:00'
evidence:
- stage-03/search_plan.yaml
- stage-03/sources.json
- stage-03/queries.json
id: search_strategy-rc-20260505-164603-58d2ad
run_id: rc-20260505-164603-58d2ad
stage: 03-search_strategy
tags:
- search_strategy
- stage-03
- run-rc-20260
title: 'Stage 03: Search Strategy'
---

# Stage 03: Search Strategy

deduplication:
  fuzzy_threshold: 0.9
  method: title_doi_hash
filters:
  language:
  - en
  min_year: 2020
  peer_review_preferred: true
generated: '2026-05-05T16:49:21+00:00'
search_strategies:
- max_results_per_query: 60
  name: keyword_core
  queries:
  - Build a production Flask RAG server
  - GET /api/health
  - GET /api/system_stats endpoints for preoperative comorbidity
  - build production
  - production flask
  sources:
  - arxiv
  - semantic_scholar
  - openreview
- depth: 1
  name: backward_forward_citation
  queries:
  - flask server
  - server port
  sources:
  - semantic_scholar
  - google_scholar
topic: Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings
  and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health,
  GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III
  cases.


{
  "sources": [
    {
      "id": "arxiv",
      "name": "arXiv",
      "type": "api",
      "url": "https://export.arxiv.org/api/query",
      "status": "available",
      "query": "Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health, GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III cases.",
      "verified_at": "2026-05-05T16:49:21+00:00"
    },
    {
      "id": "semantic_scholar",
      "name": "Semantic Scholar",
      "type": "api",
      "url": "https://api.semanticscholar.org/graph/v1/paper/search",
      "status": "available",
      "query": "Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health, GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III cases.",
      "verified_at": "2026-05-05T16:49:21+00:00"
    }
  ],
  "count": 2,
  "generated": "2026-05-05T16:49:21+00:00"
}

{
  "queries": [
    "Build a production Flask RAG server",
    "GET /api/health",
    "GET /api/system_stats endpoints for preoperative comorbidity",
    "build production",
    "production flask",
    "flask server",
    "server port"
  ],
  "year_min": 2020
}