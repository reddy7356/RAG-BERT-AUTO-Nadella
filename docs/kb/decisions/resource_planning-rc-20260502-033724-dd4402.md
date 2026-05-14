---
created: '2026-05-02T04:24:59+00:00'
evidence:
- stage-11/schedule.json
id: resource_planning-rc-20260502-033724-dd4402
run_id: rc-20260502-033724-dd4402
stage: 11-resource_planning
tags:
- resource_planning
- stage-11
- run-rc-20260
title: 'Stage 11: Resource Planning'
---

# Stage 11: Resource Planning

{
  "tasks": [
    {
      "id": "T01",
      "name": "Dataset Preparation: MMLU, Alpaca, HellaSwag ingestion and preprocessing",
      "depends_on": [],
      "gpu_count": 0,
      "estimated_minutes": 120,
      "priority": 1
    },
    {
      "id": "T02",
      "name": "FAISS Index Construction over clinical notes (CPU-based, 1M document chunks ~50GB)",
      "depends_on": [
        "T01"
      ],
      "gpu_count": 0,
      "estimated_minutes": 180,
      "priority": 1
    },
    {
      "id": "T03",
      "name": "BM25 Sparse Retrieval Index Construction",
      "depends_on": [
        "T01"
      ],
      "gpu_count": 0,
      "estimated_minutes": 60,
      "priority": 1
    },
    {
      "id": "T04",
      "name": "Sentence Embedding Model Fine-tune for Dense Retrieval (clinical domain)",
      "depends_on": [
        "T01"
      ],
      "gpu_count": 2,
      "estimated_minutes": 240,
      "priority": 2
    },
    {
      "id": "T05",
      "name": "Baseline: Full Fine-Tuning LLM on preoperative assessment notes (4x A100 80GB)",
      "depends_on": [
        "T01"
      ],
      "gpu_count": 4,
      "estimated_minutes": 2880,
      "priority": 2
    },
    {
      "id": "T06",
      "name": "Baseline: LoRA Fine-Tuning LLM on preoperative assessment notes",
      "depends_on": [
        "T01"
      ],
      "gpu_count": 4,
      "estimated_minutes": 960,
      "priority": 2
    },
    {
      "id": "T07",
      "name": "Proposed Method: RAG with FAISS + Full Fine-Tuned LLM (chain-of-thought prompting)",
      "depends_on": [
        "T02",
        "T04",
        "T05"
      ],
      "gpu_count": 4,
      "estimated_minutes": 480,
      "priority": 3
    },
    {
      "id": "T08",
      "name": "Proposed Method: Hybrid Sparse-Dense Retrieval (BM25 + Sentence Embeddings) + LoRA LLM",
      "depends_on": [
        "T02",
        "T03",
        "T04",
        "T06"
      ],
      "gpu_count": 4,
      "estimated_minutes": 480,
      "priority": 3
    },
    {
      "id": "T09",
      "name": "Ablation A1: Remove Retrieval Module \u2014 Generation-Only with LoRA LLM (no RAG)",
      "depends_on": [
        "T06"
      ],
      "gpu_count": 2,
      "estimated_minutes": 300,
      "priority": 3
    },
    {
      "id": "T10",
      "name": "Ablation A2: Replace Dense Retrieval with BM25 Sparse Retrieval Only + LoRA LLM",
      "depends_on": [
        "T03",
        "T06"
      ],
      "gpu_count": 2,
      "estimated_minutes": 300,
      "priority": 3
    },
    {
      "id": "T11",
      "name": "Evaluation: Precision, Recall, F1 per comorbidity category on all methods",
      "depends_on": [
        "T07",
        "T08",
        "T09",
        "T10"
      ],
      "gpu_count": 1,
      "estimated_minutes": 180,
      "priority": 4
    },
    {
      "id": "T12",
      "name": "Evaluation: Mean Average Precision (MAP) for retrieval modules",
      "depends_on": [
        "T07",
        "T08",
        "T09",
        "T10"
      ],
      "gpu_count": 1,
      "estimated_minutes": 120,
      "priority": 4
    },
    {
      "id": "T13",
      "name": "Evaluation: Exact Match Accuracy vs Gold Standard Annotations",
      "depends_on": [
        "T07",
        "T08",
        "T09",
        "T10"
      ],
      "gpu_count": 1,
      "estimated_minutes": 90,
      "priority": 4
    },
    {
      "id": "T14",
      "name": "Evaluation: Hallucination Rate on Unseen Patient Records",
      "depends_on": [
        "T07",
        "T08",
        "T09",
        "T10"
      ],
      "gpu_count": 1,
      "estimated_minutes": 150,
      "priority": 4
    },
    {
      "id": "T15",
      "name": "Evaluation: Latency Benchmarking (seconds per patient query, 1x A10G simulation)",
      "depends_on": [
        "T07",
        "T08",
        "T09",
        "T10"
      ],
      "gpu_count": 1,
      "estimated_minutes": 90,
      "priority": 4
    },
    {
      "id": "T16",
      "name": "Clinical Validity Assessment: Board-certified anesthesiologist review of outputs",
      "depends_on": [
        "T11",
        "T12",
        "T13",
        "T14"
      ],
      "gpu_count": 0,
      "estimated_minutes": 480,
      "priority": 5
    },
    {
      "id": "T17",
      "name": "ASA Physical Status Classification Automation Validation",
      "depends_on": [
        "T11",
        "T16"
      ],
      "gpu_count": 1,
      "estimated_minutes": 120,
      "priority": 5
    },
    {
      "id": "T18",
      "name": "Bias Audit: Demographic subgroup performance analysis",
      "depends_on": [
        "T11",
        "T13"
      ],
      "gpu_count": 1,
      "estimated_minutes": 150,
      "priority": 5
    },
    {
      "id": "T19",
      "name": "HIPAA & Data Governance Compliance Audit (PHI exposure check, inference pipeline review)",
      "depends_on": [
        "T07",
        "T08"
      ],
      "gpu_count": 0,
      "estimated_minutes": 240,
      "priority": 5
    },
    {
      "id": "T20",
      "name": "Results

... (truncated, see full artifact)
