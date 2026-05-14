---
created: '2026-05-05T17:04:26+00:00'
evidence:
- stage-08/hypotheses.md
- stage-08/novelty_report.json
id: hypothesis_gen-rc-20260505-164603-58d2ad
run_id: rc-20260505-164603-58d2ad
stage: 08-hypothesis_gen
tags:
- hypothesis_gen
- stage-08
- run-rc-20260
title: 'Stage 08: Hypothesis Gen'
---

# Stage 08: Hypothesis Gen

# Synthesized Research Hypotheses: Clinical RAG Server with ClinicalBERT & pgvector

---

## Preamble: What the Synthesis Preserves and What It Rejects

The innovator's proposals are architecturally creative but operationally fragile — both carry high failure probability and the "gravity wells" hypothesis in particular conflates an interesting geometric conjecture with a production engineering claim. The pragmatist's hypotheses are executable but undersell the genuine novelty available in this space. The contrarian raises two concerns that cannot be dismissed: (1) dense retrieval may be the wrong primitive for comorbidity co-occurrence, and (2) automation bias may invert the relationship between retrieval accuracy and patient safety. These are not implementation concerns — they are foundational challenges that any serious research program must address.

The synthesis below preserves the contrarian's structural critique, the pragmatist's execution discipline, and the innovator's most testable novel claim (PICO-structured embedding alignment). It discards the canary embeddings hypothesis as currently specified — the mathematical tension between watermark fidelity and DP noise magnitude is unresolved and the HNSW approximation problem is a genuine threat to the mechanism, not a minor implementation risk.

---

## Final Hypothesis 1: PICO-Structured Query Formatting Differentially Improves ClinicalBERT Retrieval for Common vs. Rare Comorbidities, Revealing the Embedding Primitive's Clinical Utility Boundary

### Rationale

This hypothesis merges the pragmatist's PICO preprocessing proposal with the contrarian's core claim that ClinicalBERT dense retrieval **systematically underperforms on rare comorbidity patterns**. The pragmatist demonstrated that PICO structuring is computationally feasible and grounded in proven query reformulation literature. The contrarian identified that evaluating only on common comorbidities will artificially inflate dense retrieval performance and produce a misleading positive result. The synthesis combines these: run the PICO experiment, but stratify results by comorbidity prevalence in MIMIC-III. This transforms a straightforward retrieval benchmark into a **diagnostic test of where the embedding primitive breaks down** — a more scientifically valuable outcome than a single aggregate precision number.

The innovator's anchor vector proposal is incorporated in weakened form: rather than claiming ICD-10 topology is latent in ClinicalBERT geometry (a strong claim requiring dedicated geometric analysis), we use ICD-10 chapter membership as the **stratification variable** for evaluating PICO improvement magnitude. If PICO structuring helps more for common conditions than rare ones, this is evidence that ClinicalBERT's embedding space is well-calibrated only where training signal was dense — consistent with the contrarian's epidemiological argument.

### Measurable Prediction

**Setup:** 500 MIMIC-III preoperative cases, 50 test queries stratified into two groups:
- **Common comorbidity queries** (n=25): conditions with >10% prevalence in MIMIC-III (diabetes, hypertension, COPD)
- **Rare comorbidity queries** (n=25): conditions with <5% prevalence (aortic stenosis + procedure-specific combinations, rare metabolic disorders)

**Comparison:** Baseline ClinicalBERT cosine retrieval vs. PICO-structured ClinicalBERT retrieval, evaluated at Precision@5 with two annotators (κ > 0.60 required for valid labels).

**Predicted pattern:**
- Common comorbidities: PICO structuring improves Precision@5 by ≥15 percentage points
- Rare comorbidities: PICO structuring improves Precision@5 by <5 percentage points, with absolute Precision@5 remaining below 0.45 in both conditions

**The scientifically important prediction is the interaction, not the main effect.** A flat improvement across both strata would suggest PICO is a general-purpose query improvement and the contrarian's concern is overstated. A differential improvement concentrated in common conditions confirms that the embedding primitive has a clinical utility boundary that query preprocessing cannot overcome.

### Failure Condition

The hypothesis is **falsified** if PICO-structured retrieval achieves Precision@5 ≥ 0.65 on rare comorbidity queries — this would indicate ClinicalBERT's embedding geometry is more robust to training data sparsity than the contrarian predicts, and the architectural critique loses its empirical foundation. Separately, if the common/rare performance gap is <10 percentage points in either direction, the stratification hypothesis is rejected and results should be reported as a simple PICO effectiveness benchmark.

**Compute:** ~$25, 3-4 weeks, single developer. Feasible on Neon free tier + CPU-only ClinicalBERT inference.

---

## Hypothesis 2: Graph-Structured Comorbidity Co-occurrence Retrieval Outperforms ClinicalBERT Dense Retrieval on Rare Conditions, Establishing the Architectural Boundary for Embedding-Based Clinic

... (truncated, see full artifact)


{
  "topic": "Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health, GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III cases.",
  "hypotheses_checked": 25,
  "search_queries": [
    "Build a production Flask RAG server on port 5557 using ClinicalBERT embeddings and Neon PostgreSQL pgvector. Implement POST /api/medical_query, GET /api/health, GET /api/system_stats endpoints for preoperative comorbidity retrieval from MIMIC-III cases.",
    "synthesized hypotheses clinical rag server"
  ],
  "similar_papers_found": 0,
  "novelty_score": 1.0,
  "assessment": "high",
  "similar_papers": [],
  "recommendation": "proceed",
  "similarity_threshold": 0.25,
  "search_coverage": "full",
  "total_papers_retrieved": 15,
  "generated": "2026-05-05T17:04:26+00:00"
}