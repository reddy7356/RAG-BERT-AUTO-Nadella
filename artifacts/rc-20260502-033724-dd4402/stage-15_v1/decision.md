## Decision
REFINE

## Justification
The analysis is unambiguous: this is a research proposal with a null execution result (0.066 seconds, empty metrics `{}`), not a completed experiment. Zero empirical results exist. Every minimum quality criterion for PROCEED fails simultaneously. However, PIVOT is not warranted because the core research question is intellectually sound, the hypotheses are structurally valid, and the pipeline scaffolding is functional — the problem is absent experimental infrastructure, not flawed scientific direction. REFINE is the correct path because the hypotheses are defensible but the experimental apparatus needs to be built from scratch.

## Evidence

| Criterion | Status | Detail |
|-----------|--------|--------|
| ≥2 baselines + proposed method have results | ❌ FAIL | No results exist for any condition |
| Primary metric defined | ❌ FAIL | Metric unspecified; F1 @0.5 noted as clinically inappropriate |
| ≥3 seeds per condition | ❌ FAIL | No conditions, no seeds, no runs |
| No identical per-seed values | ❌ FAIL | No values of any kind |
| Analysis quality ≥4/10 | ❌ FAIL | Rated 2/10 explicitly |

- Runtime: 0.066 seconds — scaffolding check only, no experiment executed
- Metrics returned: `{}` — empty dict confirms null output
- Three blocking issues confirmed: dataset unspecified, gold standard undefined, primary metric uncommitted
- The F1 = 0.85 figure is an unattributed LLM estimate and must be removed from all working documents

## Next Actions

**Priority 1 — Unblock before any model training (critical path):**
1. **Name a concrete dataset** — specify institution, IRB status, patient count, date range, procedure scope, and enforce patient-level (not document-level) train/val/test splits to prevent retrieval corpus contamination
2. **Resolve the gold standard independence problem** — EHR-derived labels cannot serve as ground truth for a system that retrieves from the EHR; identify an independent clinical reference (prospective structured interviews, n2c2 challenge data, or MIMIC-III/IV with separate annotation)
3. **Pre-register the primary metric** — commit to Recall @ Precision ≥ X before seeing any results, where X is determined with surgical/anesthesiology collaborators; remove the F1 = 0.85 placeholder entirely

**Priority 2 — Establish valid experimental conditions:**
4. **Define ≥2 concrete baselines** — add cTAKES and MetaMap (rule-based NLP) plus ICD-code extraction as minimum baselines; these must receive equivalent evaluation conditions to the proposed system
5. **Structure the ablation** — isolate the three novel components (entity-aware chunking, domain-adapted BERT, RAG architecture) into independent ablation conditions; minimum five conditions total
6. **Enforce ≥3 seeds per condition** — set random seeds explicitly in the pipeline config before first run

**Priority 3 — Statistical validity:**
7. **Implement FDR correction** — 17 Charlson categories × multiple variants requires Benjamini-Hochberg correction; build this into the evaluation harness now
8. **Run a power calculation** — estimate detectable effect size given expected corpus size before committing to the experimental design
9. **Add bootstrap CIs** — no point estimates without confidence intervals on clinical datasets of this scale

**Stopping rule:** If after one REFINE cycle the experiment still returns `{}` or fewer than 3 seeds per condition, escalate to PROCEED with explicit quality caveats rather than cycling indefinitely. Consult `repair_prompt.txt` for structured fixes to the `no_conditions` issue identified in automated diagnosis.