---
created: '2026-05-02T11:46:25+00:00'
evidence:
- stage-15/decision.md
- stage-15/decision_structured.json
id: research_decision-rc-20260502-033724-dd4402
run_id: rc-20260502-033724-dd4402
stage: 15-research_decision
tags:
- research_decision
- stage-15
- run-rc-20260
title: 'Stage 15: Research Decision'
---

# Stage 15: Research Decision

## Decision
REFINE

## Justification
The experiment produced zero empirical results — a 66ms scaffolding run with empty metrics, no model inference, and no conditions evaluated. None of the five minimum quality criteria for PROCEED are met. The research hypotheses themselves are intellectually sound (the completeness ceiling framing is genuinely novel), which rules out PIVOT. However, two blocking validity flaws — gold standard circularity and data split leakage — mean that even a fully executed run would produce uninterpretable results without structural fixes first.

## Evidence

| Criterion | Status | Detail |
|---|---|---|
| ≥2 baselines + proposed method with results | ❌ FAIL | Zero conditions executed; metrics dict is `{}` |
| Primary metric defined | ❌ FAIL | No metric recorded; F1=0.85 threshold is unanchored |
| ≥3 seeds per condition | ❌ FAIL | No conditions exist |
| No identical per-seed values | ❌ FAIL | No seeds run |
| Analysis quality ≥4/10 | ❌ FAIL | Rated 2/10 — no executable methodology |

**Additional blocking issues confirmed by analysis:**
- Gold standard derived from same EHR corpus being retrieved → circular evaluation
- Note-level random splits across patients → direct data leakage
- No named dataset with confirmed IRB access
- Field-standard baselines (cTAKES, MetaMap, BM25) entirely absent
- Runtime of 0.066s is physically incompatible with any model inference having occurred

## Next Actions

**Priority 1 — Resolve blocking validity flaws before any code is written:**
1. **Gold standard construction**: Identify an independent clinical reference standard (anesthesia intake questionnaires, postoperative complication records, or prospective blinded annotation with κ ≥ 0.70) that is structurally separate from the retrieval corpus
2. **Data splits**: Implement patient-level temporal splits immediately — train on earlier dates, test on later; this cannot be retrofitted after data processing begins
3. **Dataset specification**: Name the dataset (MIMIC-III/IV, i2b2, or institutional EHR), confirm IRB access, and constrain experimental design to what is actually accessible

**Priority 2 — Establish the baseline suite first:**
4. Implement and run in order: regex/ICD rule-based lookup → BM25 + naive chunking → cTAKES → MetaMap → non-RAG ClinicalBERT → proposed RAG-BERT system
5. Each baseline must run with ≥3 seeds, patient-level splits, and the independent gold standard

**Priority 3 — Fix the evaluation framework:**
6. Define primary metric as sensitivity for high-risk comorbidities (recent MI, severe COPD, anticoagulation), not aggregate F1
7. Add per-comorbidity reporting stratified by prevalence and clinical severity
8. Include hallucination/faithfulness rate as a tertiary metric
9. Pre-register hypotheses and primary metrics on OSF before executing any experiment

**Priority 4 — Verify novelty claim:**
10. Complete literature review on section-aware chunking and problem-list extraction before finalizing the contribution framing around comorbidity-entity-aware chunking

**Consult `repair_prompt.txt`** for the structured repair specification targeting the `no_conditions` issue identified in automated diagnosis.

{
  "decision": "refine",
  "raw_text_excerpt": "## Decision\nREFINE\n\n## Justification\nThe experiment produced zero empirical results \u2014 a 66ms scaffolding run with empty metrics, no model inference, and no conditions evaluated. None of the five minimum quality criteria for PROCEED are met. The research hypotheses themselves are intellectually sound (the completeness ceiling framing is genuinely novel), which rules out PIVOT. However, two blocking validity flaws \u2014 gold standard circularity and data split leakage \u2014 mean that even a fully executed",
  "quality_warnings": [],
  "generated": "2026-05-02T11:43:24+00:00"
}