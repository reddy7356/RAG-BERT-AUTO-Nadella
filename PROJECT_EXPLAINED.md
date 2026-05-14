# RAG-BERT(AUTO Nadella) — Beginner's Guide

---

## What This Project Is

This is a **smart medical search engine** built in two phases:

1. **AutoResearchClaw** automatically wrote the AI code (ClinicalBERT embedder)
2. **app.py** runs the actual search server

You type a medical query (e.g. "diabetes hypertension") and it finds the most similar patient case notes from the ClinicalBERT data directory.

---

## How It Works (Simple Flow)

```
Patient case .txt files        ClinicalBERT AI model
(from local_data/ symlink)  →  (Bio_ClinicalBERT on HuggingFace)
            ↓                              ↓
     Splits text into                Converts each chunk
     2000-char chunks                into 768 numbers
                     ↘             ↙
                    Vector Index (in memory)
                          ↓
              You type a query (e.g. "diabetes hypertension")
                          ↓
              Query also converted to 768 numbers
                          ↓
              Finds the most similar case chunks
                          ↓
              Returns matching patient cases + confidence score
```

---

## What Each File / Folder Does

| File / Folder | Plain meaning |
|---|---|
| `AutoResearchClaw/` | The automated research agent code (the tool itself) |
| `artifacts/` | Everything AutoResearchClaw generated during its 10 stages |
| `artifacts/.../stage-10/experiment/` | The final code it wrote — the ClinicalBERT embedder |
| `app.py` | Your actual server — runs on port 5557, answers medical queries |
| `config.arc.yaml` | Settings you gave AutoResearchClaw (topic, model, stages, etc.) |
| `local_data` (symlink) | Points to the ClinicalBERT project's patient case .txt files |
| `local_tests` (symlink) | Points to the ClinicalBERT project's test cases |
| `.embed_cache/` | Saved embeddings so the server starts fast (no re-computing) |
| `processing_cache.sqlite` | Saves query results so the same question isn't re-processed |
| `symptom_rag_*.json` / `*.png` | Test results — confusion matrices showing retrieval accuracy |
| `results.json` | Final summary of a test run |
| `server.log` | Log of what happened when the server ran |
| `docs/kb/` | Knowledge base AutoResearchClaw built during research |
| `submission/` | Final deliverables (figures, manuscript, results) |

---

## Where the Patient Data Lives

The actual patient `.txt` files live in a **different project**:

```
/Users/saiofocalallc/Medical_RAG_System_Neon_clinicalBERT/data/
```

RAG-BERT does NOT copy those files. It uses two symlinks (shortcuts) to point at them:

- `local_data`  →  `.../Medical_RAG_System_Neon_clinicalBERT/data`
- `local_tests` →  `.../Medical_RAG_System_Neon_clinicalBERT/tests`

---

## The 23 Stages of AutoResearchClaw

AutoResearchClaw works like a **robot PhD student**. You give it a topic and it writes a full research paper in 23 steps across 8 phases.

**Your project ran stages 1–10, then stopped** (stage 10 partially failed because MIMIC-III data wasn't fully available). You manually built `app.py` using the code stage 10 did generate.

---

### Phase A — Research Scoping (Stages 1–2)
*"What exactly are we researching?"*

| Stage | What it did in your project |
|---|---|
| **1** | Wrote the full research goal: *"Build a Flask RAG server using ClinicalBERT + Neon PostgreSQL to retrieve preoperative comorbidity cases from MIMIC-III"*. Set targets (≥0.75 Precision@5, <800ms latency). Saved → `stage-01/goal.md` |
| **2** | Broke the big goal into sub-problems (data pipeline, embeddings, system architecture, evaluation). Saved → `stage-02/problem_tree.md` |

---

### Phase B — Literature Discovery (Stages 3–6)
*"What research papers already exist on this topic?"*

| Stage | What it did |
|---|---|
| **3** | Created a search plan — what keywords to search, which databases (arXiv, Semantic Scholar, Google Scholar). Saved → `stage-03/search_plan.yaml` |
| **4** | Actually searched and collected papers. Saved → `stage-04/candidates.jsonl` and `references.bib` |
| **5** | GATE checkpoint — filtered the collected papers down to a quality shortlist. Saved → `stage-05/shortlist.jsonl` |
| **6** | Read each shortlisted paper and extracted key knowledge cards (findings, methods, datasets). Saved → `stage-06/cards/` |

---

### Phase C — Knowledge Synthesis (Stages 7–8)
*"What patterns exist across all those papers? What's new to discover?"*

| Stage | What it did |
|---|---|
| **7** | Clustered the paper cards into themes and wrote a synthesis. Saved → `stage-07/synthesis.md` |
| **8** | Generated research hypotheses and a novelty report (what hasn't been studied yet). Saved → `stage-08/hypotheses.md` |

---

### Phase D — Experiment Design (Stages 9–11)
*"What experiments do we run to prove our hypothesis?"*

| Stage | What it did |
|---|---|
| **9** | GATE checkpoint — designed the full experiment plan (benchmarks, metrics, dataset). Saved → `stage-09/exp_plan.yaml` |
| **10** | Wrote the actual Python code for the experiment — the ClinicalBERT embedder, vector index, etc. **This stage FAILED**, which is why the pipeline stopped. Partial output saved → `stage-10/experiment/` |
| **11** | Plan resources needed — **never ran** |

---

### Phase E — Experiment Execution (Stages 12–13)
*"Actually run the experiments and collect real data"*

| Stage | What would have happened |
|---|---|
| **12** | Run the generated code, collect results |
| **13** | Refine and iterate if results are not good enough |

These never ran because stage 10 failed.

---

### Phase F — Analysis & Decision (Stages 14–15)
*"Interpret the results — do they support our hypothesis?"*

| Stage | What would have happened |
|---|---|
| **14** | Analyze experiment results statistically |
| **15** | Decide: proceed to writing, or pivot and re-run experiments |

---

### Phase G — Paper Writing (Stages 16–19)
*"Write the actual research paper"*

| Stage | What would have happened |
|---|---|
| **16** | Write paper outline (Introduction, Methods, Results, Discussion) |
| **17** | Draft the full paper |
| **18** | Internal "peer review" — AI critiques the paper |
| **19** | Revise the paper based on the critique |

---

### Phase H — Finalization (Stages 20–23)
*"Polish, package, and publish"*

| Stage | What would have happened |
|---|---|
| **20** | GATE checkpoint — final quality check before export |
| **21** | Archive all artifacts |
| **22** | Export with charts and figures |
| **23** | Verify all citations are real and correct |

---

## Why Stage 10 Failed (and What You Did Instead)

Stage 10 tried to generate working experiment code using an AI coding agent (OpenCode). It partially succeeded — it wrote the `embeddings.py` file — but the full pipeline reported failure because the MIMIC-III clinical dataset wasn't available locally.

You then manually built `app.py` to use that generated embedder code, creating the working Flask server that runs today.

---

## Gate Stages (What They Mean)

Three stages are "gates" — checkpoints where a human can review before the pipeline continues:

| Gate | Stage | Purpose |
|---|---|---|
| Gate 1 | Stage 5 | Check the quality of collected papers before going further |
| Gate 2 | Stage 9 | Approve the experiment design before writing code |
| Gate 3 | Stage 20 | Final approval before publishing the paper |

In your config (`config.arc.yaml`) these are set to `hitl_required_stages: [5, 9, 20]` — HITL means Human-In-The-Loop.

---

*Saved by Claude Code on 2026-05-09*
