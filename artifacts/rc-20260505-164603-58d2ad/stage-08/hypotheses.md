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

## Hypothesis 2: Graph-Structured Comorbidity Co-occurrence Retrieval Outperforms ClinicalBERT Dense Retrieval on Rare Conditions, Establishing the Architectural Boundary for Embedding-Based Clinical RAG

### Rationale

This hypothesis directly operationalizes the contrarian's strongest claim: that the correct retrieval primitive for preoperative comorbidity co-occurrence is a **probabilistic graph over empirical ICD-10 co-occurrence statistics**, not a dense vector similarity engine. The pragmatist's concern about feasibility is legitimate — building a full Bayesian network over MIMIC-III is a multi-month project. The synthesis constrains the test to a **minimal viable graph implementation** sufficient to test the core claim without requiring production-grade infrastructure.

The innovator's "ontological gravity wells" hypothesis is partially absorbed here: rather than testing whether ICD-10 topology is latent in ClinicalBERT's geometry, we directly compare a system that **explicitly encodes ICD-10 co-occurrence statistics** against one that implicitly approximates them through embedding similarity. This is a cleaner experimental design that answers the more important question: does explicit epidemiological structure outperform implicit semantic approximation?

The contrarian's prediction — that the performance gap will widen with query specificity — is preserved as a secondary analysis.

### Measurable Prediction

**Graph construction:** From MIMIC-III DIAGNOSES_ICD and PROCEDURES_ICD tables, build a weighted co-occurrence graph where edge weight = P(diagnosis B | diagnosis A, procedure type, age decile), computed from empirical frequencies. Implement graph traversal as: given query ICD codes (extracted via scispaCy NER), retrieve the top-5 cases by maximum joint probability path from query node. This requires PostgreSQL with standard relational queries — no graph database infrastructure required, making it feasible within the pragmatist's compute constraints.

**Comparison:** ClinicalBERT dense retrieval vs. ICD-code graph traversal, evaluated on the same 50 queries from Hypothesis 1 (preserving stratification by comorbidity prevalence).

**Predicted results:**
- Common comorbidities: Graph traversal performs within 10 percentage points of ClinicalBERT (either direction) — both methods have adequate signal for common conditions
- Rare comorbidities: Graph traversal achieves Precision@5 ≥ 0.60 vs. ClinicalBERT's predicted <0.45 — a ≥15 percentage point advantage for the graph approach

**Secondary prediction:** The performance gap between graph and dense retrieval will increase monotonically with query specificity (measured as number of distinct ICD codes in the query). This tests the contrarian's specificity-gap claim directly.

### Failure Condition

The hypothesis is **falsified** if graph traversal fails to achieve Precision@5 ≥ 0.55 on rare comorbidity queries, or if the graph/dense performance gap is <10 percentage points across all query types. This failure would have a specific diagnostic interpretation: ICD-10 coding in MIMIC-III is too incomplete and inconsistently applied to support reliable graph-based retrieval — the data quality problem, not the architectural problem, is binding. This is an informative failure that redirects effort toward data curation rather than retrieval architecture.

**A second failure mode worth monitoring:** If graph traversal outperforms dense retrieval on rare conditions but the NER/entity linking step (free text → ICD codes) degrades recall below 70%, the binding constraint is query normalization, not retrieval. This would support a hybrid architecture where ClinicalBERT handles query parsing and graph traversal handles retrieval — a meaningful positive finding that neither the innovator nor pragmatist proposed.

**Compute:** Feasible within pragmatist's constraints. Graph construction from MIMIC-III relational tables is standard SQL. Graph traversal is implemented as recursive CTEs or NetworkX in Python. No GPU required. Estimated 2-3 weeks, ~$20 cloud cost.

---

## Hypothesis 3: Automation Bias Inverts the Relationship Between RAG Retrieval Accuracy and Physician Comorbidity Detection, with Effect Size Largest for High-Similarity Retrievals

### Rationale

The contrarian's second hypothesis is the most important and the most neglected in the existing literature. It cannot be dismissed as implementation detail — it challenges whether the entire research program, if successful on accuracy metrics, produces the intended clinical outcome. The pragmatist did not engage with this concern at all. The innovator's uncertainty quantification proposals (mentioned in the synthesis background) address the signal but not the behavioral response to the signal, which the contrarian correctly identifies as the binding problem.

The synthesis preserves this hypothesis in modified form. The contrarian's full RCT design is not feasible in the near term, but a **behavioral simulation study** using clinical vignettes is feasible and provides the critical preliminary evidence needed to determine whether a full RCT is warranted. This is the pragmatist's contribution to an otherwise intractable hypothesis: find the minimal credible test.

The innovator's canary embeddings hypothesis is partially rehabilitated here in a different role: rather than using DP noise for privacy monitoring, **query pattern monitoring via `/api/system_stats`** can detect the behavioral signature of automation bias — specifically, reduced query diversity and shortened session duration when high-similarity results are returned. This is a weaker claim than the innovator proposed but is architecturally feasible and directly relevant to the contrarian's concern.

### Measurable Prediction

**Design:** Recruit 30 medical students or residents (IRB-exempt vignette study). Present 20 preoperative cases with comorbidity profiles. Three conditions (between-subjects):
- **Control:** No RAG support, standard chart review
- **High-accuracy RAG:** System returns genuinely relevant cases (Precision@5 ≥ 0.80, verified against ground truth)
- **High-confidence RAG:** System returns cases with artificially inflated similarity scores (same cases as control condition but with cosine similarity scores boosted to 0.92-0.98 regardless of actual relevance)

**Primary outcome:** Rate of correctly identified rare comorbidities (those not present in top-5 retrieved cases in the RAG conditions).

**Predicted pattern:**
- Control group: Rare comorbidity detection rate ~baseline (estimated 55-65% from clinical vignette literature)
- High-accuracy RAG: Rare comorbidity detection rate *decreases* by ≥10 percentage points vs. control (automation bias effect)
- High-confidence RAG: Rare comorbidity detection rate decreases by ≥20 percentage points vs. control (inflated confidence amplifies automation bias)

**The paradox prediction** (the contrarian's most novel claim): Within the high-accuracy RAG condition, cases where the system returned its highest similarity scores will show the *lowest* rare comorbidity detection rates. This is the signature of automation bias: confident system output → reduced physician verification → more misses on cases the system didn't retrieve.

**System monitoring proxy:** In the RAG conditions, log session duration and query count per case via `/api/system_stats`. Predict that cases with high-similarity top-1 retrievals will show ≥25% shorter session duration — a behavioral indicator of reduced deliberation that can be monitored in production without clinical outcome data.

### Failure Condition

The hypothesis is **falsified** if rare comorbidity detection rates are equivalent across all three conditions (p > 0.10, ANOVA), indicating that this participant population maintains independent verification regardless of system confidence signals. This failure has a specific implication: automation bias effects may require more experienced clinicians with established heuristics to shortcut — the contrarian predicted this — and the vignette study should be replicated with attending physicians before concluding the system is safe.

The hypothesis is **partially falsified** if the automation bias effect exists but is eliminated by removing similarity scores from the interface (hiding cosine values while preserving case retrieval). This partial falsification is actually a positive engineering finding: it identifies a specific, low-cost interface modification that preserves retrieval utility while eliminating the primary automation bias mechanism.

**Compute:** IRB-exempt vignette study. No ML compute required. Primary cost is participant recruitment time and annotator effort for ground truth comorbidity labels. Feasible in 6-8 weeks with access to a medical school.

---

## Hypothesis 4 (Conditional): HNSW Index Characterization Under Neon Serverless Cold-Start Conditions Establishes Production Feasibility Threshold for the Entire Stack

### Rationale

This is the pragmatist's Hypothesis 2, preserved largely intact because it addresses a genuine infrastructure dependency that all other hypotheses assume away. If the Neon + pgvector + Flask stack cannot achieve sub-500ms P99 latency under realistic clinical query loads, Hypotheses 1, 2, and 3 are building on an unvalidated foundation. The contrarian did not engage with infrastructure concerns, and the innovator treated them as solved. The pragmatist correctly identified that **cold-start latency in serverless PostgreSQL is an uncharacterized risk for bursty clinical workloads** (pre-surgical rounds → overnight inactivity → morning query burst).

This hypothesis is marked **conditional** because it is a prerequisite characterization study rather than a novel scientific claim. Its results gate the deployment relevance of all other hypotheses. It is included because its failure condition — HNSW P99 > 500ms under 10 concurrent users — would redirect the entire research program toward either self-hosted pgvector or a dedicated vector database, a consequential architectural decision that should be made on data rather than assumption.

### Measurable Prediction

Per the pragmatist's specification: HNSW achieves P99 < 200ms and IVFFlat exceeds 300ms P99 under 10 concurrent users at 20,000 vectors on Neon free tier. Cold-start latency falls in the 800ms-3s range. HNSW Recall@10 ≥ 0.95 vs. exact search.

### Failure Condition

HNSW P99 > 500ms under 10 concurrent users at 20,000 vectors. This failure triggers an architectural branch decision: PgBouncer connection pooling, Redis query-embedding cache layer, or migration to self-hosted pgvector. The failure is as scientifically valuable as success.

**Compute:** $0-10, 2 weeks, single developer, Neon free tier + Locust on laptop.

---

## Unresolved Disagreements: Preserved Controversies

The following disagreements between perspectives are **genuine and unresolved**. They are not papered over by the synthesis — they represent open empirical questions that the proposed hypotheses will partially but not fully answer.

### Disagreement 1: Is Dense Retrieval Below the Clinical Utility Threshold for Rare Comorbidities?

The contrarian claims ClinicalBERT Precision@5 will fall below 0.45 for rare comorbidity queries. The pragmatist's framework implicitly assumes dense retrieval is clinically useful with query preprocessing improvements. Hypothesis 1 is designed to produce data on this disagreement, but the threshold for "clinical utility" is itself contested — a Precision@5 of 0.50 may be acceptable for a decision support tool that physicians verify independently, or unacceptable if automation bias (Hypothesis 3) causes physicians to treat it as authoritative. **These two hypotheses are entangled in a way the synthesis cannot resolve without empirical data from both.**

### Disagreement 2: Does Better Retrieval Accuracy Improve or Degrade Clinical Outcomes?

The innovator and pragmatist share the assumption that retrieval accuracy improvements translate to clinical benefit. The contrarian argues this relationship may be inverted through automation bias. This is the deepest disagreement in the synthesis and **cannot be resolved by any of the proposed hypotheses individually** — it requires a prospective clinical study that is beyond the scope of the current research program. Hypothesis 3 provides preliminary evidence but cannot settle the question. Any publication from this research program should explicitly flag this uncertainty rather than claiming clinical benefit from accuracy improvements alone.

### Disagreement 3: Is the pgvector Architecture a Foundation or a Ceiling?

The innovator treats pgvector as a platform with untapped functional capacity (latent graph structure, dual-use noise). The contrarian treats it as architecturally mismatched to the clinical retrieval task. The pragmatist treats it as adequate infrastructure pending characterization. Hypothesis 2 partially addresses this by comparing graph-structured retrieval against dense retrieval, but it does not test the innovator's specific claim about latent ICD-10 topology in ClinicalBERT's geometry. **That claim remains untested by this synthesis** — it was deprioritized because the experimental design required to test it (geometric analysis of inter-chapter cosine distance variance) is separable from