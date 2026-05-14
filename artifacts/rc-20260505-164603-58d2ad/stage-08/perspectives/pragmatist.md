# Feasible Hypotheses for Production Flask RAG Server with ClinicalBERT & pgvector

---

## Hypothesis 1: PICO-Structured Query Decomposition Improves ClinicalBERT Retrieval Precision for Comorbidity Queries

### Concrete, Testable Claim

**Claim:** Preprocessing `/api/medical_query` inputs through a lightweight PICO (Population-Intervention-Comparison-Outcome) extraction layer before ClinicalBERT embedding generation will improve top-5 retrieval precision for preoperative comorbidity queries by ≥15 percentage points compared to naive full-text embedding of the raw query string against MIMIC-III cases in pgvector.

**Methodology:**

```
Phase 1 — Baseline System (Week 1-2):
  1. Extract 500 preoperative cases from MIMIC-III
     (ADMISSIONS + NOTEEVENTS + DIAGNOSES_ICD tables)
  2. Chunk notes using 512-token sliding window
     with 64-token overlap (respects ClinicalBERT max length)
  3. Generate embeddings via emilyalsentzer/Bio_ClinicalBERT
     (HuggingFace, no fine-tuning required)
  4. Insert into Neon PostgreSQL pgvector table:
     CREATE TABLE cases (
       id SERIAL PRIMARY KEY,
       mimic_subject_id INT,
       chunk_text TEXT,
       embedding vector(768)
     );
     CREATE INDEX ON cases USING hnsw (embedding vector_cosine_ops);
  5. Construct 50 test queries (manually written, e.g.,
     "elderly diabetic patient with renal insufficiency
      scheduled for elective hip replacement")
  6. Record top-5 retrieved cases per query (baseline)

Phase 2 — PICO Preprocessing Layer (Week 2-3):
  1. Implement rule-based PICO extractor using spaCy +
     scispaCy (en_core_sci_sm model, ~100MB):
     - P: age, demographics, primary diagnosis keywords
     - I: scheduled procedure (surgery type)
     - C: not applicable for retrieval (omit)
     - O: comorbidity terms (ICD-9 chapter keywords)
  2. Concatenate extracted PICO fields with explicit
     section headers as ClinicalBERT input:
     "[PATIENT] elderly diabetic [PROCEDURE] hip replacement
      [COMORBIDITIES] renal insufficiency"
  3. Re-embed same 50 test queries using PICO-structured text
  4. Retrieve top-5 from same pgvector index

Phase 3 — Evaluation (Week 3-4):
  1. Two clinical annotators (medical students acceptable)
     independently label each retrieved case as relevant/
     not-relevant for the query's comorbidity profile
  2. Compute Precision@5 for baseline vs. PICO conditions
  3. Cohen's kappa for inter-annotator agreement (target κ > 0.6)
  4. Paired t-test on per-query precision scores (n=50)
```

### Why This Is Achievable with Limited Compute

- **No GPU required for inference:** ClinicalBERT embedding generation for 500 cases × ~10 chunks each = ~5,000 forward passes. On CPU (standard 8-core VM), this runs in approximately 45-90 minutes total. One-time cost, not repeated.
- **No fine-tuning:** Using pretrained `emilyalsentzer/Bio_ClinicalBERT` directly from HuggingFace. Zero training compute.
- **scispaCy rule extraction is CPU-bound and fast:** ~1,000 queries/minute on a single core.
- **Neon PostgreSQL free tier:** Handles this data volume (5,000 vectors × 768 dimensions ≈ 30MB) comfortably within free-tier storage limits.
- **50 test queries is statistically adequate:** Achieves 80% power to detect a 15pp difference at α=0.05 given expected variance in clinical retrieval tasks.

### Rationale Based on Proven Techniques

This hypothesis rests on three well-established findings:

1. **Query reformulation improves dense retrieval precision.** HyDE (Hypothetical Document Embeddings, Gao et al. 2022) and query expansion techniques consistently show 10-25% precision gains on specialized retrieval tasks by aligning query representation with document representation style. PICO structuring achieves the same alignment effect without LLM generation overhead.

2. **ClinicalBERT embedding quality degrades with domain mismatch.** Alsentzer et al. (2019) demonstrated that ClinicalBERT outperforms general BERT on clinical NLP tasks precisely because its training distribution matches clinical note style. Structuring queries to resemble clinical note fragments (which is what PICO-formatted text approximates) directly exploits this property.

3. **Section-header prompting improves BERT-family embedding specificity.** Multiple retrieval papers (e.g., SPECTER, MedCPT) demonstrate that explicit structural markers in input text improve embedding discriminability for domain-specific retrieval. The PICO headers function as soft structural prompts.

The PRISMA methodology connection from the synthesis is operationally sound: PICO is the standard clinical question framework taught in evidence-based medicine, making it a natural preprocessing layer for medical queries.

### Measurable Prediction and Failure Condition

| Metric | Success Threshold | Failure Condition |
|--------|------------------|-------------------|
| Precision@5 improvement | ≥ 15 percentage points | < 5pp improvement (noise-level) |
| Inter-annotator agreement | κ ≥ 0.60 | κ < 0.40 (labels unreliable) |
| API latency overhead | PICO extraction adds < 50ms to P95 response time | > 200ms overhead (unacceptable for production) |
| Statistical significance | p < 0.05, paired t-test | p > 0.10 (cannot reject null) |

**Failure interpretation:** If improvement is < 5pp, the most likely explanation is that ClinicalBERT's embedding space is already insensitive to query structure at this granularity, suggesting the bottleneck lies in document-side chunking rather than query-side formatting. This is a falsifiable and informative negative result.

**Confound to monitor:** Cases with rare comorbidities may have sparse representation in the 500-case sample, artificially depressing precision for both conditions equally. Stratify analysis by comorbidity frequency.

### Resource Requirements Estimate

```
Compute:
  - 1× standard CPU VM (8 cores, 16GB RAM) for 3-4 weeks
  - OR: Google Colab free tier (sufficient for embedding generation)
  - Estimated cloud cost if needed: ~$15-25 total (t3.large equivalent)

Storage:
  - MIMIC-III access: Requires PhysioNet credentialing (free, ~2 weeks)
  - Neon PostgreSQL: Free tier (0.5GB storage, adequate)
  - Local disk: ~2GB for MIMIC-III subset + embeddings

Software (all free/open-source):
  - Flask, psycopg2, pgvector Python client
  - transformers, torch (CPU-only install)
  - spaCy + scispaCy en_core_sci_sm
  - numpy, scipy for evaluation

Human effort:
  - 2 annotators × 4 hours each (250 case-query pairs to label)
  - 2-3 weeks engineering time (solo developer)

Total estimated cost: < $50 including any cloud VM time
```

---

## Hypothesis 2: HNSW Index Outperforms IVFFlat for Sub-Second P99 Latency in Neon pgvector Under Concurrent Clinical Query Load

### Concrete, Testable Claim

**Claim:** For the `/api/medical_query` endpoint serving a MIMIC-III comorbidity corpus of 5,000-50,000 vectors (768 dimensions), pgvector's HNSW index will achieve P99 query latency < 200ms under 10 concurrent users, while IVFFlat will exceed 500ms P99 under identical conditions on Neon PostgreSQL's serverless architecture — and this difference will be reproducible and sufficient to justify HNSW as the default production index choice.

**Methodology:**

```
Phase 1 — Index Construction (Week 1):
  Build two identical Neon PostgreSQL schemas:

  Schema A (HNSW):
    CREATE INDEX ON cases USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

  Schema B (IVFFlat):
    CREATE INDEX ON cases USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
    -- Standard recommendation: lists ≈ sqrt(row_count)

  Populate both with identical embedding sets at three scales:
    - Small:  5,000 vectors  (MIMIC-III ~500 cases, ~10 chunks each)
    - Medium: 20,000 vectors (MIMIC-III ~2,000 cases)
    - Large:  50,000 vectors (MIMIC-III ~5,000 cases)

Phase 2 — Load Testing (Week 2):
  Use Locust (Python load testing framework) to simulate
  concurrent clinical query traffic against Flask endpoints:

  Concurrency levels: 1, 5, 10, 20 simultaneous users
  Query pattern: POST /api/medical_query with realistic
    ClinicalBERT-embedded query vectors (pre-computed,
    injected directly to isolate pgvector performance)
  Duration: 60 seconds per concurrency level per index type
  Metrics collected per run:
    - P50, P95, P99 latency (ms)
    - Throughput (queries/second)
    - Error rate (connection timeouts)
    - Neon cold-start events (logged separately)

Phase 3 — Neon-Specific Cold Start Characterization (Week 2):
  Neon serverless suspends compute after inactivity.
  Measure cold-start penalty specifically:
    1. Allow Neon instance to suspend (5 min inactivity)
    2. Issue single query, record time-to-first-result
    3. Repeat 20 times per index type
    4. Compare cold-start latency distributions

Phase 4 — Analysis (Week 3):
  Primary comparison: HNSW vs. IVFFlat P99 latency
    at 10 concurrent users, 20,000-vector corpus
  Secondary: Latency scaling behavior (does gap widen
    with corpus size?)
  Statistical test: Mann-Whitney U (non-parametric,
    appropriate for latency distributions)
  Accuracy check: Recall@10 for both indexes using
    brute-force exact search as ground truth
    (HNSW/IVFFlat trade accuracy for speed — quantify tradeoff)
```

### Why This Is Achievable with Limited Compute

- **Neon PostgreSQL free tier is sufficient:** The test corpus (up to 50,000 × 768-dim vectors ≈ 150MB) fits within Neon's free storage allocation.
- **Locust runs on a single laptop:** Load testing with 20 concurrent simulated users requires negligible compute — Locust is I/O-bound, not CPU-bound.
- **Pre-computed query vectors eliminate ClinicalBERT inference from the benchmark:** Inject vectors directly via psycopg2, isolating pgvector performance cleanly. This is methodologically correct and computationally cheap.
- **Index build is one-time:** HNSW build for 50,000 vectors takes approximately 2-5 minutes on Neon's free tier compute. Not a bottleneck.
- **No ML training whatsoever:** This is purely a database performance benchmark. A single developer with a laptop and free-tier cloud services can complete this in 2 weeks.

### Rationale Based on Proven Techniques

1. **HNSW vs. IVFFlat tradeoffs are well-characterized in general vector database literature.** Malkov & Yashunin (2018) established HNSW's O(log n) query complexity vs. IVFFlat's linear scan within clusters. For small-to-medium corpora (< 1M vectors), HNSW consistently achieves better latency at equivalent recall in benchmarks by ann-benchmarks.com. The hypothesis is that this advantage holds specifically for Neon's serverless PostgreSQL architecture.

2. **Serverless cold-start is a known production concern.** Neon's compute suspension behavior is documented and represents a real deployment risk for clinical decision support tools where query patterns may be bursty (pre-surgical rounds in the morning, low activity overnight). Quantifying this is directly actionable engineering knowledge.

3. **The `/api/system_stats` endpoint design depends on these baselines.** Without measured P50/P95/P99 values, the stats endpoint surfaces meaningless numbers. This benchmark provides the calibration data needed to set meaningful SLA thresholds and alerting rules.

4. **pgvector HNSW was added in version 0.5.0 (2023) and is undercharacterized for clinical workloads.** Most existing benchmarks use synthetic vectors or general-domain embeddings. Clinical embeddings (768-dim, from BERT-family models) have different distributional properties (more clustered by ICD chapter) that may affect index performance differently than uniform random vectors.

### Measurable Prediction and Failure Condition

| Metric | Predicted Result | Failure Condition | Interpretation if Failed |
|--------|-----------------|------------------|--------------------------|
| HNSW P99 @ 10 concurrent users | < 200ms | > 500ms | Neon network overhead dominates; index type irrelevant |
| IVFFlat P99 @ 10 concurrent users | 300-800ms | < 150ms | IVFFlat competitive; HNSW advantage not meaningful at this scale |
| HNSW vs. IVFFlat P99 ratio | HNSW ≥ 2× faster | < 1.2× difference | Corpus too small to differentiate; retest at 200K vectors |
| Neon cold-start latency | 800ms-3s (documented range) | < 100ms | Neon changed cold-start behavior; check instance configuration |
| HNSW Recall@10 vs. exact | ≥ 0.95 | < 0.85 | ef_search parameter needs tuning; increase from default |
| Statistical significance | Mann-Whitney p < 0.01 | p > 0.05 | Variance too high; extend test duration to 300 seconds |

**Primary failure condition:** If HNSW P99 exceeds 500ms under 10 concurrent users at 20,000 vectors, the entire stack (Neon serverless + pgvector + Flask) is likely unsuitable for synchronous clinical decision support without architectural changes (connection pooling via PgBouncer, read replicas, or switching to a dedicated vector database like Qdrant).

**This failure is as valuable as success:** It would redirect engineering effort toward either (a) caching frequent query embeddings in Redis before pgvector lookup, or (b) migrating to a self-hosted pgvector instance with persistent compute.

### Resource Requirements Estimate

```
Compute:
  - Neon PostgreSQL: Free tier (sufficient for all test scales)
  - Load testing machine: Any laptop or free-tier VM
    (Locust with 20 workers is negligible CPU load)
  - Estimated cloud cost: $0 (entirely within free tiers)

Software (all free/open-source):
  - Flask + psycopg2 + pgvector Python client
  - Locust (pip install locust)
  - numpy (pre-compute random query vectors as proxies)
  - matplotlib/seaborn for latency distribution plots

Data:
  - MIMIC-III PhysioNet access for real embeddings
    (or synthetic 768-dim vectors for pure latency benchmark
     — acceptable for Phase 2, clearly documented as synthetic)

Human effort:
  - ~1 week engineering (index setup, Locust scripts, analysis)
  - ~3 days writing and interpretation

Total estimated cost: $0-10 (optional: Neon paid tier
  for higher compute if free tier throttles under load)
```

---

## Cross-Hypothesis Summary

| Dimension | Hypothesis 1 (PICO Query Preprocessing) | Hypothesis 2 (HNSW vs. IVFFlat Benchmark) |
|-----------|------------------------------------------|-------------------------------------------|
| **Primary gap addressed** | Retrieval quality (Gap 1, Gap 2) | Infrastructure reliability (Gap 3) |
| **Compute requirement** | ~$15-25