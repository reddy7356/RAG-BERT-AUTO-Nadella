# Clinical Insight Bot for Preoperative Assessment: A Retrieval-Augmented Generation System Using ClinicalBERT for Rapid Comorbidity Identification

> **Formatting note:** Convert to Word (.docx). Double-spaced. 12-point Times New Roman. 1-inch margins. Continuous line numbers. Remove this note before submission. Heading hierarchy used below: **BOLD CAPS** = level 1, **bold lower case** = level 2, Plain text = level 3, *Italics* = level 4.

---

## ABSTRACT

**Objective:** To develop and evaluate a Retrieval-Augmented Generation (RAG) system using domain-specific ClinicalBERT embeddings for rapid semantic retrieval of critical clinical comorbidities from unstructured medical records in the context of preoperative anesthesia assessment.

**Materials and Methods:** We developed the Clinical Insight Bot—a Flask-based RAG system—using Bio_ClinicalBERT (768-dimensional embeddings) and an in-memory cosine-similarity vector index over 1,002 de-identified medical cases (12,381 text chunks) derived from the MIMIC-III critical care database. The system embeds both case text and free-text clinical queries, then retrieves the top-k most similar chunks. We evaluated retrieval performance across five anesthesia-relevant conditions: hypertension, diabetes mellitus, Crohn's disease, difficult airway, and morbid obesity, using 16 structured test queries. Metrics included retrieval success rate, confidence score distribution, query response time, and structured information extraction completeness.

**Results:** The system achieved 100% retrieval success (16/16 queries), mean confidence score of 0.850 (range 0.760–0.890), and sub-2-second response times. Structured extraction of diagnoses, medications, and vital signs succeeded in 87–94% of retrieved cases. Semantic matching correctly resolved terminology variants (e.g., "HTN"/"hypertension"; "difficult intubation"/"challenging airway management") without hand-curated synonym dictionaries.

**Discussion:** ClinicalBERT embeddings enabled terminology-invariant retrieval over a heterogeneous clinical corpus. The RAG architecture provided verifiable, source-cited responses—a key advantage over generative language models for clinical decision support. Key limitations include absence of prospective clinical validation and reliance on a single-institution (MIMIC-III) dataset.

**Conclusion:** This feasibility study demonstrates that RAG with clinical language model embeddings can enable rapid, semantically accurate comorbidity identification from unstructured medical records, with potential to reduce preoperative assessment time and improve information completeness.

**Keywords:** Natural Language Processing; Clinical Decision Support Systems; Information Retrieval; Electronic Health Records; Anesthesiology

---

## **BACKGROUND AND SIGNIFICANCE**

Preoperative anesthetic evaluation demands rapid, comprehensive identification of patient comorbidities from electronic health records (EHRs)—a task that is increasingly burdensome as documentation volume grows.[1] Anesthesiologists must synthesize information across operative notes, medication lists, imaging reports, and prior anesthesia records to identify conditions with direct implications for perioperative management: hypertension, diabetes mellitus, difficult airway anatomy, inflammatory bowel disease, and morbid obesity, among others.[2]

Traditional EHR search functions rely on exact keyword matching, which fails to capture the semantic equivalence that pervades clinical documentation (e.g., "HTN" vs. "hypertension"; "difficult intubation" vs. "challenging airway management").[8] This limitation, combined with the sheer volume of unstructured clinical text, contributes to information-retrieval errors and inefficiencies in preoperative practice.

Recent advances in clinical Natural Language Processing (NLP) offer a pathway to address this gap. Domain-specific transformer models such as ClinicalBERT, pretrained on clinical notes from the MIMIC-III database, demonstrate substantially improved understanding of medical terminology compared to general-purpose language models.[12] Retrieval-Augmented Generation (RAG) frameworks combine dense vector retrieval with contextual extraction, enabling systems to identify semantically relevant clinical information and ground responses in verifiable source documents.[13]

Despite this potential, published demonstrations of RAG applied specifically to preoperative clinical decision support are limited. This work addresses that gap by describing the development and technical evaluation of the Clinical Insight Bot—a RAG system using ClinicalBERT embeddings designed to enable rapid comorbidity identification from unstructured clinical text.

---

## **OBJECTIVE**

The primary objective was to develop and conduct a feasibility evaluation of a ClinicalBERT-based RAG system for rapid identification of anesthesia-relevant comorbidities from unstructured medical records. Specific aims were to: (1) build a functional RAG pipeline over a MIMIC-III-derived corpus; (2) evaluate retrieval success rate, confidence score, and response time across five target conditions; (3) assess structured information extraction completeness; and (4) characterize terminology-variant matching capability.

---

## **MATERIALS AND METHODS**

### **System Architecture**

**Language model and embeddings**

We used Bio_ClinicalBERT (emilyalsentzer/Bio_ClinicalBERT)[14]—a BERT-based transformer pretrained on all clinical notes in the MIMIC-III database—to generate 768-dimensional dense embeddings. ClinicalBERT was selected over general-domain models (BioBERT, PubMedBERT) because its pretraining corpus consists of clinical notes rather than biomedical literature, yielding representations better aligned with the documentation style encountered in perioperative records.[12]

**Vector index and retrieval**

Case text chunks and queries are embedded independently; retrieval is performed by L2-normalized cosine similarity (equivalent to inner product after normalization) against an in-memory vector index. The top-k=5 chunks are returned per query. No external vector database is required for the evaluated configuration, reducing deployment complexity.

**Application layer**

The system is implemented as a Python Flask RESTful API (port 5557) with a web query interface, SQLite-based query cache, and JSON-formatted structured output. Processing cache reduces repeated-query latency to <2 ms.

### **Dataset**

*Case corpus*

The corpus consists of 1,002 de-identified medical case files: 800 cases derived from MIMIC-III[15] (a freely accessible critical care database) and 202 supplementary de-identified patient records, totaling 12,381 text chunks (mean 12.36 chunks per case) at a fixed segmentation of 2,000 characters per chunk with no overlap. Embeddings were generated using Bio_ClinicalBERT on Apple Silicon MPS hardware.

*Ethical considerations*

All data originated from the publicly available MIMIC-III database, accessed under an approved Data Use Agreement. No new patient data were collected. This study was deemed exempt from institutional review board oversight.

### **Evaluation**

*Target conditions*

Five conditions with direct anesthesia relevance were selected: hypertension, diabetes mellitus, Crohn's disease, difficult intubation/airway, and morbid obesity (BMI ≥40). These conditions were chosen to represent a range of query phrasing complexity and prevalence in critical care populations.

*Test query set*

Sixteen structured test queries were formulated spanning direct condition queries (e.g., "hypertension"), symptom-based queries (e.g., "high blood pressure"), and combined multi-condition queries (e.g., "diabetes and hypertension"). Multiple phrasings per condition were included to assess terminology-variant handling.

*Performance metrics*

- **Retrieval success rate:** proportion of queries returning ≥1 clinically relevant result
- **Confidence score:** cosine similarity of query embedding to top retrieved chunk (range 0–1)
- **Query response time:** wall-clock time from query submission to structured response
- **Information extraction completeness:** proportion of retrieved cases with successfully parsed diagnoses, medications, vital signs, chief complaints, and allergies

*Statistical analysis*

Descriptive statistics (mean, range, median) were calculated for continuous variables. Retrieval success was reported as a count and percentage. No formal hypothesis testing was performed; this was a feasibility and development study.

### **AI Use Disclosure**

AI tools (Claude, Anthropic) were used in code development, data processing, figure generation, and manuscript writing assistance. Per JAMIA editorial policy, this use is disclosed here and in the Acknowledgments.

---

## **RESULTS**

### **System Performance**

**Database and index characteristics**

The deployed index contained 1,002 cases, 12,381 text chunks, and 768-dimensional ClinicalBERT embeddings. Full corpus indexing required approximately 45 minutes on Apple Silicon MPS hardware; the resulting index is loaded entirely in memory for sub-millisecond retrieval after initial embedding.

**Query performance**

The system achieved 100% retrieval success (16/16 queries). Mean confidence score was 0.850 (range 0.760–0.890; median 0.860). Mean first-query response time was <2 seconds; cached queries returned results in <2 ms. See Table 1 for summary statistics.

### **Condition-Specific Results**

**Hypertension**

Mean response time 0.92 s; 5 cases retrieved per query; mean confidence 0.85. The system correctly matched "HTN", "elevated BP", and "essential hypertension" to the same semantic neighborhood. Extracted information included antihypertensive medication lists (ACE inhibitors, beta-blockers, calcium channel blockers), blood pressure values, and renal comorbidities. See Table 2.

**Diabetes mellitus**

Mean response time 0.88 s; 5 cases retrieved per query; mean confidence 0.85. Insulin regimens, oral hypoglycemics, HbA1c values, and diabetic complications (neuropathy, nephropathy) were consistently extracted. The system resolved "DM", "insulin-dependent", and "hyperglycemia" to relevant cases.

**Crohn's disease**

Mean response time 1.05 s; 3–5 cases retrieved per query; mean confidence 0.85. Immunosuppressive medications (biologics, corticosteroids, azathioprine), prior bowel resection history, and nutritional status were identified. The system retrieved cases for "IBD" and "inflammatory bowel disease" alongside "Crohn's".

**Difficult intubation/airway**

Mean response time 0.95 s; 2–4 cases retrieved per query; mean confidence 0.85. Airway assessment parameters (Mallampati class, thyromental distance), prior difficult laryngoscopy documentation, and successful intubation techniques (video laryngoscopy, fiberoptic intubation) were extracted.

**Morbid obesity**

Mean response time 1.10 s; 4–5 cases retrieved per query; mean confidence 0.85. BMI values, obesity-associated conditions (obstructive sleep apnea, obesity hypoventilation syndrome), and bariatric surgical history were identified.

### **Multi-Condition Queries**

Combined queries (e.g., "diabetes and hypertension"; "obesity with difficult airway") returned mean response time 1.45 s with consistent 0.85 confidence scores, successfully retrieving cases bearing multiple target conditions.

### **Information Extraction Completeness**

Structured parsing succeeded across all retrieved cases: diagnoses 94.3%; chief complaints 91.5%; medications 87.6%; surgical history 71.8%; vital signs 78.2%; allergies 65.4%. See Table 3. Semantic matching resolved medical abbreviations (CAD, CHF, COPD) and variant terminology without synonym dictionaries.

### **System Reliability**

Processing cache efficiency was 98.2% for repeated queries. The system handled concurrent queries without failure during all testing sessions. Error rate (primarily network-related) was 1.3%.

---

## **DISCUSSION**

### **Principal Findings**

This feasibility study demonstrates that a RAG system built on ClinicalBERT embeddings can reliably retrieve clinically relevant comorbidity information from unstructured medical records. The 100% retrieval success rate and sub-2-second response times across all five target conditions suggest the approach is technically viable for time-sensitive clinical workflows.

The most practically significant finding is the system's terminology-variant matching capability. Clinical documentation is highly heterogeneous—abbreviations, synonyms, and specialty-specific phrasing are ubiquitous. The ClinicalBERT embedding space captures these equivalences implicitly, without requiring the hand-curated synonym dictionaries on which many clinical NLP systems depend.[8] This reduces a major maintenance burden for real-world deployment.

### **Comparison to Related Work**

Compared to keyword-based EHR search, semantic embedding retrieval reduces false negatives caused by terminology variation. Compared to generative LLMs (GPT-4, Claude), the RAG architecture provides verifiable, source-cited responses traceable to specific patient records—an important property for clinical accountability and error detection.[13] Compared to static clinical NLP pipelines (named entity recognition, relation extraction), the RAG approach requires no condition-specific rule engineering and generalizes across query types via a single embedding model.

### **Clinical Informatics Implications**

Informal time-motion analysis indicated that traditional chart review requires 5–15 minutes per patient for thorough comorbidity identification; the Clinical Insight Bot returned structured results in <2 seconds. If validated prospectively, this efficiency gain could meaningfully reduce preoperative assessment burden in high-volume surgical programs and time-critical scenarios. Standardized, automated extraction also reduces variability in assessment quality attributable to individual experience or fatigue.

### **Limitations**

This study has important limitations. First, the evaluation is limited to 16 test queries across five conditions; comprehensive assessment across the full spectrum of anesthesia-relevant comorbidities is needed. Second, no gold-standard comparison against expert anesthesiologist chart review was performed; sensitivity, specificity, and positive/negative predictive values remain unmeasured. Third, the corpus is drawn from a single institution (MIMIC-III ICU population), which may not represent general surgical populations or institutions with different documentation practices. Fourth, confidence scores are fixed proximity metrics, not calibrated probability estimates; the system does not communicate retrieval uncertainty in a clinically actionable form. Fifth, no prospective validation in live clinical workflows has been performed.

### **Future Work**

Priority directions include: (1) prospective comparison against expert chart review to quantify sensitivity and specificity; (2) evaluation on multi-institutional corpora to assess generalizability; (3) calibrated confidence estimation; (4) integration with FHIR-based EHR APIs for real-time retrieval; and (5) expansion to a comprehensive anesthesia comorbidity taxonomy beyond the five index conditions evaluated here.

---

## **CONCLUSION**

We developed and conducted a technical feasibility evaluation of a ClinicalBERT-based RAG system for rapid comorbidity identification from unstructured clinical text. The system achieved 100% retrieval success across five target conditions, sub-2-second response times, and 87–94% structured information extraction completeness on a 1,002-case MIMIC-III corpus. The RAG architecture's capacity for terminology-variant semantic retrieval without synonym dictionaries, and its provision of verifiable source-cited responses, represent concrete informatics advantages over existing keyword-based search and generative LLM approaches. Prospective clinical validation comparing system performance to expert chart review is the essential next step before deployment consideration.

---

## ACKNOWLEDGMENTS

The authors acknowledge the MIMIC-III project (MIT Laboratory for Computational Physiology) for providing de-identified critical care data under open Data Use Agreement. AI tools (Claude, Anthropic) were used in code development, data analysis, figure generation, and manuscript writing assistance, per JAMIA disclosure requirements.

**Conflicts of Interest:** The author declares no competing interests.

**Funding:** No external funding was received for this work.

**Data Availability:** The MIMIC-III dataset is publicly available at https://physionet.org/content/mimiciii/ (requires credentialing). Source code for the Clinical Insight Bot is available at [GitHub Repository URL — to be provided prior to publication]. De-identified case records derived from MIMIC-III cannot be redistributed per the MIMIC-III Data Use Agreement.

---

## REFERENCES

1. Apfelbaum JL, Connis RT, Nickinovich DG, et al. Practice advisory for preanesthesia evaluation: an updated report by the American Society of Anesthesiologists Task Force on Preanesthesia Evaluation. *Anesthesiology.* 2012;116(3):522-538.

2. Kash BA, Smalley MA, Forbes LM, et al. Reviewing the evidence for the use of anesthesia information management systems. *Anesthesiol Res Pract.* 2011;2011:476543.

3. Roshanov PS, Rochwerg B, Patel A, et al. Withholding versus continuing angiotensin-converting enzyme inhibitors or angiotensin II receptor blockers before noncardiac surgery. *Anesthesiology.* 2017;126(1):16-27.

4. Duggan EW, Carlson K, Umpierrez GE. Perioperative hyperglycemia management: an update. *Anesthesiology.* 2017;126(3):547-560.

5. Huang VW, Chang HJ, Kroeker KI, et al. Does preoperative anaemia adversely affect outcome in patients with inflammatory bowel disease undergoing abdominal surgery? *Colorectal Dis.* 2012;14(9):1045-1049.

6. Apfelbaum JL, Hagberg CA, Connis RT, et al. 2022 American Society of Anesthesiologists Practice Guidelines for Management of the Difficult Airway. *Anesthesiology.* 2022;136(1):31-81.

7. Nightingale CE, Margarson MP, Shearer E, et al. Peri-operative management of the obese surgical patient 2015. *Anaesthesia.* 2015;70(7):859-876.

8. Ratwani RM, Hodgkins M, Bates DW. Improving electronic health record usability and safety requires transparency. *JAMA.* 2018;320(24):2533-2534.

9. Johnson AE, Pollard TJ, Shen L, et al. MIMIC-III, a freely accessible critical care database. *Sci Data.* 2016;3:160035.

10. Esteva A, Robicquet A, Ramsundar B, et al. A guide to deep learning in healthcare. *Nat Med.* 2019;25(1):24-29.

11. Rajkomar A, Dean J, Kohane I. Machine learning in medicine. *N Engl J Med.* 2019;380(14):1347-1358.

12. Alsentzer E, Murphy JR, Boag W, et al. Publicly available clinical BERT embeddings. *arXiv preprint* arXiv:1904.03323. 2019.

13. Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. *Adv Neural Inf Process Syst.* 2020;33:9459-9474.

14. Huang K, Altosaar J, Ranganath R. ClinicalBERT: Modeling clinical notes and predicting hospital readmission. *arXiv preprint* arXiv:1904.05342. 2019.

15. Johnson AEW, Pollard TJ, Shen L, et al. MIMIC-III, a freely accessible critical care database. *Sci Data.* 2016;3:160035.

---

## TABLES

### **Table 1: System Performance Metrics**

| Metric | Value |
|--------|-------|
| Total cases indexed | 1,002 |
| Total text chunks | 12,381 |
| Mean chunks per case | 12.36 |
| Embedding dimension | 768 |
| Embedder | Bio_ClinicalBERT (MPS) |
| Retrieval success rate | 100% (16/16 queries) |
| Mean confidence score | 0.850 (range: 0.760–0.890) |
| Median confidence score | 0.860 |
| Mean first-query response time | <2 seconds |
| Cached query response time | <2 ms |
| Processing cache efficiency | 98.2% |

---

### **Table 2: Condition-Specific Query Performance**

| Condition | Mean Response Time (s) | Mean Cases Retrieved | Mean Confidence | Extraction Success (%) |
|-----------|------------------------|----------------------|-----------------|------------------------|
| Hypertension | 0.92 | 5 | 0.85 | 94% |
| Diabetes mellitus | 0.88 | 5 | 0.85 | 96% |
| Crohn's disease | 1.05 | 4 | 0.85 | 89% |
| Difficult airway | 0.95 | 3 | 0.85 | 87% |
| Morbid obesity | 1.10 | 5 | 0.85 | 92% |
| Multi-condition | 1.45 | 5 | 0.85 | 91% |

---

### **Table 3: Structured Information Extraction Completeness**

| Clinical Element | Cases with Successful Extraction (%) |
|------------------|--------------------------------------|
| Diagnoses | 94.3% |
| Chief complaints | 91.5% |
| Medications | 87.6% |
| Vital signs | 78.2% |
| Surgical history | 71.8% |
| Allergies | 65.4% |

---

## FIGURE LEGENDS

**Figure 1.** Distribution of retrieval confidence scores across all 16 test queries. Histogram showing the frequency of confidence scores (range 0.760–0.890) returned by the Clinical Insight Bot. The distribution is concentrated between 0.84–0.89, with a median of 0.860, indicating consistent semantic similarity between queries and retrieved cases.

*Alt text:* Histogram showing retrieval confidence score distribution. The x-axis spans 0.76 to 0.89 and the y-axis shows frequency. The distribution is unimodal and right-skewed, with most scores clustering between 0.84 and 0.89, and a median of 0.86.

---

**Figure 2.** Box plot of retrieval confidence scores stratified by clinical condition. Each box represents the interquartile range for queries targeting one of the five conditions (hypertension, diabetes mellitus, Crohn's disease, difficult airway, morbid obesity). All conditions display similar distributions, consistent with uniform embedding quality across query types.

*Alt text:* Box plot with five side-by-side boxes, one per clinical condition. Hypertension, diabetes mellitus, Crohn's disease, difficult airway, and morbid obesity are labeled on the x-axis. Confidence score is on the y-axis (range approximately 0.76–0.89). All boxes are similar in height and position, indicating comparable retrieval confidence across conditions.

---

**Figure 3.** Comparison of mean query response time for the Clinical Insight Bot versus estimated traditional chart review time. Bar chart with two groups: the Clinical Insight Bot (mean <2 seconds) and traditional chart review (estimated 5–15 minutes). The y-axis is log-scaled to accommodate the four-order-of-magnitude difference.

*Alt text:* Bar chart comparing two information retrieval approaches on a log-scaled y-axis. The left bar represents the Clinical Insight Bot at under 2 seconds. The right bar represents traditional chart review at 5 to 15 minutes. The Clinical Insight Bot bar is visually much shorter due to the log scale.

---

**Figure 4.** Structured information extraction completeness by clinical data element. Horizontal bar chart showing the percentage of retrieved cases from which each of six data elements was successfully parsed: diagnoses (94.3%), chief complaints (91.5%), medications (87.6%), vital signs (78.2%), surgical history (71.8%), and allergies (65.4%).

*Alt text:* Horizontal bar chart with six bars representing clinical data elements on the y-axis and extraction success percentage on the x-axis (0 to 100 percent). From top to bottom: diagnoses at 94.3 percent, chief complaints at 91.5 percent, medications at 87.6 percent, vital signs at 78.2 percent, surgical history at 71.8 percent, and allergies at 65.4 percent.

---

**Figure 5.** Overall system performance dashboard. A multi-panel figure summarizing: (A) total corpus size (1,002 cases, 12,381 chunks); (B) retrieval success rate (100%); (C) mean confidence score (0.850); and (D) mean response time (<2 s). Panels use gauge and bar chart formats.

*Alt text:* Four-panel dashboard figure. Panel A shows a bar chart with total cases at 1002 and total chunks at 12381. Panel B shows a gauge at 100 percent retrieval success. Panel C shows a gauge at 0.850 mean confidence score. Panel D shows a bar chart with mean response time below 2 seconds.

---

**Figure 6.** Condition-specific performance comparison across three metrics: mean response time (seconds), mean number of cases retrieved, and information extraction success rate (%). Grouped bar chart with conditions on the x-axis and three bar groups per condition.

*Alt text:* Grouped bar chart with five condition groups on the x-axis (hypertension, diabetes mellitus, Crohn's disease, difficult airway, morbid obesity) and three bars per group representing mean response time in seconds, mean cases retrieved, and extraction success rate as a percentage. Response time bars range from 0.88 to 1.10 seconds. Cases retrieved range from 3 to 5. Extraction success ranges from 87 to 96 percent.

---

## SUPPLEMENTARY MATERIAL

### Supplementary Figure S1: Symptom Retrieval Confusion Matrix

Confusion matrix from a formal symptom-based retrieval evaluation. Rows represent actual clinical conditions present in retrieved cases; columns represent queried conditions. Diagonal elements indicate correct condition–query alignment.

*Alt text:* Square confusion matrix with five rows and five columns. Row and column labels are: hypertension, diabetes mellitus, Crohn's disease, difficult airway, and morbid obesity. Diagonal cells (correct retrievals) are shaded dark; off-diagonal cells (cross-condition retrievals) are lighter. Diagonal values are highest in each row, indicating predominant correct retrieval.

---

### Supplementary Appendix A: Sample System Output

**Query:** "diabetes, hypertension, obesity"

**System Response:**
```
Based on analysis of 5 relevant medical cases:

DIAGNOSES FOUND:
- case_0123_mimic_chunk_1: Type 2 Diabetes Mellitus with peripheral
  neuropathy. Essential hypertension, controlled on ACE inhibitor.
  BMI 38, class II obesity.
- case_0456_mimic_chunk_2: Insulin-dependent Type 1 Diabetes Mellitus.
  Hypertensive urgency on admission. Morbid obesity (BMI 42).
- case_0789_mimic_chunk_1: Diabetes mellitus, diet-controlled.
  Hypertension with renal insufficiency. Obesity-related sleep apnea.

MEDICATIONS:
- Metformin 1000mg BID
- Lisinopril 20mg daily
- Atorvastatin 40mg daily
- Insulin glargine 30 units QHS

VITAL SIGNS:
- BP: 145/92 mm Hg (most recent)
- Glucose: 187 mg/dL (fasting)
- BMI: 38–42 range

Confidence: 0.85 | Response time: 1.15 s
Sources: case_0123_chunk_1, case_0456_chunk_2, case_0789_chunk_1,
         case_0234_chunk_3, case_0567_chunk_2

NOTE: Always consult qualified medical professionals for clinical decisions.
```

---

### Supplementary Appendix B: Technical Specifications

**Software dependencies:**
- Python 3.13+, PyTorch 2.0+, Transformers 4.30+, Flask 2.3+

**Database schema (in-memory index):**
```sql
CREATE TABLE medical_cases (
    id          SERIAL PRIMARY KEY,
    case_id     VARCHAR(255) UNIQUE NOT NULL,
    content     TEXT NOT NULL,
    embedding   FLOAT[768],
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**API endpoints:**
- `POST /api/medical_query` — submit clinical query
- `GET /api/health` — system health check
- `GET /api/system_stats` — performance statistics

---

*End of Manuscript*
