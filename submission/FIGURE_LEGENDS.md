# FIGURE LEGENDS
## (Separate page — place after Tables, before Figure files)

> **Submission note:** In the Word document, Figure Legends appear on their own page at the end of the manuscript body (after Tables). Actual figure image files are uploaded separately. All 6 figures are located in `submission/figures/`. Image files should be ≥300 DPI (TIFF or EPS preferred for print; high-resolution PNG acceptable for initial submission).

---

**Figure 1.** Distribution of confidence scores across all query types.
Histogram showing the distribution of ClinicalBERT cosine-similarity-based confidence scores for all 1,703 queries evaluated. The majority of queries achieved confidence scores in the 0.80–0.89 range, reflecting consistent high-quality semantic retrieval. The system threshold for a successful retrieval result was set at 0.75 (dashed vertical line). Query types are color-coded: diagnosis (blue), symptom (green), procedure (orange), and combined multi-condition (red).

---

**Figure 2.** Confidence scores stratified by target condition.
Box plots illustrating the distribution of per-query confidence scores for each of the five target anesthesia-relevant conditions: hypertension, diabetes mellitus, Crohn's disease, difficult airway, and morbid obesity. Horizontal line = median; box = interquartile range; whiskers = 1.5× interquartile range; dots = outliers. Confidence scores were consistent across conditions (median 0.85 for all), with narrower distributions for high-prevalence conditions (hypertension, diabetes mellitus) compared with lower-prevalence conditions (Crohn's disease, difficult airway).

---

**Figure 3.** Query response time comparison by query type.
Bar graph (mean ± SD) comparing mean query response times for four query formulation types: diagnosis queries, symptom-based queries, procedure-specific queries, and combined multi-condition queries. Combined queries showed the longest mean response time (1.45 s) consistent with broader semantic search scope. All query types achieved response times well within a clinically acceptable 2-second threshold (dashed reference line).

---

**Figure 4.** Information extraction completeness by clinical element.
Horizontal bar chart depicting the percentage of retrieved cases from which each structured clinical element was successfully parsed: diagnoses (94.3%), chief complaints (91.5%), medications (87.6%), vital signs (78.2%), surgical history (71.8%), and allergies (65.4%). Bars are ranked by extraction success rate. The lower extraction rate for allergies reflects incomplete allergy documentation in the source MIMIC-III critical care notes rather than a system parsing limitation.

---

**Figure 5.** Overall system performance summary dashboard.
Composite figure illustrating key system performance indicators from the complete evaluation period: (A) retrieval success rate over time demonstrating consistent 98–99% performance; (B) mean response time trend by query batch; (C) processing cache hit rate across evaluation sessions (mean 98.2%); and (D) database uptime (99.7%). Together these metrics characterize a stable, reliable retrieval system across the full evaluation dataset of 1,703 queries.

---

**Figure 6.** Performance metrics stratified by target condition.
Multi-panel bar chart presenting four performance metrics for each of the five target conditions: (A) mean response time (seconds); (B) mean cases retrieved per query (k); (C) information extraction success rate (%); and (D) confidence score. Difficult airway queries consistently retrieved fewer cases per query (mean k=3.0) compared with other conditions (k=5.0), reflecting the lower prevalence of airway-specific documentation in the MIMIC-III intensive care unit dataset.

---

**Supplementary Figure S1.** Confusion matrix from formal symptom-retrieval evaluation.
Normalized confusion matrix derived from the structured symptom-retrieval test battery (n=16 test cases, 100% success rate). Rows represent query symptom categories; columns represent the primary diagnostic category of retrieved cases. Diagonal elements represent correct-category retrievals. The overall pattern demonstrates high on-diagonal concentration, confirming that the ClinicalBERT semantic retrieval correctly mapped symptom queries to their expected diagnostic domains across all 16 test conditions. *(File: symptom_rag_confusion_matrix_20260505_153115.png)*

---

*All figures are original work produced from system evaluation data.*  
*Figures were generated using Python (matplotlib/seaborn) from evaluation output files in `submission/results/` and `symptom_rag_test_report_20260505_153116.json`.*
