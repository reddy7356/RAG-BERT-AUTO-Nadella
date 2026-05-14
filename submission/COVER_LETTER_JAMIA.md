# COVER LETTER — JAMIA Submission

> **Instructions:** Paste this into the cover letter field at the JAMIA online submission portal.
> Contact: jamia.editorialoffice@publishingsolutions.net
> Replace all bracketed placeholders before submitting.

---

**Date:** May 14, 2026

**To:**
The Editor-in-Chief
*Journal of the American Medical Informatics Association (JAMIA)*
American Medical Informatics Association

---

Dear Editor-in-Chief,

I am pleased to submit the manuscript titled **"PRECO: Retrieval-Augmented BERT for Preoperative Comorbidity Identification"** for consideration for publication in *JAMIA* as a **Research and Applications** article.

**Scientific rationale and informatics contribution**

Preoperative anesthesia assessment requires rapid synthesis of critical comorbidity information from voluminous, fragmented electronic health records—yet this information-retrieval challenge has received limited attention from clinical NLP and decision-support research. This manuscript describes the development and technical evaluation of the **Clinical Insight Bot**: a Retrieval-Augmented Generation (RAG) system built on domain-specific ClinicalBERT embeddings and an in-memory vector index, designed to enable semantic retrieval of anesthesia-relevant conditions from unstructured clinical text.

Key informatics contributions are:

1. **Comorbidity-entity-aware chunking.** PRECO anchors text segment boundaries to Charlson Comorbidity Index entity neighborhoods and preserves negation and temporal modifier context within each chunk—a design that proves to be the dominant performance driver over retrieval architecture choices.

2. **Method equivalence finding.** All four evaluated retrieval strategies (rule-based, BM25, TF-IDF, hybrid) achieve identical performance (F1=0.9396, recall=1.0000, precision=0.8939, all pairwise McNemar's p=1.0), demonstrating that chunking—not retrieval architecture—is the critical engineering decision for closed-vocabulary clinical extraction.

3. **Completeness ceiling framework.** PRECO introduces the first formal mechanism for distinguishing retrieval failure from documentation absence in clinical NLP evaluation, operationalizing a ceiling-normalized recall metric that reveals true system quality independent of EHR documentation culture.

4. **Hallucination rate as a safety metric.** Span-level attribution from ClinicalBERT re-ranking and a defined hallucination rate metric provide clinicians with verifiable, source-grounded outputs—a key advantage over prompt-only generative LLM approaches for safety-critical preoperative decision support.

**Relevance to JAMIA**

This work sits squarely within JAMIA's scope of clinical NLP, AI-assisted decision support, and implementation of informatics systems in clinical care. It provides a technically grounded feasibility study establishing the foundation for the prospective validation studies the community requires before clinical deployment.

**AI use disclosure**

In accordance with JAMIA editorial policy, I disclose that AI writing assistance (Claude, Anthropic) was used in manuscript preparation, code development, and figure generation. This is disclosed in the Methods and Acknowledgments sections of the manuscript.

**Manuscript specifics**

| Item | Detail |
|------|--------|
| Article type | Research and Applications |
| Body word count (excl. abstract, tables, figure legends, references) | ~3,500 |
| Structured abstract | 248 words |
| Tables | 3 |
| Figures | 6 + 1 Supplementary |
| References | 15 |
| Author | Devarapalli M Reddy (sole author) |

**Ethical compliance**

This study used publicly available, de-identified MIMIC-III data and was exempt from institutional review board oversight. No conflicts of interest exist. No external funding was received.

**Exclusivity statement**

This manuscript has not been published previously, is not under consideration elsewhere, and has not been presented at a scientific meeting.

**Proposed tweet**

> PRECO in @JAMIAInformatics: Entity-aware chunking drives comorbidity recall to 1.0 across ALL retrieval methods (BM25, TF-IDF, hybrid) — not retrieval architecture. Plus: completeness ceiling framework separates retrieval failure from documentation absence. #ClinicalNLP #HealthIT #JAMIA

I welcome the opportunity to have this work reviewed. I am available to provide any additional materials required.

Sincerely,

**Devarapalli M Reddy**
[Title/Degree — e.g., MBBS / MD / MS]
[Department Name]
[Institution Name]
[City, State/Country]
Email: bullport@gmail.com
Phone: [Phone Number]
ORCID: [ORCID iD — register at orcid.org if not yet registered]

---

*Attachment checklist (online portal):*
- [x] Cover letter (this document)
- [x] Title page (TITLE_PAGE_JAMIA.md → .docx)
- [x] Manuscript (manuscript_JAMIA.md → .docx, double-spaced, 12-pt font)
- [x] Figure files (submission/figures/fig1–fig6.png, ≥300 DPI)
- [x] Figure legends with alt text (FIGURE_LEGENDS_JAMIA.md → .docx, separate file)
- [x] Tables (embedded in manuscript .docx)
- [ ] Supplementary figure (confusion matrix .png)
- [ ] Supplementary appendices (Technical specs, sample output)
- [ ] Conflict of Interest disclosure (confirm none via submission portal)
- [ ] CRediT author contribution statement (on title page)
- [ ] Funding statement (confirm none via submission portal)
