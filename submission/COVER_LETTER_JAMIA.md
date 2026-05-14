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

I am pleased to submit the manuscript titled **"Clinical Insight Bot for Preoperative Assessment: A Retrieval-Augmented Generation System Using ClinicalBERT for Rapid Comorbidity Identification"** for consideration for publication in *JAMIA* as a **Research and Applications** article.

**Scientific rationale and informatics contribution**

Preoperative anesthesia assessment requires rapid synthesis of critical comorbidity information from voluminous, fragmented electronic health records—yet this information-retrieval challenge has received limited attention from clinical NLP and decision-support research. This manuscript describes the development and technical evaluation of the **Clinical Insight Bot**: a Retrieval-Augmented Generation (RAG) system built on domain-specific ClinicalBERT embeddings and an in-memory vector index, designed to enable semantic retrieval of anesthesia-relevant conditions from unstructured clinical text.

Key informatics contributions are:

1. **Terminology-invariant semantic retrieval.** The ClinicalBERT embedding layer captures clinical synonym equivalence (e.g., "HTN"/"hypertension"; "difficult intubation"/"challenging airway management") without hand-curated synonym dictionaries—a practical advantage over existing keyword-based EHR search.

2. **Verifiable, source-cited responses.** The RAG architecture grounds every answer in specific retrieved patient records with explicit source citations, distinguishing it from hallucination-prone generative LLMs and supporting clinical accountability.

3. **Feasibility on a real clinical corpus.** The system was evaluated on 1,002 de-identified MIMIC-III cases (12,381 text chunks), achieving a 100% retrieval success rate (16/16 test queries), mean confidence score of 0.850, and sub-2-second response times across five target conditions.

4. **Open, reproducible implementation.** Source code is publicly available at **[GitHub Repository URL — to be provided prior to publication]**, enabling independent replication and extension.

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

> New in @JAMIAInformatics: Clinical Insight Bot uses #ClinicalBERT + RAG to identify anesthesia comorbidities (HTN, DM, difficult airway) in <2 sec from clinical notes. 100% retrieval success on 1,002 MIMIC-III cases. #NLP #HealthIT #AIinMedicine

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
