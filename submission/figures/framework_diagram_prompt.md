# Framework Diagram Prompt

**Paper**: PRECO: Retrieval-Augmented BERT for Preoperative Comorbidity Identification

## Image Generation Prompt

Create a clean, academic-style methodology architecture diagram for a clinical NLP paper, rendered in flat vector art with subtle drop shadows on white background (#FAFAFA). Layout flows left-to-right in three major stages connected by bold directional arrows in dark slate (#334455).

**Stage 1 — Input & Chunking** (leftmost column, muted blue #4477AA): Two stacked rounded rectangles labeled "MIMIC-IV Preoperative Notes" and "Structured EHR Metadata" feed downward into a wider box labeled "Comorbidity-Entity-Aware Chunker" with a small annotation tag "boundary-preserving segmentation." Output arrows labeled "Candidate Chunks" exit rightward.

**Stage 2 — Retrieval Layer** (center column, teal #44AA99): A vertical stack of four parallel rounded boxes labeled "BM25 Retriever," "TF-IDF Retriever," "Dense Passage Retriever," and "Hybrid Retriever," all receiving the candidate chunks. Each box has a small italicized sub-label in light grey. All four boxes converge via merge arrows into a single wider box "Retrieved Passage Pool" at the bottom of this column.

**Stage 3 — Re-ranking & Classification** (rightmost column, soft purple #AA3377): A prominent rounded rectangle "ClinicalBERT Re-ranker" receives the passage pool. Below it, a box labeled "Comorbidity Classifier" outputs to a final box "Comorbidity Label Set" styled with a warm gold border (#CCBB44).

**Completeness Ceiling Module** (floating panel above Stage 3, warm accent #CCBB44 dashed border): A rectangular annotation box labeled "Completeness Ceiling Framework" with sub-labels "Documentation Completeness Score" and "Ceiling-Normalized Recall," connected by a dashed bidirectional arrow to the classifier box.

All boxes use rounded corners (8px radius), 11pt sans-serif labels (Inter or Helvetica), consistent padding, no gradients, professional conference-paper aesthetic.

## Usage Instructions

1. Copy the prompt above into an AI image generator (DALL-E 3, Midjourney, Ideogram, etc.)
2. Generate the image at high resolution (2048x1024 or similar landscape)
3. Save as `framework_diagram.png` in the same `charts/` folder
4. Insert into the paper's Method section using:
   - LaTeX: `\includegraphics[width=\textwidth]{charts/framework_diagram.png}`
   - Markdown: `![Framework Overview](charts/framework_diagram.png)`
