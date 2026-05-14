---
created: '2026-05-03T23:27:06+00:00'
evidence:
- stage-09/exp_plan.yaml
id: experiment_design-rc-20260503-231132-dd4402
run_id: rc-20260503-231132-dd4402
stage: 09-experiment_design
tags:
- experiment_design
- stage-09
- run-rc-20260
title: 'Stage 09: Experiment Design'
---

# Stage 09: Experiment Design

baselines:
- Full Fine-Tuning
- LoRA
- QLoRA
datasets:
- MMLU
- HellaSwag
- Alpaca
experiment_plan:
  baselines:
    baseline_1:
      description: 'Standard BM25 sparse retrieval (Okapi BM25) without any temporal
        recency weighting or comorbidity-graph re-ranking. Represents the pre-neural
        clinical information retrieval standard and the ''no temporal awareness''
        null condition for Hypothesis 2. Retrieved chunks passed directly to a BioBERT-base
        classifier for comorbidity presence prediction.

        '
      implementation_spec:
        algorithm_steps:
        - 1. Tokenize corpus documents using clinical stopword-filtered BM25 tokenizer
        - 2. Build inverted index over MedQA corpus passages
        - 3. For each query, retrieve top-K passages by BM25 score (K=5)
        - 4. Concatenate query + retrieved passages as [CLS] query [SEP] passage1
          ... [SEP]
        - 5. Pass concatenated input to BioBERT-base-uncased encoder
        - 6. Apply linear classification head on [CLS] token for binary comorbidity
          presence
        - 7. Output probability score; threshold at 0.5 for commission/omission scoring
        class_name: BM25SparseRetrievalClassifier
        differentiator: 'No dense retrieval, no temporal scoring, no threshold tuning.
          Pure lexical retrieval + pretrained clinical encoder. Establishes the floor
          for directional error asymmetry measurement.

          '
        key_hyperparameters:
          b: 0.75
          biobert_model: dmis-lab/biobert-base-cased-v1.2
          classification_lr: 2.0e-05
          k1: 1.5
          max_seq_length: 512
          top_k_passages: 5
        key_methods:
        - __init__
        - index_corpus
        - retrieve
        - classify
        - predict
        loss_function: L = BCE(sigmoid(W * h_CLS + b), y_label)
      name: BM25_sparse_retrieval_no_temporal_scoring
      reference: 'Robertson & Zaragoza (2009) BM25; BioBERT: Lee et al. (2020) Bioinformatics'
      why_competitive: 'BM25 remains a strong baseline in clinical IR and is used
        in production EHR search systems. BioBERT is a well-validated clinical NLP
        backbone. This is the ''no RAG, no temporal'' lower bound.

        '
    baseline_2:
      description: 'Standard dense passage retrieval using sentence-transformers (all-MiniLM-L6-v2
        fine-tuned on clinical text) with fixed cosine similarity threshold (0.70)
        and no temporal recency weighting. Represents the ''modern RAG without temporal
        awareness'' condition — the direct ablation target for Hypothesis 2. This
        is the current near-SOTA approach for clinical QA retrieval pipelines as of
        2024.

        '
      implementation_spec:
        algorithm_steps:
        - 1. Encode all corpus passages with sentence-transformer (clinical fine-tuned
          MiniLM)
        - 2. Store passage embeddings in FAISS flat index
        - 3. For each query, encode query and compute cosine similarity to all passages
        - 4. Retrieve passages with cosine similarity > fixed_threshold (0.70)
        - 5. If no passages exceed threshold, return top-1 regardless (fallback)
        - 6. Concatenate query + retrieved passages and pass to BioBERT classifier
        - 7. Binary comorbidity presence prediction via [CLS] linear head
        class_name: DenseRetrievalRAGClassifier
        differentiator: 'Dense retrieval replaces BM25 but threshold is fixed at 0.70
          with no temporal weighting. Isolates the effect of dense vs. sparse retrieval
          independent of temporal provenance.

          '
        key_hyperparameters:
          classification_lr: 2.0e-05
          cosine_threshold: 0.7
          encoder_model: sentence-transformers/all-MiniLM-L6-v2
          faiss_index_type: IndexFlatIP
          max_seq_length: 512
          top_k_passages: 5
        key_methods:
        - __init__
        - encode_corpus
        - retrieve_by_cosine
        - classify
        - predict
        loss_function: L = BCE(sigmoid(W * h_CLS + b), y_label)
      name: dense_retrieval_cosine_threshold_RAG_no_temporal
      reference: 'Reimers & Gurevych (2019) Sentence-BERT; Clinical RAG: Zakka et
        al. (2024) ''Almanac: Retrieval-Augmented Language Models for Clinical Medicine'',
        NEJM AI 2024 — represents current SOTA clinical RAG without temporal scoring.

        '
      why_competitive: 'Dense retrieval with sentence transformers outperforms BM25
        on most clinical NLP benchmarks and represents the current standard for clinical
        RAG pipelines. Zakka et al. (2024) is the most relevant recent SOTA comparison.

        '
  datasets:
    factorial_design:
      grid:
      - regime: recent × high_stakes
      - regime: recent × low_stakes
      - regime: stale × high_stakes
      - regime: stale × low_stakes
      note: 'Full 2×2 factorial grid allows isolation of temporal recency effects
        from comorbidity stakes ef

... (truncated, see full artifact)
