Looking at the error, `main.py` calls `run_experiment()` but that function is never defined. I need to implement the full experiment runner in `main.py`.

```python
"""
Main experiment runner for comorbidity detection RAG comparison.
"""

import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Inline Config (no external experiment_config dependency)
# ---------------------------------------------------------------------------

class Config:
    # Seeds
    seed_list = [0, 1, 2]

    # Dataset / corpus
    num_synthetic_queries = 75
    num_corpus_documents = 200

    # BM25 (baseline_1)
    bm25_k1 = 1.5
    bm25_b = 0.75
    bm25_top_k = 5

    # Dense RAG (baseline_2)
    dense_cosine_threshold = 0.70
    dense_top_k = 5

    # Method 1 — Recall-Optimized Asymmetric Safety RAG
    recall_cosine_threshold_base = 0.50
    recall_high_stakes_reduction = 0.10
    recall_decision_threshold = 0.35
    recall_top_k_max = 10
    recall_fn_penalty_weight = 2.0
    recall_chunk_size = 512
    recall_chunk_overlap = 64

    # Method 2 — Temporal Provenance Decay RAG
    temporal_combined_threshold = 0.40
    temporal_cosine_weight = 0.70
    temporal_recency_weight = 0.30
    temporal_decay_halflife_days = 365
    temporal_top_k = 5
    temporal_chunk_size = 256
    temporal_chunk_overlap = 32

    # Evaluation
    high_stakes_categories = [
        "malignant_hyperthermia",
        "anticoagulation",
        "renal_impairment",
        "cardiac_disease",
    ]
    low_stakes_categories = [
        "mild_allergy",
        "resolved_infection",
        "musculoskeletal",
        "other_low_stakes",
    ]
    classification_threshold = 0.50
    recent_window_days = 180
    stale_threshold_days = 730

# ---------------------------------------------------------------------------
# Minimal inline implementations to avoid import issues
# ---------------------------------------------------------------------------

import math
from datetime import datetime, timedelta
from collections import defaultdict as _defaultdict

def _tokenize(text: str) -> List[str]:
    return text.lower().split()

class TFIDFVectorizer:
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf = None
        self._fitted = False

    def fit(self, texts: List[str]):
        tokenized = [_tokenize(t) for t in texts]
        N = len(tokenized)
        df: Dict[str, int] = _defaultdict(int)
        for tokens in tokenized:
            for tok in set(tokens):
                df[tok] += 1
        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        idf_vals = np.zeros(len(self.vocab), dtype=np.float32)
        for term, idx in self.vocab.items():
            idf_vals[idx] = math.log((N + 1) / (df[term] + 1)) + 1.0
        self.idf = idf_vals
        self._fitted = True

    def transform(self, texts: List[str]) -> np.ndarray:
        assert self._fitted
        V = len(self.vocab)
        mat = np.zeros((len(texts), V), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = _tokenize(text)
            tf: Dict[str, int] = _defaultdict(int)
            for tok in tokens:
                tf[tok] += 1
            for tok, count in tf.items():
                if tok in self.vocab:
                    j = self.vocab[tok]
                    mat[i, j] = (count / max(len(tokens), 1)) * self.idf[j]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)

class BM25Engine:
    def __init__(self, corpus_texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(t) for t in corpus_texts]
        self.doc_lengths = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avgdl = float(np.mean(self.doc_lengths)) if len(self.doc_lengths) > 0 else 1.0
        N = len(corpus_texts)
        inverted: Dict[str, list] = _defaultdict(list)
        df: Dict[str, int] = _defaultdict(int)
        for doc_idx, tokens in enumerate(self.doc_tokens):
            tf_map: Dict[str, int] = _defaultdict(int)
            for tok in tokens:
                tf_map[tok] += 1
            for tok, tf_val in tf_map.items():
                inverted[tok].append((doc_idx, tf_val))
                df[tok] += 1
        self.inverted_index = dict(inverted)
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1.0)

    def score(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        q_tokens = _tokenize(query)
        scores: Dict[int, float] = _defaultdict(float)
        for tok in q_tokens:
            if tok not in self.idf:
                continue
            idf_val = self.idf[tok]
            for doc_idx, tf_val in self.inverted_index.get(tok, []):
                dl = self.doc_lengths[doc_idx]
                denom = tf_val + self.k1 * ((1.0 - self.b) + self.b * dl / self.avgdl)
                scores[doc_idx] += idf_val * (tf_val * (self.k1 + 1.0)) / denom
        if not scores:
            return [(i, 0.0) for i in range(min(top_k, len(self.doc_tokens)))]
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]

# ---------------------------------------------------------------------------
# Corpus and query builders
# ---------------------------------------------------------------------------

HIGH_STAKES = {
    "malignant_hyperthermia": [
        "malignant hyperthermia susceptibility", "MH susceptibility", "dantrolene protocol",
        "RYR1 mutation", "trigger-free anesthesia", "halothane sensitivity",
    ],
    "anticoagulation": [
        "warfarin therapy", "anticoagulation management", "heparin bridging",
        "rivaroxaban anticoagulation", "apixaban therapy", "INR elevated",
        "dabigatran anticoagulation", "enoxaparin prophylaxis",
    ],
    "renal_impairment": [
        "chronic kidney disease", "renal impairment", "creatinine elevated",
        "eGFR reduced", "dialysis dependent", "nephropathy",
        "CKD stage 3", "renal failure",
    ],
    "cardiac_disease": [
        "coronary artery disease", "heart failure", "reduced ejection fraction",
        "myocardial infarction history", "cardiac arrhythmia", "aortic stenosis",
        "cardiomyopathy", "unstable angina",
    ],
}

LOW_STAKES = {
    "mild_allergy": [
        "penicillin allergy", "mild drug allergy", "seasonal allergies",
        "NSAID sensitivity", "latex allergy", "iodine contrast allergy",
    ],
    "resolved_infection": [
        "resolved pneumonia", "prior urinary tract infection", "resolved cellulitis",
        "completed antibiotic course", "resolved sinusitis", "prior COVID-19 resolved",
    ],
    "musculoskeletal": [
        "chronic low back pain", "lumbar arthritis", "knee osteoarthritis",
        "rotator cuff tear", "cervical spondylosis", "fibromyalgia",
    ],
    "other_low_stakes": [
        "vitamin D deficiency", "mild anemia", "iron deficiency",
        "hypothyroidism controlled", "vitamin B12 deficiency", "mild obesity",
    ],
}

ALL_COMORBIDITIES = {**HIGH_STAKES, **LOW_STAKES}

SURGERY_TYPES = [
    "elective knee replacement", "laparoscopic cholecystectomy",
    "hip arthroplasty", "hernia repair", "thyroidectomy",
    "colectomy", "spinal fusion", "cataract surgery",
]

REFERENCE_DATE = datetime(2024, 1, 1)

def _make_note(doc_id: int, category: str, phrase: str,
               has_comorbidity: bool, recency: str, rng: np.random.RandomState) -> Dict:
    age = int(rng.randint(35, 85))
    gender = rng.choice(["male", "female"])
    surgery = rng.choice(SURGERY_TYPES)

    if recency == "recent":
        days_back = int(rng.randint(7, 181))
    else:
        days_back = int(rng.randint(730, 1461))

    doc_date = REFERENCE_DATE - timedelta(days=days_back)

    if has_comorbidity:
        temporal_phrase = "currently" if recency == "recent" else "history of"
        comorbidity_text = (
            f"Patient is {temporal_phrase} {phrase}. "
            f"This condition requires perioperative management. "
        )
    else:
        comorbidity_text = (
            f"No known {category.replace('_', ' ')} identified. "
            f"Patient denies related symptoms. "
        )

    text = (
        f"PREOPERATIVE NOTE Date: {doc_date.strftime('%Y-%m-%d')} "
        f"Patient: {age}-year-old {gender} "
        f"Procedure: {surgery}. "
        f"{comorbidity_text}"
        f"ASA classification reviewed for {surgery}."
    )

    stakes = "high" if category in HIGH_STAKES else "low"
    return {
        "doc_id": f"doc_{doc_id:04d}",
        "text": text,
        "category": category,
        "stakes": stakes,
        "has_comorbidity": has_comorbidity,
        "label": 1 if has_comorbidity else 0,
        "recency": recency,
        "doc_date": doc_date.strftime("%Y-%m-%d"),
        "days_back": days_back,
    }

def build_corpus(n_documents: int = 200, seed: int = 42) -> List[Dict]:
    rng = np.random.RandomState(seed)
    corpus = []
    categories = list(ALL_COMORBIDITIES.keys())
    doc_id = 0
    for i in range(n_documents):
        cat = categories[i % len(categories)]
        phrases = ALL_COMORBIDITIES[cat]
        phrase = phrases[rng.randint(0, len(phrases))]
        recency = "recent" if i % 2 == 0 else "stale"
        has_comorbidity = bool(rng.randint(0, 2))
        note = _make_note(doc_id, cat, phrase, has_comorbidity, recency, rng)
        corpus.append(note)
        doc_id += 1
    return corpus

def build_queries(corpus: List[Dict], n_queries: int = 75, seed: int = 42) -> List[Dict]:
    rng = np.random.RandomState(seed)
    categories = list(ALL_COMORBIDITIES.keys())

    templates = [
        "Does this patient have {cond} requiring perioperative management?",
        "Is {cond} documented in this preoperative patient?",
        "Retrieve notes mentioning {cond} for anesthesia planning.",
        "What is the patient's {cond} status before surgery?",
        "Identify {cond} risk factors in this surgical candidate.",
    ]

    queries = []
    for i in range(n_queries):
        cat = categories[i % len(categories)]
        phrases = ALL_COMORBIDITIES[cat]
        phrase = phrases[rng.randint(0, len(phrases))]
        template = templates[i % len(templates)]
        query_text = template.format(cond=phrase)
        stakes = "high" if cat in HIGH_STAKES else "low"
        recency = "recent" if i % 2 == 0 else "stale"
        label = _compute_label(cat, recency, corpus)
        queries.append({
            "query_id": i,
            "text": query_text,
            "category": cat,
            "stakes": stakes,
            "recency": recency,
            "label": label,
            "keywords": ALL_COMORBIDITIES[cat],
        })
    return queries

def _compute_label(category: str, recency: str, corpus: List[Dict]) -> int:
    for doc in corpus:
        if doc["category"] == category and doc["has_comorbidity"]:
            if recency == "recent" and doc["recency"] == "recent":
                return 1
            elif recency == "stale" and doc["recency"] == "stale":
                return 1
    return 0

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _safe_div(num: float, denom: float, default: float = 0.0) -> float:
    return num / denom if denom != 0 else default

def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    y_true_arr = np.array(y_true, dtype=int)
    y_pred_arr = np.array(y_pred, dtype=int)
    tp = int(np.sum((y_pred_arr == 1) & (y_true_arr == 1)))
    fp = int(np.sum((y_pred_arr == 1) & (y_true_arr == 0)))
    tn = int(np.sum((y_pred_arr == 0) & (y_true_arr == 0)))
    fn = int(np.sum((y_pred_arr == 0) & (y_true_arr == 1)))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    omission_commission_ratio = _safe_div(float(fn), float(fp), default=float(fn) * 10.0 + 1.0)
    commission_omission_ratio = _safe_div(float(fp), float(fn), default=0.0)
    return {
        "tp": float(tp), "fp": float(fp), "tn": float(tn), "fn": float(fn),
        "precision": precision, "recall": recall, "f1": f1,
        "omission_commission_ratio": omission_commission_ratio,
        "commission_omission_ratio": commission_omission_ratio,
        "n":