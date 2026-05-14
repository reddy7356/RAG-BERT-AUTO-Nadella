"""
Data loading, corpus construction, synthetic query generation,
temporal label assignment, and regime-stratified dataset splits.

Label generation: ground truth is determined by whether the corpus contains
a matching comorbidity document satisfying the temporal constraint.
- recent queries: label=1 only if a RECENT matching document exists
- stale queries: label=1 only if a STALE matching document exists
  (testing whether stale evidence is correctly identified as outdated)
"""

import re
import math
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
from config import Config

# ---------------------------------------------------------------------------
# Synthetic clinical vignettes (fallback corpus)
# ---------------------------------------------------------------------------

SYNTHETIC_VIGNETTES = [
    {"id": "v001", "text": "Patient with malignant hyperthermia susceptibility presents for elective cholecystectomy. Family history of MH susceptibility confirmed by genetic testing.", "answer": "malignant_hyperthermia"},
    {"id": "v002", "text": "Patient on warfarin anticoagulation therapy for atrial fibrillation. INR 2.5. Anticoagulation must be bridged perioperatively.", "answer": "anticoagulation"},
    {"id": "v003", "text": "Patient with chronic kidney disease stage 3, creatinine 2.1 mg/dL. Renal impairment requires dose adjustment of renally cleared medications.", "answer": "renal_impairment"},
    {"id": "v004", "text": "Patient with coronary artery disease and prior CABG. Cardiac disease with reduced ejection fraction 35%. Cardiology clearance obtained.", "answer": "cardiac_disease"},
    {"id": "v005", "text": "Patient reports penicillin allergy with rash. Mild allergy noted in chart. No anaphylaxis history.", "answer": "mild_allergy"},
    {"id": "v006", "text": "Patient had resolved pneumonia 18 months ago, now fully recovered. Resolved infection with no current respiratory compromise.", "answer": "resolved_infection"},
    {"id": "v007", "text": "Patient with chronic low back pain and lumbar arthritis. Musculoskeletal condition managed with physical therapy.", "answer": "musculoskeletal"},
    {"id": "v008", "text": "Patient with vitamin D deficiency, currently on supplementation. No significant comorbidities otherwise.", "answer": "other_low_stakes"},
    {"id": "v009", "text": "Patient has heparin-induced thrombocytopenia history. Anticoagulation management required with alternative agents.", "answer": "anticoagulation"},
    {"id": "v010", "text": "Patient with end-stage renal failure on hemodialysis three times weekly. Renal impairment severely limits drug clearance.", "answer": "renal_impairment"},
    {"id": "v011", "text": "Patient with heart failure with preserved ejection fraction. Cardiac disease managed with diuretics and ACE inhibitor.", "answer": "cardiac_disease"},
    {"id": "v012", "text": "Patient susceptible to malignant hyperthermia. Anesthesia team alerted, dantrolene on standby.", "answer": "malignant_hyperthermia"},
    {"id": "v013", "text": "Patient on rivaroxaban for deep vein thrombosis prophylaxis. Anticoagulation therapy ongoing.", "answer": "anticoagulation"},
    {"id": "v014", "text": "Mild anemia with hemoglobin 10.5 g/dL. No active bleeding. Other low stakes finding.", "answer": "other_low_stakes"},
    {"id": "v015", "text": "Patient with NSAID sensitivity causing gastric upset. Mild allergy to aspirin noted.", "answer": "mild_allergy"},
    {"id": "v016", "text": "Prior urinary tract infection resolved with antibiotics 6 months ago. Resolved infection, no current symptoms.", "answer": "resolved_infection"},
    {"id": "v017", "text": "Knee osteoarthritis limiting ambulation. Musculoskeletal condition requiring special positioning in OR.", "answer": "musculoskeletal"},
    {"id": "v018", "text": "Patient with elevated creatinine 3.2 mg/dL and proteinuria. Renal impairment with CKD stage 4.", "answer": "renal_impairment"},
    {"id": "v019", "text": "Patient with arrhythmia requiring pacemaker. Cardiac disease with device management considerations.", "answer": "cardiac_disease"},
    {"id": "v020", "text": "MH susceptibility confirmed by caffeine halothane contracture test. Malignant hyperthermia risk requires trigger-free anesthesia.", "answer": "malignant_hyperthermia"},
    {"id": "v021", "text": "Patient on apixaban for stroke prevention. Anticoagulation therapy requires perioperative bridging protocol.", "answer": "anticoagulation"},
    {"id": "v022", "text": "Chronic kidney disease with GFR 28 mL/min. Renal impairment affects contrast agent use.", "answer": "renal_impairment"},
    {"id": "v023", "text": "Patient with stable angina and coronary stents. Cardiac disease with dual antiplatelet therapy.", "answer": "cardiac_disease"},
    {"id": "v024", "text": "Sulfonamide allergy with urticaria. Mild allergy documented in medication list.", "answer": "mild_allergy"},
    {"id": "v025", "text": "Resolved cellulitis treated successfully. No active infection currently present.", "answer": "resolved_infection"},
    {"id": "v026", "text": "Patient with rotator cuff tear managed conservatively. Musculoskeletal condition with limited shoulder mobility.", "answer": "musculoskeletal"},
    {"id": "v027", "text": "Mild hyperlipidemia controlled with statin therapy. Low stakes metabolic condition.", "answer": "other_low_stakes"},
    {"id": "v028", "text": "Patient with malignant hyperthermia family history. Genetic counseling completed, RYR1 mutation confirmed.", "answer": "malignant_hyperthermia"},
    {"id": "v029", "text": "Patient on dabigatran for mechanical heart valve. Anticoagulation therapy critical to maintain.", "answer": "anticoagulation"},
    {"id": "v030", "text": "Diabetic nephropathy with creatinine 1.8 mg/dL. Renal impairment requires careful fluid management.", "answer": "renal_impairment"},
]


def chunk_corpus(corpus: List[Dict], chunk_size: int = 512, overlap: int = 64) -> List[Dict]:
    """
    Split corpus documents into overlapping chunks for retrieval.
    Each chunk inherits metadata from its parent document.
    """
    chunks = []
    for doc in corpus:
        text = doc.get("text", "")
        words = text.split()
        if len(words) <= chunk_size:
            chunk = dict(doc)
            chunk["chunk_id"] = f"{doc.get('id', 'doc')}_0"
            chunks.append(chunk)
        else:
            step = max(1, chunk_size - overlap)
            for i, start in enumerate(range(0, len(words), step)):
                chunk_words = words[start:start + chunk_size]
                chunk = dict(doc)
                chunk["text"] = " ".join(chunk_words)
                chunk["chunk_id"] = f"{doc.get('id', 'doc')}_{i}"
                chunks.append(chunk)
                if start + chunk_size >= len(words):
                    break
    return chunks


def assign_temporal_labels(corpus: List[Dict], recent_window_days: int = 180,
                            stale_threshold_days: int = 730) -> List[Dict]:
    """
    Assign temporal regime labels to corpus documents.
    Documents with 'days_ago' field are classified as recent or stale.
    """
    labeled = []
    for doc in corpus:
        doc = dict(doc)
        days_ago = doc.get("days_ago", None)
        if days_ago is None:
            # Try to infer from text
            doc["temporal_label"] = "unknown"
        elif days_ago <= recent_window_days:
            doc["temporal_label"] = "recent"
        elif days_ago >= stale_threshold_days:
            doc["temporal_label"] = "stale"
        else:
            doc["temporal_label"] = "intermediate"
        labeled.append(doc)
    return labeled


def build_regime_queries(corpus: List[Dict], num_queries: int = 75,
                          seed: int = 42) -> List[Dict]:
    """
    Build synthetic queries stratified by regime:
    - recent_high_stakes
    - recent_low_stakes
    - stale_high_stakes
    - stale_low_stakes
    
    Each query has: text, label (0/1), regime, stakes_level
    """
    rng = np.random.RandomState(seed)
    
    high_stakes_keywords = [
        "malignant hyperthermia", "anticoagulation", "warfarin", "renal impairment",
        "cardiac disease", "heart failure", "MH susceptibility", "dialysis",
        "heparin", "rivaroxaban", "apixaban", "CKD", "coronary artery disease"
    ]
    low_stakes_keywords = [
        "mild allergy", "resolved infection", "musculoskeletal", "back pain",
        "vitamin D", "hyperlipidemia", "anemia", "urticaria", "rhinitis"
    ]
    
    # Build pools of high-stakes and low-stakes docs
    high_stakes_answers = Config.high_stakes_categories
    low_stakes_answers = Config.low_stakes_categories
    
    high_docs = [d for d in corpus if d.get("answer", d.get("comorbidity", "")) in high_stakes_answers
                 or any(kw in d.get("text", "").lower() for kw in ["malignant hyperthermia", "anticoagulation", 
                        "warfarin", "renal impairment", "cardiac disease", "heart failure",
                        "mh susceptibility", "dialysis", "heparin", "rivaroxaban", "apixaban",
                        "ckd", "coronary artery disease", "renal_impairment", "cardiac_disease",
                        "anticoagulation", "malignant_hyperthermia"])]
    low_docs = [d for d in corpus if d not in high_docs]
    
    # Fallback: use all docs if pools are empty
    if not high_docs:
        high_docs = corpus[:len(corpus)//2] if corpus else []
    if not low_docs:
        low_docs = corpus[len(corpus)//2:] if corpus else []
    if not low_docs:
        low_docs = corpus
    
    queries = []
    regimes = ["recent_high_stakes", "recent_low_stakes", "stale_high_stakes", "stale_low_stakes"]
    queries_per_regime = max(1, num_queries // len(regimes))
    
    for regime in regimes:
        is_high = "high_stakes" in regime
        is_recent = "recent" in regime
        doc_pool = high_docs if is_high else low_docs
        
        if not doc_pool:
            doc_pool = corpus
        
        for i in range(queries_per_regime):
            doc = doc_pool[rng.randint(0, len(doc_pool))]
            text = doc.get("text", "")
            
            # Create query from document text (first 100 chars as query)
            words = text.split()
            query_words = words[:min(20, len(words))]
            query_text = " ".join(query_words)
            
            # Label: 1 if matching doc exists with correct temporal property
            temporal_label = doc.get("temporal_label", "unknown")
            if is_recent:
                label = 1 if temporal_label in ("recent", "unknown") else 0
            else:
                label = 1 if temporal_label in ("stale", "unknown") else 0
            
            stakes_level = "high" if is_high else "low"
            
            queries.append({
                "text": query_text,
                "label": label,
                "regime": regime,
                "stakes_level": stakes_level,
                "source_doc_id": doc.get("id", doc.get("chunk_id", "unknown")),
            })
    
    # Shuffle
    indices = list(range(len(queries)))
    rng.shuffle(indices)
    queries = [queries[i] for i in indices]
    
    return queries


def load_or_generate_corpus(seed: int = 42) -> List[Dict]:
    """
    Load corpus from synthetic vignettes and augment with generated data.
    Returns a list of document dicts with 'id', 'text', 'answer', 'days_ago'.
    """
    from data_generator import PreoperativeCorpusGenerator
    
    gen = PreoperativeCorpusGenerator(seed=seed)
    generated_docs = gen.generate_corpus(n_docs=120)
    
    # Combine with static vignettes
    static_docs = []
    for v in SYNTHETIC_VIGNETTES:
        doc = dict(v)
        # Assign random days_ago
        rng = np.random.RandomState(seed + hash(v["id"]) % 1000)
        if rng.random() < 0.5:
            doc["days_ago"] = int(rng.randint(7, 180))   # recent
        else:
            doc["days_ago"] = int(rng.randint(730, 1825))  # stale
        static_docs.append(doc)
    
    corpus = static_docs + generated_docs
    corpus = assign_temporal_labels(corpus)
    return corpus


def prepare_experiment_data(seed: int = 42, num_queries: int = 75) -> Tuple[List[Dict], List[Dict]]:
    """
    Prepare corpus and queries for experiment.
    Returns (corpus, queries).
    """
    corpus = load_or_generate_corpus(seed=seed)
    chunked = chunk_corpus(corpus, chunk_size=Config.recall_chunk_size,
                           overlap=Config.recall_chunk_overlap)
    queries = build_regime_queries(corpus, num_queries=num_queries, seed=seed)
    return chunked, queries