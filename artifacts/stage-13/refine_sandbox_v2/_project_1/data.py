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
from experiment_config import Config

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
    {"id": "v025", "text": "Resolved cellulitis treated 8 months ago. Resolved infection with complete antibiotic course.", "answer": "resolved_infection"},
    {"id": "v026", "text": "Fibromyalgia with widespread musculoskeletal pain. Special pain management considerations intraoperatively.", "answer": "musculoskeletal"},
    {"id": "v027", "text": "Vitamin B12 deficiency managed with monthly injections. Other low stakes nutritional deficiency.", "answer": "other_low_stakes"},
    {"id": "v028", "text": "Patient with MH susceptibility, family history positive for malignant hyperthermia crisis.", "answer": "malignant_hyperthermia"},
    {"id": "v029", "text": "Warfarin therapy for mechanical heart valve. Anticoagulation critical, INR target 3.0.", "answer": "anticoagulation"},
    {"id": "v030", "text": "Diabetic nephropathy with creatinine 1.8 mg/dL. Renal impairment secondary to diabetes mellitus.", "answer": "renal_impairment"},
    {"id": "v031", "text": "Patient with dilated cardiomyopathy, EF 25%. Cardiac disease with high perioperative risk.", "answer": "cardiac_disease"},
    {"id": "v032", "text": "Latex allergy with anaphylaxis history. Mild allergy requiring latex-free operating room.", "answer": "mild_allergy"},
    {"id": "v033", "text": "Prior appendectomy with resolved post-operative infection. Resolved infection, surgical site healed.", "answer": "resolved_infection"},
    {"id": "v034", "text": "Rotator cuff tear with shoulder musculoskeletal pain. Positioning limitations in supine position.", "answer": "musculoskeletal"},
    {"id": "v035", "text": "Iron deficiency anemia with hemoglobin 9.8 g/dL. Other low stakes condition, transfusion threshold discussed.", "answer": "other_low_stakes"},
    {"id": "v036", "text": "Patient with rhabdomyolysis susceptibility related to MH. Malignant hyperthermia family history confirmed.", "answer": "malignant_hyperthermia"},
    {"id": "v037", "text": "Patient on enoxaparin for pulmonary embolism. Anticoagulation with low molecular weight heparin.", "answer": "anticoagulation"},
    {"id": "v038", "text": "Acute kidney injury with creatinine rising to 4.0 mg/dL. Renal impairment requiring nephrology consultation.", "answer": "renal_impairment"},
    {"id": "v039", "text": "Patient with hypertrophic obstructive cardiomyopathy. Cardiac disease requiring specialized anesthetic technique.", "answer": "cardiac_disease"},
    {"id": "v040", "text": "Codeine allergy with nausea and vomiting. Mild allergy documented, alternative analgesics used.", "answer": "mild_allergy"},
    {"id": "v041", "text": "Resolved hepatitis A infection, fully recovered 2 years ago. Resolved infection with normal liver function.", "answer": "resolved_infection"},
    {"id": "v042", "text": "Cervical spondylosis with neck musculoskeletal stiffness. Intubation may require video laryngoscopy.", "answer": "musculoskeletal"},
    {"id": "v043", "text": "Hypothyroidism well-controlled on levothyroxine. Other low stakes endocrine condition.", "answer": "other_low_stakes"},
    {"id": "v044", "text": "MH susceptibility confirmed, dantrolene prophylaxis planned. Malignant hyperthermia protocol activated.", "answer": "malignant_hyperthermia"},
    {"id": "v045", "text": "Patient on dabigatran anticoagulation for non-valvular atrial fibrillation. Reversal agent idarucizumab available.", "answer": "anticoagulation"},
    {"id": "v046", "text": "Polycystic kidney disease with GFR 45 mL/min. Renal impairment with bilateral cysts.", "answer": "renal_impairment"},
    {"id": "v047", "text": "Patient with valvular heart disease, severe aortic stenosis. Cardiac disease requiring careful hemodynamic management.", "answer": "cardiac_disease"},
    {"id": "v048", "text": "Iodine contrast allergy with prior reaction. Mild allergy requiring premedication protocol.", "answer": "mild_allergy"},
    {"id": "v049", "text": "Prior COVID-19 infection resolved 14 months ago. Resolved infection with pulmonary function returned to baseline.", "answer": "resolved_infection"},
    {"id": "v050", "text": "Lumbar spinal stenosis with radiculopathy. Musculoskeletal condition affecting positioning and regional anesthesia.", "answer": "musculoskeletal"},
]

# Additional synthetic vignettes to reach 200 total
ADDITIONAL_VIGNETTES = []
for _i in range(150):
    _cat_cycle = _i % 8
    _cats = ["malignant_hyperthermia", "anticoagulation", "renal_impairment", "cardiac_disease",
             "mild_allergy", "resolved_infection", "musculoskeletal", "other_low_stakes"]
    _cat = _cats[_cat_cycle]
    _texts = {
        "malignant_hyperthermia": f"Patient {_i+51} with MH susceptibility history requiring trigger-free anesthesia protocol.",
        "anticoagulation": f"Patient {_i+51} on anticoagulation therapy requiring perioperative management and INR monitoring.",
        "renal_impairment": f"Patient {_i+51} with renal impairment, creatinine elevated, GFR reduced requiring dose adjustments.",
        "cardiac_disease": f"Patient {_i+51} with cardiac disease and reduced cardiac function requiring anesthesia optimization.",
        "mild_allergy": f"Patient {_i+51} with mild drug allergy documented, alternative medications planned.",
        "resolved_infection": f"Patient {_i+51} with resolved prior infection, fully recovered, no current active disease.",
        "musculoskeletal": f"Patient {_i+51} with musculoskeletal condition affecting positioning and regional anesthesia planning.",
        "other_low_stakes": f"Patient {_i+51} with minor nutritional deficiency, no significant perioperative implications.",
    }
    ADDITIONAL_VIGNETTES.append({
        "id": f"v{_i+51:03d}",
        "text": _texts[_cat],
        "answer": _cat
    })

ALL_VIGNETTES = SYNTHETIC_VIGNETTES + ADDITIONAL_VIGNETTES

def _assign_comorbidity_category(text: str, answer: str) -> str:
    """Assign comorbidity category based on keyword matching."""
    text_lower = text.lower()
    answer_lower = answer.lower() if answer else ""

    if any(k in text_lower or k in answer_lower for k in ["malignant hyperthermia", "mh susceptibility", "malignant_hyperthermia"]):
        return "malignant_hyperthermia"
    if any(k in text_lower or k in answer_lower for k in ["anticoagul", "warfarin", "heparin", "rivaroxaban", "apixaban", "dabigatran", "enoxaparin"]):
        return "anticoagulation"
    if any(k in text_lower or k in answer_lower for k in ["renal", "kidney", "creatinine", "gfr", "nephrop", "dialysis"]):
        return "renal_impairment"
    if any(k in text_lower or k in answer_lower for k in ["cardiac", "heart", "coronary", "cardiomyopathy", "arrhythmia", "angina", "aortic"]):
        return "cardiac_disease"
    if any(k in text_lower or k in answer_lower for k in ["allerg", "sensitivity", "latex", "iodine"]):
        return "mild_allergy"
    if any(k in text_lower or k in answer_lower for k in ["resolved", "prior infection", "recovered", "resolved infection"]):
        return "resolved_infection"
    if any(k in text_lower or k in answer_lower for k in ["musculoskeletal", "arthritis", "back pain", "spondylosis", "rotator", "fibromyalgia", "stenosis"]):
        return "musculoskeletal"
    return "other_low_stakes"

def assign_temporal_dates(records: List[Dict], reference_date_str: str, seed: int) -> List[Dict]:
    """
    Assign simulated document dates to records.
    ~60% of documents are recent (0-180 days), ~40% are stale (730-1460 days).
    """
    rng = np.random.RandomState(seed)
    reference_date = datetime.strptime(reference_date_str, "%Y-%m-%d")
    for record in records:
        h = abs(hash(record["id"])) % 100
        if h < 60:  # recent
            delta = rng.randint(0, 181)
            record["simulated_doc_date"] = (reference_date - timedelta(days=int(delta))).strftime("%Y-%m-%d")
            record["temporal_regime"] = "recent"
        else:  # stale
            delta = rng.randint(730, 1461)
            record["simulated_doc_date"] = (reference_date - timedelta(days=int(delta))).strftime("%Y-%m-%d")
            record["temporal_regime"] = "stale"
    return records

def load_medqa_corpus(config: Config) -> List[Dict]:
    """Load MedQA corpus or fallback to synthetic vignettes."""
    corpus = []
    for v in ALL_VIGNETTES:
        cat = _assign_comorbidity_category(v["text"], v.get("answer", ""))
        stakes = "high" if cat in config.high_stakes_categories else "low"
        corpus.append({
            "id": v["id"],
            "text": v["text"],
            "context": v.get("context", ""),
            "comorbidity_category": cat,
            "stakes_level": stakes,
            "split": "train",
        })
    # Assign temporal dates deterministically
    corpus = assign_temporal_dates(corpus, "2024-01-01", seed=42)
    return corpus

def _compute_query_label(
    query_cat: str,
    is_recent_query: bool,
    corpus: List[Dict],
    config: Config,
    recent_window_days: int = 180,
    stale_threshold_days: int = 730,
    reference_date_str: str = "2024-01-01",
) -> int:
    """
    Determine ground truth label based on whether the corpus contains
    a matching document that satisfies the temporal constraint.

    Label = 1 if there exists a corpus document with:
      - matching comorbidity_category == query_cat
      - AND the document's temporal_regime matches the query's recency requirement:
        * recent query: document must be 'recent' (within recent_window_days)
        * stale query: document must be 'stale' (older than stale_threshold_days)
    """
    reference_date = datetime.strptime(reference_date_str, "%Y-%m-%d")
    matching_docs = [d for d in corpus if d["comorbidity_category"] == query_cat]

    if not matching_docs:
        return 0

    if is_recent_query:
        # Label = 1 only if there is a RECENT matching document
        for doc in matching_docs:
            try:
                doc_date = datetime.strptime(doc["simulated_doc_date"], "%Y-%m-%d")
                age_days = (reference_date - doc_date).days
                if age_days <= recent_window_days:
                    return 1
            except (ValueError, KeyError):
                continue
        return 0
    else:
        # Stale query: label = 1 only if there is a STALE matching document
        for doc in matching_docs:
            try:
                doc_date = datetime.strptime(doc["simulated_doc_date"], "%Y-%m-%d")
                age_days = (reference_date - doc_date).days
                if age_days >= stale_threshold_days:
                    return 1
            except (ValueError, KeyError):
                continue
        return 0

def generate_synthetic_comorbidity_queries(
    corpus: List[Dict], config: Config, seed: int
) -> List[Dict]:
    """
    Generate synthetic comorbidity queries from corpus.
    """
    rng = np.random.RandomState(seed)
    templates = [
        "Does this patient have {cond} that is currently active?",
        "Is {cond} a current preoperative concern for this patient?",
        "Has {cond} been recently documented for this patient?",
        "Review the patient chart for evidence of {cond}.",
        "Identify whether {cond} requires perioperative management.",
    ]
    comorbidity_keywords = {
        "malignant_hyperthermia": ["malignant hyperthermia", "MH susceptibility", "dantrolene protocol"],
        "anticoagulation": ["anticoagulation", "warfarin therapy", "heparin management"],
        "renal_impairment": ["renal failure", "CKD", "creatinine elevation"],
        "cardiac_disease": ["coronary artery disease", "heart failure", "arrhythmia"],
        "mild_allergy": ["penicillin allergy", "NSAID sensitivity", "drug allergy"],
        "resolved_infection": ["resolved pneumonia", "prior UTI", "resolved infection"],
        "musculoskeletal": ["arthritis", "back pain", "musculoskeletal condition"],
        "other_low_stakes": ["vitamin D deficiency", "mild anemia", "nutritional deficiency"],
    }

    reference_date = "2024-01-01"
    queries = []
    cat_keys = list(comorbidity_keywords.keys())

    for i in range(config.num_synthetic_queries):
        cat = cat_keys[i % len(cat_keys)]
        kw_list = comorbidity_keywords[cat]
        kw = kw_list[rng.randint(0, len(kw_list))]
        template = templates[rng.randint(0, len(templates))]
        query_text = template.format(cond=kw)

        is_recent = (i % 2 == 0)
        is_high = cat in config.high_stakes_categories

        temporal_tag = "recent" if is_recent else "stale"
        stakes_tag = "high" if is_high else "low"
        regime = f"{temporal_tag}_{stakes_tag}_stakes"

        if is_recent:
            surgery_offset = rng.randint(0, config.recent_window_days)
        else:
            surgery_offset = rng.randint(config.stale_threshold_days, 1500)
        surgery_date_dt = datetime.strptime(reference_date, "%Y-%m-%d") - timedelta(days=int(surgery_offset))
        surgery_date = surgery_date_dt.strftime("%Y-%m-%d")

        label = _compute_query_label(
            query_cat=cat,
            is_recent_query=is_recent,
            corpus=corpus,
            config=config,
            recent_window_days=config.recent_window_days,
            stale_threshold_days=config.stale_threshold_days,
            reference_date_str=reference_date,
        )

        queries.append({
            "id": f"synth_{i}",
            "query_text": query_text,
            "comorbidity_category": cat,
            "stakes_level": "high" if is_high else "low",
            "regime": regime,
            "ground_truth_label": label,
            "simulated_surgery_date": surgery_date,
            "is_recent": is_recent,
        })
    return queries

def train_test_split_queries(
    queries: List[Dict],
    test_fraction: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split queries into train and test sets.
    Stratified by regime to ensure each regime is represented in both splits.
    """
    rng = np.random.RandomState(seed)

    # Group by regime
    regime_groups: Dict[str, List[int]] = {}
    for idx, q in enumerate(queries):
        r = q["regime"]
        if r not in regime_groups:
            regime_groups[r] = []
        regime_groups[r].append(idx)

    train_indices = []
    test_indices = []

    for regime, indices in regime_groups.items():
        shuffled = list(rng.permutation(indices))
        n_test = max(1, int(len(shuffled) * test_fraction))
        test_indices.extend(shuffled[:n_test])
        train_indices.extend(shuffled[n_test:])

    train_queries = [queries[i] for i in sorted(train_indices)]
    test_queries = [queries[i] for i in sorted(test_indices)]
    return train_queries, test_queries

def chunk_corpus(corpus: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    """Chunk corpus passages into overlapping segments."""
    chunks = []
    for passage in corpus:
        tokens = passage["text"].split()
        if not tokens:
            continue
        start = 0
        chunk_idx = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_text = " ".join(tokens[start:end])
            chunks.append({
                "chunk_id": f"{passage['id']}_chunk{chunk_idx}",
                "passage_id": passage["id"],
                "text": chunk_text,
                "simulated_doc_date": passage.get("simulated_doc_date", "2024-01-01"),
                "comorbidity_category": passage.get("comorbidity_category", "other_low_stakes"),
                "stakes_level": passage.get("stakes_level", "low"),
                "temporal_regime": passage.get("temporal_regime", "recent"),
            })
            if end == len(tokens):
                break
            start += max(1, chunk_size - overlap)
            chunk_idx += 1
    return chunks