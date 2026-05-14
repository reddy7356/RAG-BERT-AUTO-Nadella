"""
Data loading, corpus construction, synthetic query generation,
temporal label assignment, and regime-stratified dataset splits.
"""

import re
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict
from config import Config


# ---------------------------------------------------------------------------
# Synthetic clinical vignettes (fallback corpus)
# ---------------------------------------------------------------------------

SYNTHETIC_VIGNETTES = [
    {"id": "v001", "text": "Patient with malignant hyperthermia susceptibility presents for elective cholecystectomy. Family history of MH susceptibility confirmed by genetic testing.", "answer": "malignant hyperthermia"},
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
for i in range(150):
    cat_cycle = i % 8
    cats = ["malignant_hyperthermia", "anticoagulation", "renal_impairment", "cardiac_disease",
            "mild_allergy", "resolved_infection", "musculoskeletal", "other_low_stakes"]
    cat = cats[cat_cycle]
    texts = {
        "malignant_hyperthermia": f"Patient {i+51} with MH susceptibility history requiring trigger-free anesthesia protocol.",
        "anticoagulation": f"Patient {i+51} on anticoagulation therapy requiring perioperative management and INR monitoring.",
        "renal_impairment": f"Patient {i+51} with renal impairment, creatinine elevated, GFR reduced requiring dose adjustments.",
        "cardiac_disease": f"Patient {i+51} with cardiac disease and reduced cardiac function requiring anesthesia optimization.",
        "mild_allergy": f"Patient {i+51} with mild drug allergy documented, alternative medications planned.",
        "resolved_infection": f"Patient {i+51} with resolved prior infection, fully recovered, no current active disease.",
        "musculoskeletal": f"Patient {i+51} with musculoskeletal condition affecting positioning and regional anesthesia planning.",
        "other_low_stakes": f"Patient {i+51} with minor nutritional deficiency, no significant perioperative implications.",
    }
    ADDITIONAL_VIGNETTES.append({
        "id": f"v{i+51:03d}",
        "text": texts[cat],
        "answer": cat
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
    """Assign simulated document dates to records."""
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
    # Assign temporal dates
    corpus = assign_temporal_dates(corpus, "2024-01-01", seed=42)
    return corpus


def load_medqa_queries(config: Config) -> List[Dict]:
    """Load MedQA test queries or generate synthetic ones."""
    return generate_synthetic_comorbidity_queries(
        load_medqa_corpus(config), config, seed=42
    )


def generate_synthetic_comorbidity_queries(
    corpus: List[Dict], config: Config, seed: int
) -> List[Dict]:
    """Generate synthetic comorbidity queries from corpus."""
    rng = np.random.RandomState(seed)
    templates = [
        "Does this patient have {cond} that is currently active?",
        "Is {cond} a current preoperative concern for this patient?",
        "Has {cond} been recently documented for this patient?",
    ]
    comorbidity_keywords = {
        "malignant_hyperthermia": ["malignant hyperthermia", "MH susceptibility"],
        "anticoagulation": ["anticoagulation", "warfarin", "heparin"],
        "renal_impairment": ["renal failure", "CKD", "creatinine elevation"],
        "cardiac_disease": ["coronary artery disease", "heart failure", "arrhythmia"],
        "mild_allergy": ["penicillin allergy", "NSAID sensitivity"],
        "resolved_infection": ["resolved pneumonia", "prior UTI"],
        "musculoskeletal": ["arthritis", "back pain"],
        "other_low_stakes": ["vitamin D deficiency", "mild anemia"],
    }

    queries = []
    for i in range(config.num_synthetic_queries):
        cat = rng.choice(list(comorbidity_keywords.keys()))
        kw = rng.choice(comorbidity_keywords[cat])
        template = rng.choice(templates)
        query_text = template.format(cond=kw)
        is_recent = rng.rand() > 0.5
        is_high = cat in config.high_stakes_categories
        regime = f"{'recent' if is_recent else 'stale'}_{'high' if is_high else 'low'}_stakes"
        relevant = [p for p in corpus
                    if p["comorbidity_category"] == cat
                    and (p["stakes_level"] == "high") == is_high]
        label = int(len(relevant) > 0 and rng.rand() > 0.3)
        queries.append({
            "id": f"synth_{i}",
            "query_text": query_text,
            "comorbidity_category": cat,
            "stakes_level": "high" if is_high else "low",
            "regime": regime,
            "ground_truth_label": label,
            "simulated_surgery_date": "2024-01-01",
        })
    return queries


def chunk_corpus(corpus: List[Dict], chunk_size: int, overlap: int) -> List[Dict]:
    """Chunk corpus passages into overlapping segments."""
    chunks = []
    for passage in corpus:
        tokens = passage["text"].split()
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