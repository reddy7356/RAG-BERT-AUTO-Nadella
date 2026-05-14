"""Synthetic preoperative clinical corpus generator."""
import numpy as np
from datetime import datetime, timedelta

HIGH_STAKES = {
    "malignant_hyperthermia": [
        "Patient susceptible to malignant hyperthermia, RYR1 mutation confirmed, trigger-free anesthesia required.",
        "Known MH susceptibility, family history positive, dantrolene on standby for procedure.",
        "Malignant hyperthermia risk identified, halothane and succinylcholine contraindicated.",
        "MH susceptibility confirmed by caffeine halothane contracture test, anesthesia team alerted.",
        "Patient with rhabdomyolysis susceptibility related to MH, volatile anesthetics avoided.",
    ],
    "anticoagulation": [
        "Patient on warfarin anticoagulation for atrial fibrillation, INR 2.5, bridging required.",
        "Heparin-induced thrombocytopenia history, alternative anticoagulation with argatroban.",
        "Rivaroxaban therapy for DVT prophylaxis, last dose timing critical perioperatively.",
        "Apixaban for stroke prevention, reversal agent andexanet alfa available if needed.",
        "Dabigatran anticoagulation for non-valvular AF, idarucizumab reversal agent on hand.",
    ],
    "renal_impairment": [
        "Chronic kidney disease stage 3, creatinine 2.1 mg/dL, dose adjustments required.",
        "End-stage renal failure on hemodialysis three times weekly, drug clearance severely limited.",
        "Diabetic nephropathy with GFR 28 mL/min, contrast agents contraindicated.",
        "Acute kidney injury, creatinine rising to 4.0 mg/dL, nephrology consultation obtained.",
        "Polycystic kidney disease with elevated creatinine, renally cleared medications adjusted.",
    ],
    "cardiac_disease": [
        "Coronary artery disease with prior CABG, ejection fraction 35%, cardiology clearance obtained.",
        "Heart failure with preserved ejection fraction, diuretics and ACE inhibitor therapy.",
        "Hypertrophic obstructive cardiomyopathy, specialized anesthetic technique required.",
        "Severe aortic stenosis, careful hemodynamic management planned for procedure.",
        "Dilated cardiomyopathy EF 25%, high perioperative cardiac risk, ICU postoperatively.",
    ],
}

LOW_STAKES = {
    "mild_allergy": [
        "Penicillin allergy with mild rash, no anaphylaxis, alternative antibiotics planned.",
        "NSAID sensitivity causing gastric upset, documented in medication allergy list.",
        "Latex allergy with prior urticaria, latex-free operating room arranged.",
        "Iodine contrast allergy with prior reaction, premedication protocol ordered.",
        "Sulfonamide allergy with urticaria, alternative sulfa-free medications substituted.",
    ],
    "resolved_infection": [
        "Resolved pneumonia 18 months ago, pulmonary function returned to baseline.",
        "Prior urinary tract infection treated with antibiotics, no current symptoms.",
        "Resolved cellulitis treated 8 months ago, complete antibiotic course completed.",
        "Prior COVID-19 infection resolved 14 months ago, no long-COVID symptoms.",
        "Resolved hepatitis A infection fully recovered 2 years ago, normal liver function.",
    ],
    "musculoskeletal": [
        "Chronic low back pain and lumbar arthritis, managed with physical therapy.",
        "Knee osteoarthritis limiting ambulation, special positioning required in OR.",
        "Cervical spondylosis with neck stiffness, video laryngoscopy may be needed.",
        "Rotator cuff tear with shoulder pain, positioning limitations in supine position.",
        "Lumbar spinal stenosis with radiculopathy, regional anesthesia considerations.",
    ],
    "other_low_stakes": [
        "Vitamin D deficiency on supplementation, no significant perioperative implications.",
        "Mild anemia hemoglobin 10.5 g/dL, no active bleeding, transfusion threshold discussed.",
        "Hypothyroidism well-controlled on levothyroxine, TSH within normal limits.",
        "Iron deficiency anemia hemoglobin 9.8 g/dL, preoperative iron infusion completed.",
        "Vitamin B12 deficiency managed with monthly injections, neurological exam normal.",
    ],
}

TEMPORAL_RECENT = ["currently active", "diagnosed 2 months ago", "ongoing therapy",
                   "present condition", "started 6 weeks ago", "recent diagnosis"]
TEMPORAL_STALE  = ["history of", "previously diagnosed 4 years ago", "resolved 3 years ago",
                   "former condition", "historical record", "5 years ago noted"]

SURGERY_TYPES = ["elective knee replacement", "laparoscopic cholecystectomy",
                 "hip arthroplasty", "hernia repair", "thyroidectomy",
                 "colectomy", "spinal fusion", "coronary artery bypass graft"]

def build_corpus(seed: int = 42) -> list:
    rng = np.random.RandomState(seed)
    ref = datetime(2024, 1, 1)
    corpus = []
    doc_id = 0

    all_cats = {}
    for k, v in HIGH_STAKES.items():
        all_cats[k] = {"texts": v, "stakes": "high"}
    for k, v in LOW_STAKES.items():
        all_cats[k] = {"texts": v, "stakes": "low"}

    for cat, info in all_cats.items():
        for recency in ["recent", "stale"]:
            for i, base_text in enumerate(info["texts"]):
                # temporal phrase
                if recency == "recent":
                    tphrase = TEMPORAL_RECENT[rng.randint(0, len(TEMPORAL_RECENT))]
                    days_back = int(rng.randint(7, 180))
                else:
                    tphrase = TEMPORAL_STALE[rng.randint(0, len(TEMPORAL_STALE))]
                    days_back = int(rng.randint(730, 1460))

                surgery = SURGERY_TYPES[rng.randint(0, len(SURGERY_TYPES))]
                doc_date = (ref - timedelta(days=days_back)).strftime("%Y-%m-%d")
                text = (f"Preoperative assessment for {surgery}. "
                        f"Clinical finding ({tphrase}): {base_text} "
                        f"Assessment date: {doc_date}.")
                corpus.append({
                    "id": f"doc_{doc_id:04d}",
                    "text": text,
                    "comorbidity_category": cat,
                    "stakes": info["stakes"],
                    "recency": recency,
                    "date": doc_date,
                    "days_back": days_back,
                })
                doc_id += 1

    # Add negative (no-comorbidity) docs
    for i in range(40):
        surgery = SURGERY_TYPES[rng.randint(0, len(SURGERY_TYPES))]
        days_back = int(rng.randint(7, 400))
        doc_date = (ref - timedelta(days=days_back)).strftime("%Y-%m-%d")
        text = (f"Preoperative assessment for {surgery}. "
                f"No significant comorbidities noted. "
                f"Routine workup completed. Assessment date: {doc_date}.")
        corpus.append({
            "id": f"doc_{doc_id:04d}",
            "text": text,
            "comorbidity_category": "none",
            "stakes": "low",
            "recency": "recent" if days_back < 180 else "stale",
            "date": doc_date,
            "days_back": days_back,
        })
        doc_id += 1

    return corpus

def build_queries(corpus: list, n_queries: int = 120, seed: int = 42) -> list:
    rng = np.random.RandomState(seed)
    ref = datetime(2024, 1, 1)

    templates = [
        "Does this patient have {cond} that requires perioperative management?",
        "Is {cond} a current preoperative concern for this patient?",
        "Review chart for evidence of {cond} requiring anesthesia modification.",
        "Identify whether {cond} is present and clinically significant.",
        "Has {cond} been recently documented for this patient?",
    ]

    kw_map = {
        "malignant_hyperthermia": ["malignant hyperthermia susceptibility", "MH risk", "RYR1 mutation"],
        "anticoagulation":        ["anticoagulation therapy", "warfarin management", "heparin protocol"],
        "renal_impairment":       ["renal impairment", "CKD management", "creatinine elevation"],
        "cardiac_disease":        ["cardiac disease", "heart failure", "coronary artery disease"],
        "mild_allergy":           ["penicillin allergy", "drug sensitivity", "mild allergy"],
        "resolved_infection":     ["resolved infection", "prior pneumonia", "treated UTI"],
        "musculoskeletal":        ["musculoskeletal condition", "arthritis", "back pain"],
        "other_low_stakes":       ["vitamin deficiency", "mild anemia", "nutritional deficiency"],
    }

    all_cats = list(kw_map.keys())
    queries = []

    # Build ground-truth lookup: cat -> {recent: bool, stale: bool}
    cat_has_recent = {}
    cat_has_stale  = {}
    for doc in corpus:
        cat = doc["comorbidity_category"]
        if cat == "none":
            continue
        if doc["recency"] == "recent":
            cat_has_recent[cat] = True
        else:
            cat_has_stale[cat] = True

    for i in range(n_queries):
        cat = all_cats[i % len(all_cats)]
        kws = kw_map[cat]
        kw  = kws[rng.randint(0, len(kws))]
        tmpl = templates[rng.randint(0, len(templates))]
        text = tmpl.format(cond=kw)

        # Alternate recent/stale queries
        is_recent = (i % 2 == 0)
        recency = "recent" if is_recent else "stale"
        stakes  = "high" if cat in ["malignant_hyperthermia","anticoagulation",
                                     "renal_impairment","cardiac_disease"] else "low"

        # Ground truth: 1 if matching doc with correct recency exists
        if is_recent:
            label = 1 if cat_has_recent.get(cat, False) else 0
        else:
            label = 1 if cat_has_stale.get(cat, False) else 0

        queries.append({
            "id": f"q_{i:04d}",
            "text": text,
            "comorbidity_category": cat,
            "stakes": stakes,
            "recency": recency,
            "label": label,
        })

    return queries