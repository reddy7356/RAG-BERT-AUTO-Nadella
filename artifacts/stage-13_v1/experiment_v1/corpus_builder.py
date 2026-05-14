"""
Synthetic preoperative clinical corpus and query builder.
No external dependencies beyond numpy.
"""

import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict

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
    """Generate a synthetic clinical note."""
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
    """Build synthetic preoperative corpus."""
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
    """Build synthetic comorbidity queries with ground-truth labels."""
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

        # Ground truth: does a matching recent/stale doc exist in corpus?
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
    """Label = 1 if a matching doc exists with the right recency."""
    for doc in corpus:
        if doc["category"] == category and doc["has_comorbidity"]:
            if recency == "recent" and doc["recency"] == "recent":
                return 1
            elif recency == "stale" and doc["recency"] == "stale":
                return 1
    return 0