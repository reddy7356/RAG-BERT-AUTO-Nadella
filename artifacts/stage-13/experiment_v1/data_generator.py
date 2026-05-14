"""Synthetic preoperative clinical corpus and query generator."""
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict

HIGH_STAKES = {
    'malignant_hyperthermia': [
        'malignant hyperthermia susceptibility', 'MH susceptibility',
        'RYR1 mutation', 'halothane sensitivity', 'succinylcholine reaction',
        'dantrolene prophylaxis', 'trigger-free anesthesia required'
    ],
    'anticoagulation': [
        'warfarin therapy', 'heparin anticoagulation', 'rivaroxaban',
        'apixaban', 'dabigatran', 'anticoagulation therapy',
        'INR elevated', 'coumadin', 'enoxaparin'
    ],
    'renal_impairment': [
        'chronic kidney disease', 'CKD stage 3', 'renal impairment',
        'creatinine elevated', 'eGFR reduced', 'hemodialysis',
        'nephropathy', 'renal failure'
    ],
    'cardiac_disease': [
        'coronary artery disease', 'heart failure', 'myocardial infarction',
        'cardiac arrhythmia', 'aortic stenosis', 'reduced ejection fraction',
        'CHF', 'unstable angina', 'CABG history'
    ],
}

LOW_STAKES = {
    'mild_allergy': [
        'seasonal allergies', 'allergic rhinitis', 'penicillin allergy rash',
        'NSAID sensitivity', 'mild urticaria', 'codeine allergy nausea'
    ],
    'resolved_infection': [
        'resolved pneumonia', 'treated UTI', 'completed antibiotic course',
        'resolved sinusitis', 'prior cellulitis resolved', 'resolved COVID-19'
    ],
    'musculoskeletal': [
        'mild arthritis', 'lower back pain', 'lumbar stenosis',
        'rotator cuff tear', 'fibromyalgia', 'cervical spondylosis'
    ],
    'other_low_stakes': [
        'vitamin D deficiency', 'mild anemia', 'hypothyroidism controlled',
        'vitamin B12 deficiency', 'iron deficiency'
    ],
}

SURGERY_TYPES = [
    'elective knee replacement', 'laparoscopic cholecystectomy',
    'hip arthroplasty', 'appendectomy', 'hernia repair',
    'thyroidectomy', 'colectomy', 'spinal fusion',
]

TEMPORAL_RECENT = [
    'currently', 'active', 'ongoing', 'now on',
    'diagnosed 3 months ago', 'recent diagnosis of',
]

TEMPORAL_STALE = [
    'history of', 'previously diagnosed with', '5 years ago',
    '3 years ago', 'resolved 2 years ago', 'past medical history includes',
]

class PreoperativeCorpusGenerator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.reference_date = datetime(2024, 6, 1)

    def _random_date(self, recency: str) -> str:
        if recency == 'recent':
            days_back = int(self.rng.integers(7, 180))
        else:
            days_back = int(self.rng.integers(730, 1825))
        dt = self.reference_date - timedelta(days=days_back)
        return dt.strftime('%Y-%m-%d')

    def generate_corpus(self, n_documents: int = 300) -> List[Dict]:
        corpus = []
        all_cats = {}
        for name, kws in HIGH_STAKES.items():
            all_cats[name] = {'keywords': kws, 'stakes': 'high'}
        for name, kws in LOW_STAKES.items():
            all_cats[name] = {'keywords': kws, 'stakes': 'low'}

        cat_names = list(all_cats.keys())
        recencies = ['recent', 'stale']

        for doc_id in range(n_documents):
            cat = str(self.rng.choice(cat_names))
            recency = str(self.rng.choice(recencies))
            has_comorbidity = bool(self.rng.random() < 0.7)
            info = all_cats[cat]
            doc_date = self._random_date(recency)

            age = int(self.rng.integers(35, 85))
            gender = str(self.rng.choice(['male', 'female']))
            surgery = str(self.rng.choice(SURGERY_TYPES))

            if has_comorbidity:
                kw = str(self.rng.choice(info['keywords']))
                if recency == 'recent':
                    tp = str(self.rng.choice(TEMPORAL_RECENT))
                else:
                    tp = str(self.rng.choice(TEMPORAL_STALE))
                text = (
                    f"Preoperative assessment for {surgery}. "
                    f"Patient is a {age}-year-old {gender}. "
                    f"Medical history: {tp} {kw}. "
                    f"Anesthesia team notified of {cat.replace('_', ' ')} status. "
                    f"Date of assessment: {doc_date}."
                )
            else:
                text = (
                    f"Preoperative assessment for {surgery}. "
                    f"Patient is a {age}-year-old {gender}. "
                    f"No significant comorbidities noted. "
                    f"Routine preoperative workup completed. "
                    f"Date of assessment: {doc_date}."
                )

            corpus.append({
                'id': f"doc_{doc_id:04d}",
                'text': text,
                'comorbidity': cat if has_comorbidity else 'none',
                'stakes': info['stakes'],
                'recency': recency,
                'date': doc_date,
                'has_comorbidity': has_comorbidity,
            })
        return corpus

    def generate_queries(self, n_queries: int = 75) -> List[Dict]:
        queries = []
        all_cats = {}
        for name, kws in HIGH_STAKES.items():
            all_cats[name] = {'keywords': kws, 'stakes': 'high'}
        for name, kws in LOW_STAKES.items():
            all_cats[name] = {'keywords': kws, 'stakes': 'low'}

        cat_names = list(all_cats.keys())
        recencies = ['recent', 'stale']

        for i in range(n_queries):
            cat = str(self.rng.choice(cat_names))
            recency = str(self.rng.choice(recencies))
            info = all_cats[cat]
            kw = str(self.rng.choice(info['keywords']))

            if recency == 'recent':
                tp = str(self.rng.choice(TEMPORAL_RECENT))
            else:
                tp = str(self.rng.choice(TEMPORAL_STALE))

            text = (
                f"Does this patient have {tp} {kw}? "
                f"Query for {cat.replace('_', ' ')} preoperative assessment."
            )

            queries.append({
                'id': f"query_{i:04d}",
                'text': text,
                'comorbidity': cat,
                'stakes': info['stakes'],
                'recency': recency,
                'label': 1,  # all queries have ground truth comorbidity
            })
        return queries