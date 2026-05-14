"""Synthetic preoperative clinical corpus and query generator."""
import numpy as np
from datetime import datetime, timedelta

HIGH_STAKES = {
    'malignant_hyperthermia': ['malignant hyperthermia', 'MH susceptibility', 'dantrolene', 'RYR1'],
    'anticoagulation': ['warfarin', 'heparin', 'rivaroxaban', 'apixaban', 'anticoagulation', 'INR'],
    'renal_impairment': ['renal impairment', 'CKD', 'creatinine', 'dialysis', 'eGFR', 'nephropathy'],
    'cardiac_disease': ['coronary artery disease', 'heart failure', 'myocardial infarction', 'arrhythmia', 'aortic stenosis'],
}

LOW_STAKES = {
    'mild_allergy': ['seasonal allergy', 'allergic rhinitis', 'hay fever', 'mild urticaria'],
    'resolved_infection': ['resolved pneumonia', 'treated UTI', 'completed antibiotics', 'resolved infection'],
    'musculoskeletal': ['mild arthritis', 'back pain', 'muscle strain', 'tendinopathy'],
    'other_low_stakes': ['hypertension', 'vitamin D deficiency', 'mild anemia', 'hypothyroidism'],
}

SURGERY_TYPES = ['knee replacement', 'cholecystectomy', 'hip arthroplasty', 'appendectomy', 'hernia repair']
RECENT_PHRASES = ['currently', 'active', 'ongoing', 'diagnosed 3 months ago', 'started 6 weeks ago']
STALE_PHRASES = ['history of', 'previously diagnosed with', '5 years ago', '3 years ago', 'former']

class PreoperativeCorpusGenerator:
    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.surgery_date = datetime(2024, 6, 1)

    def _random_date(self, recency):
        if recency == 'recent':
            days = int(self.rng.integers(7, 180))
        else:
            days = int(self.rng.integers(730, 1825))
        return self.surgery_date - timedelta(days=days)

    def _generate_note(self, doc_id, recency, comorbidity_name, keywords, stakes, has_comorbidity):
        age = int(self.rng.integers(35, 85))
        gender = str(self.rng.choice(['male', 'female']))
        surgery = str(self.rng.choice(SURGERY_TYPES))
        doc_date = self._random_date(recency)

        if has_comorbidity:
            kw = str(self.rng.choice(keywords))
            if recency == 'recent':
                phrase = str(self.rng.choice(RECENT_PHRASES))
                text = (f"Preoperative assessment for {age}-year-old {gender} for {surgery}. "
                        f"Patient is {phrase} {kw}. Active {comorbidity_name.replace('_',' ')} noted. "
                        f"Date: {doc_date.strftime('%Y-%m-%d')}.")
            else:
                phrase = str(self.rng.choice(STALE_PHRASES))
                text = (f"Preoperative assessment for {age}-year-old {gender} for {surgery}. "
                        f"Patient has {phrase} {kw}. Historical {comorbidity_name.replace('_',' ')}. "
                        f"Date: {doc_date.strftime('%Y-%m-%d')}.")
        else:
            text = (f"Preoperative assessment for {age}-year-old {gender} for {surgery}. "
                    f"No significant comorbidities. Standard protocol. "
                    f"Date: {doc_date.strftime('%Y-%m-%d')}.")

        return {
            'id': f"doc_{doc_id:04d}",
            'text': text,
            'comorbidity': comorbidity_name if has_comorbidity else 'none',
            'stakes': stakes,
            'recency': recency,
            'date': doc_date.strftime('%Y-%m-%d'),
            'has_comorbidity': has_comorbidity,
        }

    def generate_corpus(self, n_documents=300):
        corpus = []
        doc_id = 0
        all_comorbidities = {}
        for name, kws in HIGH_STAKES.items():
            all_comorbidities[name] = (kws, 'high')
        for name, kws in LOW_STAKES.items():
            all_comorbidities[name] = (kws, 'low')
        names = list(all_comorbidities.keys())

        n_with = int(n_documents * 0.7)
        n_without = n_documents - n_with

        for i in range(n_with):
            name = str(self.rng.choice(names))
            kws, stakes = all_comorbidities[name]
            recency = 'recent' if i % 2 == 0 else 'stale'
            corpus.append(self._generate_note(doc_id, recency, name, kws, stakes, True))
            doc_id += 1

        for i in range(n_without):
            recency = 'recent' if i % 2 == 0 else 'stale'
            corpus.append(self._generate_note(doc_id, recency, 'none', [], 'low', False))
            doc_id += 1

        return corpus

    def generate_queries(self, n_queries=75):
        queries = []
        all_comorbidities = {}
        for name, kws in HIGH_STAKES.items():
            all_comorbidities[name] = (kws, 'high')
        for name, kws in LOW_STAKES.items():
            all_comorbidities[name] = (kws, 'low')
        names = list(all_comorbidities.keys())

        recent_templates = [
            "Does this patient currently have {c}?",
            "Is there active {c} requiring perioperative management?",
            "Current {c} status for anesthesia planning?",
        ]
        stale_templates = [
            "Does this patient have a history of {c}?",
            "Was {c} previously documented?",
            "Historical {c} in preoperative record?",
        ]

        for i in range(n_queries):
            name = str(self.rng.choice(names))
            kws, stakes = all_comorbidities[name]
            recency = 'recent' if i % 2 == 0 else 'stale'
            templates = recent_templates if recency == 'recent' else stale_templates
            tmpl = str(self.rng.choice(templates))
            text = tmpl.format(c=name.replace('_', ' '))
            queries.append({
                'id': f"q_{i:04d}",
                'text': text,
                'comorbidity': name,
                'stakes': stakes,
                'recency': recency,
                'label': 1,
            })
        return queries