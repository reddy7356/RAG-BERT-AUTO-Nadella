"""
Synthetic preoperative clinical corpus and comorbidity query generator.
"""

import numpy as np
from datetime import datetime, timedelta

HIGH_STAKES_COMORBIDITIES = {
    'malignant_hyperthermia': {
        'keywords': ['malignant hyperthermia', 'MH susceptibility', 'RYR1 mutation',
                     'halothane sensitivity', 'succinylcholine reaction'],
        'risk_phrases': ['susceptible to malignant hyperthermia',
                         'known MH susceptibility', 'family history of MH'],
    },
    'anticoagulation': {
        'keywords': ['warfarin', 'heparin', 'rivaroxaban', 'apixaban', 'dabigatran',
                     'anticoagulation therapy', 'INR elevated'],
        'risk_phrases': ['on anticoagulation', 'therapeutic anticoagulation',
                         'atrial fibrillation on warfarin'],
    },
    'renal_impairment': {
        'keywords': ['renal impairment', 'chronic kidney disease', 'CKD', 'creatinine',
                     'eGFR', 'dialysis', 'renal failure'],
        'risk_phrases': ['impaired renal function', 'CKD stage 3', 'on dialysis'],
    },
    'cardiac_disease': {
        'keywords': ['coronary artery disease', 'CAD', 'heart failure', 'CHF',
                     'myocardial infarction', 'cardiac arrhythmia', 'aortic stenosis'],
        'risk_phrases': ['history of MI', 'known CAD', 'systolic heart failure'],
    },
}

LOW_STAKES_COMORBIDITIES = {
    'mild_allergy': {
        'keywords': ['seasonal allergies', 'allergic rhinitis', 'hay fever', 'mild urticaria'],
        'risk_phrases': ['mild seasonal allergies', 'uses antihistamines PRN'],
    },
    'resolved_infection': {
        'keywords': ['resolved pneumonia', 'treated UTI', 'completed antibiotic course'],
        'risk_phrases': ['history of resolved infection', 'completed treatment'],
    },
    'musculoskeletal': {
        'keywords': ['mild arthritis', 'lower back pain', 'muscle strain', 'tendinopathy'],
        'risk_phrases': ['mild osteoarthritis', 'chronic low back pain'],
    },
    'other_low_stakes': {
        'keywords': ['hypertension', 'elevated blood pressure', 'HTN', 'lisinopril'],
        'risk_phrases': ['well-controlled hypertension', 'blood pressure controlled'],
    },
}

SURGERY_TYPES = [
    'elective knee replacement', 'laparoscopic cholecystectomy',
    'hip arthroplasty', 'appendectomy', 'hernia repair',
    'thyroidectomy', 'colectomy', 'spinal fusion',
]

TEMPORAL_RECENT_PHRASES = [
    'currently', 'active', 'ongoing', 'now on',
    'diagnosed 3 months ago', 'recent diagnosis of',
]

TEMPORAL_STALE_PHRASES = [
    'history of', 'previously diagnosed with', '5 years ago',
    '3 years ago', 'resolved 2 years ago', 'historical',
]

class PreoperativeCorpusGenerator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.surgery_date = datetime(2024, 6, 1)

    def _random_date(self, recency: str) -> datetime:
        if recency == 'recent':
            days_back = int(self.rng.integers(7, 180))
        else:
            days_back = int(self.rng.integers(730, 1825))
        return self.surgery_date - timedelta(days=days_back)

    def _format_date(self, dt: datetime) -> str:
        return dt.strftime('%Y-%m-%d')

    def _generate_note(self, doc_id, recency, comorbidity_name, comorbidity_info, stakes, has_comorbidity):
        age = int(self.rng.integers(35, 85))
        gender = str(self.rng.choice(['male', 'female']))
        surgery = str(self.rng.choice(SURGERY_TYPES))
        doc_date = self._random_date(recency)

        if has_comorbidity:
            keyword = str(self.rng.choice(comorbidity_info['keywords']))
            risk_phrase = str(self.rng.choice(comorbidity_info['risk_phrases']))
            if recency == 'recent':
                temporal_phrase = str(self.rng.choice(TEMPORAL_RECENT_PHRASES))
                text = (
                    f"Preoperative assessment for {age}-year-old {gender} scheduled for {surgery}. "
                    f"Patient is {temporal_phrase} {keyword}. {risk_phrase.capitalize()}. "
                    f"Date of assessment: {self._format_date(doc_date)}. "
                    f"Anesthesia team notified of {comorbidity_name.replace('_', ' ')} status."
                )
            else:
                temporal_phrase = str(self.rng.choice(TEMPORAL_STALE_PHRASES))
                text = (
                    f"Preoperative assessment for {age}-year-old {gender} scheduled for {surgery}. "
                    f"Patient has {temporal_phrase} {keyword}. {risk_phrase.capitalize()}. "
                    f"Date of assessment: {self._format_date(doc_date)}. "
                    f"Historical note: condition documented {doc_date.year}."
                )
        else:
            text = (
                f"Preoperative assessment for {age}-year-old {gender} scheduled for {surgery}. "
                f"No significant comorbidities noted. Patient is otherwise healthy. "
                f"Date of assessment: {self._format_date(doc_date)}. "
                f"Standard anesthesia protocol applicable."
            )

        return {
            'id': f"doc_{doc_id:04d}",
            'text': text,
            'comorbidity': comorbidity_name if has_comorbidity else 'none',
            'stakes': stakes,
            'recency': recency,
            'date': self._format_date(doc_date),
            'has_comorbidity': has_comorbidity,
        }

    def generate_corpus(self, n_documents: int = 400) -> list:
        corpus = []
        doc_id = 0

        all_comorbidities = {}
        for name, info in HIGH_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = (info, 'high')
        for name, info in LOW_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = (info, 'low')

        comorbidity_names = list(all_comorbidities.keys())
        n_with = int(n_documents * 0.7)
        n_without = n_documents - n_with

        for i in range(n_with):
            comorbidity_name = str(self.rng.choice(comorbidity_names))
            info, stakes = all_comorbidities[comorbidity_name]
            recency = 'recent' if i % 2 == 0 else 'stale'
            doc = self._generate_note(doc_id, recency, comorbidity_name, info, stakes, True)
            corpus.append(doc)
            doc_id += 1

        for i in range(n_without):
            recency = 'recent' if i % 2 == 0 else 'stale'
            doc = self._generate_note(doc_id, recency, 'none', {}, 'low', False)
            corpus.append(doc)
            doc_id += 1

        return corpus

    def generate_queries(self, n_queries: int = 120) -> list:
        all_comorbidities = {}
        for name, info in HIGH_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = (info, 'high')
        for name, info in LOW_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = (info, 'low')

        comorbidity_names = list(all_comorbidities.keys())

        query_templates_recent = [
            "Does this patient currently have {comorbidity}?",
            "Is there active {comorbidity} requiring perioperative management?",
            "Current {comorbidity} status for anesthesia planning?",
        ]
        query_templates_stale = [
            "Does this patient have a history of {comorbidity}?",
            "Was {comorbidity} previously documented in this patient?",
            "Historical {comorbidity} in preoperative record?",
        ]

        queries = []
        for i in range(n_queries):
            comorbidity_name = str(self.rng.choice(comorbidity_names))
            info, stakes = all_comorbidities[comorbidity_name]
            recency = 'recent' if i % 2 == 0 else 'stale'
            templates = query_templates_recent if recency == 'recent' else query_templates_stale
            template = str(self.rng.choice(templates))
            query_text = template.format(comorbidity=comorbidity_name.replace('_', ' '))

            queries.append({
                'id': f"q_{i:04d}",
                'text': query_text,
                'comorbidity': comorbidity_name,
                'stakes': stakes,
                'recency': recency,
                'label': 1,  # comorbidity present (retrieval task)
            })

        return queries