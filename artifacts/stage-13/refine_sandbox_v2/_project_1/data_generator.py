"""
Synthetic preoperative clinical corpus and comorbidity query generator.
Produces realistic clinical notes with temporal markers and comorbidity labels.
"""

import numpy as np
import re
from datetime import datetime, timedelta

# ── Comorbidity taxonomy ────────────────────────────────────────────────────
HIGH_STAKES_COMORBIDITIES = {
    'malignant_hyperthermia': {
        'keywords': ['malignant hyperthermia', 'MH susceptibility', 'RYR1 mutation',
                     'halothane sensitivity', 'succinylcholine reaction'],
        'risk_phrases': ['susceptible to malignant hyperthermia',
                         'known MH susceptibility', 'family history of MH',
                         'triggered by volatile anesthetics'],
    },
    'anticoagulation': {
        'keywords': ['warfarin', 'heparin', 'rivaroxaban', 'apixaban', 'dabigatran',
                     'anticoagulation therapy', 'INR elevated', 'coumadin'],
        'risk_phrases': ['on anticoagulation', 'therapeutic anticoagulation',
                         'atrial fibrillation on warfarin', 'DVT prophylaxis'],
    },
    'renal_impairment': {
        'keywords': ['renal impairment', 'chronic kidney disease', 'CKD', 'creatinine',
                     'eGFR', 'dialysis', 'renal failure', 'nephropathy'],
        'risk_phrases': ['impaired renal function', 'CKD stage 3', 'on dialysis',
                         'elevated creatinine', 'reduced eGFR'],
    },
    'cardiac_disease': {
        'keywords': ['coronary artery disease', 'CAD', 'heart failure', 'CHF',
                     'myocardial infarction', 'MI', 'cardiac arrhythmia', 'aortic stenosis'],
        'risk_phrases': ['history of MI', 'known CAD', 'systolic heart failure',
                         'reduced ejection fraction', 'unstable angina'],
    },
}

LOW_STAKES_COMORBIDITIES = {
    'mild_allergies': {
        'keywords': ['seasonal allergies', 'allergic rhinitis', 'hay fever',
                     'pollen allergy', 'mild urticaria'],
        'risk_phrases': ['mild seasonal allergies', 'allergic to pollen',
                         'uses antihistamines PRN'],
    },
    'resolved_infections': {
        'keywords': ['resolved pneumonia', 'treated UTI', 'completed antibiotic course',
                     'resolved sinusitis', 'prior cellulitis'],
        'risk_phrases': ['history of resolved infection', 'completed treatment',
                         'no current infection'],
    },
    'minor_musculoskeletal': {
        'keywords': ['mild arthritis', 'lower back pain', 'muscle strain',
                     'minor sprain', 'tendinopathy'],
        'risk_phrases': ['mild osteoarthritis', 'chronic low back pain',
                         'managed with NSAIDs'],
    },
    'controlled_hypertension': {
        'keywords': ['hypertension', 'elevated blood pressure', 'HTN',
                     'antihypertensive', 'lisinopril', 'amlodipine'],
        'risk_phrases': ['well-controlled hypertension', 'blood pressure controlled',
                         'on antihypertensive therapy'],
    },
}

SURGERY_TYPES = [
    'elective knee replacement', 'laparoscopic cholecystectomy',
    'hip arthroplasty', 'appendectomy', 'hernia repair',
    'thyroidectomy', 'colectomy', 'spinal fusion',
    'cataract surgery', 'coronary artery bypass graft',
]

TEMPORAL_RECENT_PHRASES = [
    'currently', 'active', 'ongoing', 'present', 'now on',
    'diagnosed 3 months ago', 'diagnosed 1 month ago',
    'started 6 weeks ago', 'recent diagnosis of',
]

TEMPORAL_STALE_PHRASES = [
    'history of', 'previously diagnosed with', '5 years ago',
    '3 years ago', 'resolved 2 years ago', 'former',
    'historical', 'past medical history includes',
    'diagnosed 4 years ago', 'no longer active',
]

PATIENT_AGES = list(range(35, 85))
GENDERS = ['male', 'female']


class PreoperativeCorpusGenerator:
    """Generates synthetic preoperative clinical notes with comorbidity labels."""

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

    def _generate_note(self, doc_id: int, recency: str,
                       comorbidity_name: str, comorbidity_info: dict,
                       stakes: str, has_comorbidity: bool) -> dict:
        """Generate a single preoperative clinical note."""
        age = int(self.rng.choice(PATIENT_AGES))
        gender = str(self.rng.choice(GENDERS))
        surgery = str(self.rng.choice(SURGERY_TYPES))
        doc_date = self._random_date(recency)

        if has_comorbidity:
            keyword = str(self.rng.choice(comorbidity_info['keywords']))
            risk_phrase = str(self.rng.choice(comorbidity_info['risk_phrases']))
            if recency == 'recent':
                temporal_phrase = str(self.rng.choice(TEMPORAL_RECENT_PHRASES))
            else:
                temporal_phrase = str(self.rng.choice(TEMPORAL_STALE_PHRASES))

            text = (
                f"Preoperative assessment for {surgery}. "
                f"Patient is a {age}-year-old {gender}. "
                f"Medical history: {temporal_phrase} {keyword}. "
                f"Clinical note: {risk_phrase}. "
                f"Anesthesia team notified of {comorbidity_name.replace('_', ' ')} status. "
                f"Date of assessment: {self._format_date(doc_date)}."
            )
        else:
            text = (
                f"Preoperative assessment for {surgery}. "
                f"Patient is a {age}-year-old {gender}. "
                f"No significant comorbidities noted. "
                f"Routine preoperative workup completed. "
                f"Date of assessment: {self._format_date(doc_date)}."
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

    def generate_corpus(self, n_documents: int = 300) -> list:
        """Generate a corpus of preoperative clinical notes."""
        corpus = []
        doc_id = 0

        all_comorbidities = {}
        for name, info in HIGH_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = {'info': info, 'stakes': 'high'}
        for name, info in LOW_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = {'info': info, 'stakes': 'low'}

        comorbidity_names = list(all_comorbidities.keys())
        recencies = ['recent', 'stale']

        # Generate documents with comorbidities
        docs_with_comorbidity = int(n_documents * 0.7)
        docs_without = n_documents - docs_with_comorbidity

        for i in range(docs_with_comorbidity):
            name = str(self.rng.choice(comorbidity_names))
            recency = str(self.rng.choice(recencies))
            info = all_comorbidities[name]['info']
            stakes = all_comorbidities[name]['stakes']
            doc = self._generate_note(doc_id, recency, name, info, stakes, True)
            corpus.append(doc)
            doc_id += 1

        for i in range(docs_without):
            name = str(self.rng.choice(comorbidity_names))
            recency = str(self.rng.choice(recencies))
            info = all_comorbidities[name]['info']
            stakes = all_comorbidities[name]['stakes']
            doc = self._generate_note(doc_id, recency, name, info, stakes, False)
            corpus.append(doc)
            doc_id += 1

        return corpus

    def generate_queries(self, n_queries: int = 75) -> list:
        """Generate comorbidity queries with ground truth labels."""
        queries = []

        all_comorbidities = {}
        for name, info in HIGH_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = {'info': info, 'stakes': 'high'}
        for name, info in LOW_STAKES_COMORBIDITIES.items():
            all_comorbidities[name] = {'info': info, 'stakes': 'low'}

        comorbidity_names = list(all_comorbidities.keys())
        recencies = ['recent', 'stale']

        for i in range(n_queries):
            name = str(self.rng.choice(comorbidity_names))
            recency = str(self.rng.choice(recencies))
            info = all_comorbidities[name]['info']
            stakes = all_comorbidities[name]['stakes']

            keyword = str(self.rng.choice(info['keywords']))
            if recency == 'recent':
                temporal_phrase = str(self.rng.choice(TEMPORAL_RECENT_PHRASES))
            else:
                temporal_phrase = str(self.rng.choice(TEMPORAL_STALE_PHRASES))

            text = (
                f"Does this patient have {temporal_phrase} {keyword}? "
                f"Query for {name.replace('_', ' ')} assessment."
            )

            # Ground truth: label=1 if the query comorbidity exists
            label = 1

            queries.append({
                'id': f"query_{i:04d}",
                'text': text,
                'comorbidity': name,
                'stakes': stakes,
                'recency': recency,
                'label': label,
            })

        return queries