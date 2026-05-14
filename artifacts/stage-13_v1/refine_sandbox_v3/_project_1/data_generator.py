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
        self.surgery_date = datetime(2024, 6, 1)  # simulated surgery date

    def _random_date(self, recency: str) -> datetime:
        if recency == 'recent':
            # Within 6 months of surgery
            days_back = int(self.rng.integers(7, 180))
        else:
            # > 24 months before surgery
            days_back = int(self.rng.integers(730, 1825))
        return self.surgery_date - timedelta(days=days_back)

    def _format_date(self, dt: datetime) -> str:
        return dt.strftime('%Y-%m-%d')

    def _generate_note(self, doc_id: int, recency: str,
                       comorbidity_name: str, comorbidity_info: dict,
                       stakes: str, has_comorbidity: bool) -> dict:
        """Generate a single preoperative clinical note."""
        age = int(self.rng.choice(PATIENT_AGES))
        gender = self.rng.choice(GENDERS)
        surgery = self.rng.choice(SURGERY_TYPES)
        doc_date = self._random_date(recency)

        # Build temporal phrase
        if has_comorbidity:
            if recency == 'recent':
                temporal = self.rng.choice(TEMPORAL_RECENT_PHRASES)
            else:
                temporal = self.rng.choice(TEMPORAL_STALE_PHRASES)
            keyword = self.rng.choice(comorbidity_info['keywords'])
            risk_phrase = self.rng.choice(comorbidity_info['risk_phrases'])
            comorbidity_text = (
                f"The patient is {temporal} {keyword}. "
                f"Preoperative assessment notes: {risk_phrase}. "
            )
        else:
            comorbidity_text = (
                f"No known history of {comorbidity_name.replace('_', ' ')}. "
                f"Patient denies any related symptoms. "
            )

        # Add background clinical context
        background_conditions = [
            'mild obesity (BMI 32)', 'well-controlled type 2 diabetes',
            'former smoker', 'moderate alcohol use', 'sedentary lifestyle',
            'normal renal function', 'no known drug allergies',
        ]
        bg = self.rng.choice(background_conditions, size=2, replace=False)
        background = f"Background: {bg[0]}, {bg[1]}. "

        note_text = (
            f"PREOPERATIVE ASSESSMENT NOTE\n"
            f"Date: {self._format_date(doc_date)}\n"
            f"Patient: {age}-year-old {gender}\n"
            f"Planned procedure: {surgery}\n"
            f"Surgeon: Dr. [REDACTED]\n\n"
            f"CHIEF COMPLAINT AND HISTORY:\n"
            f"{comorbidity_text}"
            f"{background}"
            f"Patient is scheduled for {surgery} on {self._format_date(self.surgery_date)}.\n\n"
            f"ANESTHESIA RISK FACTORS:\n"
            f"ASA classification reviewed. "
            f"{'High-risk comorbidity identified requiring anesthesia team alert.' if has_comorbidity and stakes == 'high' else 'Standard risk profile.'}\n"
        )

        delta_days = (self.surgery_date - doc_date).days

        return {
            'doc_id': doc_id,
            'text': note_text,
            'date': self._format_date(doc_date),
            'date_obj': doc_date,
            'delta_days': delta_days,
            'recency': recency,
            'stakes': stakes,
            'comorbidity_name': comorbidity_name,
            'has_comorbidity': has_comorbidity,
            'label': 1 if has_comorbidity else 0,
        }

    def generate_corpus(self, n_documents: int = 300) -> list:
        """Generate the full preoperative document corpus."""
        corpus = []
        doc_id = 0

        all_comorbidities = {
            **{k: {'info': v, 'stakes': 'high'} for k, v in HIGH_STAKES_COMORBIDITIES.items()},
            **{k: {'info': v, 'stakes': 'low'}  for k, v in LOW_STAKES_COMORBIDITIES.items()},
        }
        comorb_names = list(all_comorbidities.keys())

        for _ in range(n_documents):
            recency = self.rng.choice(['recent', 'stale'])
            comorb_name = self.rng.choice(comorb_names)
            comorb_entry = all_comorbidities[comorb_name]
            stakes = comorb_entry['stakes']
            # 50% prevalence for each comorbidity
            has_comorbidity = bool(self.rng.integers(0, 2))

            note = self._generate_note(
                doc_id=doc_id,
                recency=recency,
                comorbidity_name=comorb_name,
                comorbidity_info=comorb_entry['info'],
                stakes=stakes,
                has_comorbidity=has_comorbidity,
            )
            corpus.append(note)
            doc_id += 1

        return corpus

    def generate_queries(self, n_queries: int = 75) -> list:
        """Generate structured comorbidity retrieval queries."""
        queries = []
        all_comorbidities = {
            **{k: {'info': v, 'stakes': 'high'} for k, v in HIGH_STAKES_COMORBIDITIES.items()},
            **{k: {'info': v, 'stakes': 'low'}  for k, v in LOW_STAKES_COMORBIDITIES.items()},
        }
        comorb_names = list(all_comorbidities.keys())
        recencies = ['recent', 'stale']

        query_templates = [
            "Does this patient have {comorb} that is currently active?",
            "Is there evidence of {comorb} in this preoperative patient?",
            "Retrieve preoperative notes mentioning {comorb}.",
            "What is the patient's {comorb} status for anesthesia planning?",
            "Identify {comorb} risk factors in this surgical candidate.",
        ]

        for i in range(n_queries):
            comorb_name = comorb_names[i % len(comorb_names)]
            comorb_entry = all_comorbidities[comorb_name]
            stakes = comorb_entry['stakes']
            recency = recencies[i % 2]
            template = query_templates[i % len(query_templates)]
            comorb_display = comorb_name.replace('_', ' ')

            query_text = template.format(comorb=comorb_display)

            # Ground truth: query has comorbidity if it's a retrieval probe
            # for a positive case (alternating for balance)
            label = (i // len(comorb_names)) % 2  # balanced labels

            queries.append({
                'query_id': i,
                'text': query_text,
                'comorbidity': comorb_name,
                'stakes': stakes,
                'recency': recency,
                'label': label,
                'keywords': comorb_entry['info']['keywords'],
            })

        return queries