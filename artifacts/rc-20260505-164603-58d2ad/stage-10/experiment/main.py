"""
Synthetic MIMIC-III-like preoperative comorbidity data generator.
Produces realistic clinical notes with ICD-9 comorbidity labels.
"""

import numpy as np
import random

# Deterministic seed
random.seed(42)
np.random.seed(42)

COMORBIDITIES = [
    "hypertension", "diabetes mellitus type 2", "coronary artery disease",
    "chronic kidney disease", "heart failure", "atrial fibrillation",
    "COPD", "obesity", "hypothyroidism", "peripheral vascular disease",
    "stroke history", "sleep apnea", "anemia", "coagulopathy",
    "liver cirrhosis", "malnutrition", "depression", "anxiety",
    "osteoarthritis", "rheumatoid arthritis"
]

ICD9_MAP = {
    "hypertension": "401.9",
    "diabetes mellitus type 2": "250.00",
    "coronary artery disease": "414.01",
    "chronic kidney disease": "585.9",
    "heart failure": "428.0",
    "atrial fibrillation": "427.31",
    "COPD": "496",
    "obesity": "278.00",
    "hypothyroidism": "244.9",
    "peripheral vascular disease": "443.9",
    "stroke history": "V12.54",
    "sleep apnea": "327.23",
    "anemia": "285.9",
    "coagulopathy": "286.9",
    "liver cirrhosis": "571.5",
    "malnutrition": "263.9",
    "depression": "296.20",
    "anxiety": "300.00",
    "osteoarthritis": "715.90",
    "rheumatoid arthritis": "714.0"
}

SURGICAL_PROCEDURES = [
    "elective hip replacement", "coronary artery bypass grafting",
    "laparoscopic cholecystectomy", "total knee arthroplasty",
    "appendectomy", "colectomy", "carotid endarterectomy",
    "aortic valve replacement", "nephrectomy", "thyroidectomy",
    "hernia repair", "spinal fusion", "mastectomy", "prostatectomy",
    "bowel resection"
]

MEDICATION_TEMPLATES = [
    "metformin 1000mg BID", "lisinopril 10mg daily", "atorvastatin 40mg QHS",
    "aspirin 81mg daily", "metoprolol 25mg BID", "amlodipine 5mg daily",
    "furosemide 40mg daily", "warfarin 5mg daily", "levothyroxine 50mcg daily",
    "omeprazole 20mg daily", "albuterol inhaler PRN", "insulin glargine 20 units QHS",
    "clopidogrel 75mg daily", "spironolactone 25mg daily", "digoxin 0.125mg daily"
]

NOTE_TEMPLATES = [
    """PREOPERATIVE ASSESSMENT NOTE
Patient: {age}-year-old {sex} presenting for {procedure}.
Chief Complaint: Scheduled for elective surgery.

Medical History:
{history}

Current Medications:
{medications}

Review of Systems:
{ros}

Physical Examination:
BP: {bp} mmHg, HR: {hr} bpm, RR: {rr}/min, SpO2: {spo2}% on room air
Weight: {weight} kg, Height: {height} cm, BMI: {bmi:.1f}

Laboratory Results:
Hemoglobin: {hgb:.1f} g/dL, Creatinine: {cr:.2f} mg/dL
HbA1c: {hba1c:.1f}%, BNP: {bnp} pg/mL

Assessment and Plan:
{assessment}

Risk Stratification: {risk} surgical risk
Anesthesia Plan: {anesthesia}
""",
    """ANESTHESIA PREOPERATIVE EVALUATION
Date of Surgery: Scheduled
Procedure: {procedure}
Patient Demographics: {age} y/o {sex}

PAST MEDICAL HISTORY:
{history}

SURGICAL HISTORY: {surgical_hx}

MEDICATIONS: {medications}

ALLERGIES: {allergies}

PHYSICAL EXAM:
Airway: Mallampati {mallampati}, mouth opening adequate
Cardiovascular: {cv_exam}
Pulmonary: {pulm_exam}
Vitals: BP {bp}, HR {hr}, SpO2 {spo2}%

LABS: Hgb {hgb:.1f}, Cr {cr:.2f}, K+ {potassium:.1f}, INR {inr:.1f}

ASSESSMENT:
{assessment}
ASA Physical Status: {asa}
Plan: {anesthesia}
""",
    """PREOP H&P - SURGERY ADMISSION
{age} year old {sex} admitted for {procedure}.

HISTORY OF PRESENT ILLNESS:
Patient presents for preoperative evaluation. {hpi}

PAST MEDICAL HISTORY:
{history}

REVIEW OF SYSTEMS:
{ros}

VITAL SIGNS: T {temp}F, BP {bp}, HR {hr}, RR {rr}, O2 sat {spo2}%

PHYSICAL EXAMINATION:
General: {general_exam}
HEENT: Normocephalic, atraumatic
Cardiovascular: {cv_exam}
Respiratory: {pulm_exam}
Abdomen: Soft, {abd_exam}
Extremities: {ext_exam}

ASSESSMENT/PLAN:
{assessment}
Surgical risk: {risk}
"""
]

def generate_vitals(comorbidities):
    """Generate realistic vitals based on comorbidities."""
    # Base values
    sbp = np.random.randint(110, 130)
    dbp = np.random.randint(70, 85)
    hr = np.random.randint(62, 82)
    rr = np.random.randint(14, 18)
    spo2 = np.random.randint(96, 100)
    
    # Adjust for comorbidities
    if "hypertension" in comorbidities:
        sbp += np.random.randint(20, 50)
        dbp += np.random.randint(10, 20)
    if "heart failure" in comorbidities:
        hr += np.random.randint(10, 25)
        spo2 -= np.random.randint(2, 5)
    if "COPD" in comorbidities:
        spo2 -= np.random.randint(2, 6)
        rr += np.random.randint(2, 6)
    if "atrial fibrillation" in comorbidities:
        hr += np.random.randint(15, 40)
    
    return {
        'bp': f"{sbp}/{dbp}",
        'hr': hr,
        'rr': rr,
        'spo2': min(spo2, 100)
    }

def generate_labs(comorbidities):
    """Generate realistic lab values based on comorbidities."""
    hgb = np.random.uniform(12.0, 15.5)
    cr = np.random.uniform(0.7, 1.1)
    hba1c = np.random.uniform(5.0, 5.8)
    bnp = np.random.randint(20, 80)
    potassium = np.random.uniform(3.8, 4.5)
    inr = np.random.uniform(0.9, 1.1)
    
    if "anemia" in comorbidities:
        hgb -= np.random.uniform(2.0, 4.0)
    if "chronic kidney disease" in comorbidities:
        cr += np.random.uniform(0.5, 2.5)
        potassium += np.random.uniform(0.3, 0.8)
    if "diabetes mellitus type 2" in comorbidities:
        hba1c += np.random.uniform(1.5, 4.0)
    if "heart failure" in comorbidities:
        bnp += np.random.randint(200, 800)
    if "coagulopathy" in comorbidities or "liver cirrhosis" in comorbidities:
        inr += np.random.uniform(0.3, 1.5)
    
    return {
        'hgb': max(hgb, 6.0),
        'cr': cr,
        'hba1c': min(hba1c, 14.0),
        'bnp': bnp,
        'potassium': potassium,
        'inr': inr
    }

def generate_history_text(comorbidities):
    """Generate free-text medical history."""
    lines = []
    for c in comorbidities:
        duration = np.random.randint(1, 20)
        unit = random.choice(["year", "years"])
        lines.append(f"- {c.capitalize()} (diagnosed {duration} {unit} ago)")
    return "\n".join(lines) if lines else "- No significant past medical history"

def generate_medications(comorbidities):
    """Generate medication list based on comorbidities."""
    meds = []
    if "hypertension" in comorbidities:
        meds.extend(random.sample(["lisinopril 10mg daily", "amlodipine 5mg daily",
                                    "metoprolol 25mg BID", "hydrochlorothiazide 25mg daily"], 
                                   k=min(2, 2)))
    if "diabetes mellitus type 2" in comorbidities:
        meds.extend(random.sample(["metformin 1000mg BID", "insulin glargine 20 units QHS",
                                    "glipizide 5mg daily"], k=1))
    if "coronary artery disease" in comorbidities:
        meds.extend(["aspirin 81mg daily", "atorvastatin 40mg QHS"])
    if "heart failure" in comorbidities:
        meds.extend(["furosemide 40mg daily", "carvedilol 12.5mg BID"])
    if "atrial fibrillation" in comorbidities:
        meds.append(random.choice(["warfarin 5mg daily", "apixaban 5mg BID"]))
    if "COPD" in comorbidities:
        meds.extend(["tiotropium inhaler daily", "albuterol inhaler PRN"])
    if "hypothyroidism" in comorbidities:
        meds.append("levothyroxine 50mcg daily")
    
    # Add random medications
    extra = random.sample(MEDICATION_TEMPLATES, k=min(2, len(MEDICATION_TEMPLATES)))
    meds.extend([m for m in extra if m not in meds])
    
    return "\n".join([f"- {m}" for m in meds[:8]])

def generate_assessment(comorbidities, risk):
    """Generate assessment text."""
    icd9_codes = [f"{c} ({ICD9_MAP.get(c, 'N/A')})" for c in comorbidities[:4]]
    assessment = f"Patient presents with multiple comorbidities including {', '.join(comorbidities[:3])}. "
    assessment += f"ICD-9 codes: {', '.join(icd9_codes)}. "
    assessment += f"Overall {risk} surgical risk. Optimization of medical conditions recommended prior to surgery."
    return assessment

def generate_ros(comorbidities):
    """Generate review of systems."""
    positive = []
    negative = ["fever", "chills", "unexplained weight loss"]
    
    if "heart failure" in comorbidities:
        positive.extend(["dyspnea on exertion", "orthopnea", "lower extremity edema"])
    if "COPD" in comorbidities:
        positive.extend(["chronic cough", "wheezing", "exertional dyspnea"])
    if "diabetes mellitus type 2" in comorbidities:
        positive.extend(["polyuria", "polydipsia"])
    if "depression" in comorbidities:
        positive.extend(["depressed mood", "decreased energy"])
    
    ros_text = ""
    if positive:
        ros_text += f"Positive: {', '.join(positive)}. "
    ros_text += f"Negative: {', '.join(negative)}."
    return ros_text

def generate_mimic_cases(n_cases=500, seed=42):
    """
    Generate synthetic MIMIC-III-like preoperative cases.
    
    Returns list of dicts with:
    - patient_id: unique identifier
    - note_text: clinical note
    - comorbidities: list of comorbidity labels
    - icd9_codes: corresponding ICD-9 codes
    - procedure: surgical procedure
    - risk_level: low/moderate/high
    - age, sex: demographics
    """
    random.seed(seed)
    np.random.seed(seed)
    
    cases = []
    
    for i in range(n_cases):
        # Demographics
        age = np.random.randint(35, 85)
        sex = random.choice(["male", "female"])
        
        # Sample comorbidities (1-6 per patient)
        n_comorbidities = np.random.randint(1, 7)
        patient_comorbidities = random.sample(COMORBIDITIES, k=n_comorbidities)
        
        # Procedure
        procedure = random.choice(SURGICAL_PROCEDURES)
        
        # Risk level
        if n_comorbidities >= 4 or "coronary artery disease" in patient_comorbidities or \
           "heart failure" in patient_comorbidities:
            risk = "high"
        elif n_comorbidities >= 2:
            risk = "moderate"
        else:
            risk = "low"
        
        # Vitals and labs
        vitals = generate_vitals(patient_comorbidities)
        labs = generate_labs(patient_comorbidities)
        
        # Weight/height/BMI
        weight = np.random.uniform(55, 130)
        height = np.random.uniform(155, 190)
        bmi = weight / ((height/100) ** 2)
        if "obesity" in patient_comorbidities:
            bmi = np.random.uniform(30, 45)
            weight = bmi * ((height/100) ** 2)
        
        # ASA classification
        asa_map = {"low": "II", "moderate": "III", "high": "IV"}
        asa = asa_map[risk]
        
        # Anesthesia plan
        anesthesia = random.choice([
            "General endotracheal anesthesia with arterial line monitoring",
            "Spinal anesthesia with sedation",
            "Regional nerve block with MAC",
            "General anesthesia with TEE monitoring"
        ])
        
        # Generate note
        template = random.choice(NOTE_TEMPLATES)
        
        note_params = {
            'age': age, 'sex': sex, 'procedure': procedure,
            'history': generate_history_text(patient_comorbidities),
            'medications': generate_medications(patient_comorbidities),
            'ros': generate_ros(patient_comorbidities),
            'bp': vitals['bp'], 'hr': vitals['hr'],
            'rr': vitals['rr'], 'spo2': vitals['spo2'],
            'weight': f"{weight:.1f}", 'height': f"{height:.0f}",
            'bmi': bmi,
            'hgb': labs['hgb'], 'cr': labs['cr'],
            'hba1c': labs['hba1c'], 'bnp': labs['bnp'],
            'potassium': labs['potassium'], 'inr': labs['inr'],
            'assessment': generate_assessment(patient_comorbidities, risk),
            'risk': risk, 'anesthesia': anesthesia, 'asa': f"ASA {asa}",
            'mallampati': random.choice(['I', 'II', 'III']),
            'cv_exam': random.choice(['Regular rate and rhythm, no murmurs',
                                       'Irregular rhythm, no murmurs',
                                       'Regular rate, 2/6 systolic murmur']),
            'pulm_exam': random.choice(['Clear to auscultation bilaterally',
                                         'Diffuse expiratory wheezes',
                                         'Mild crackles at bases']),
            'surgical_hx': random.choice(['No prior surgeries', 
                                           'Prior appendectomy, cholecystectomy',
                                           'CABG 5 years ago']),
            'allergies': random.choice(['NKDA', 'Penicillin - rash', 'Sulfa - anaphylaxis']),
            'temp': f"{np.random.uniform(97.8, 99.0):.1f}",
            'hpi': f"Patient is a {age}-year-old with {patient_comorbidities[0]} scheduled for {procedure}.",
            'general_exam': 'Well-appearing, no acute distress',
            'abd_exam': random.choice(['non-tender, non-distended', 'mild epigastric tenderness']),
            'ext_exam': random.choice(['No edema', 'Trace bilateral lower extremity edema',
                                        '2+ pitting edema bilateral lower extremities'])
        }
        
        note_text = template.format(**note_params)
        
        # ICD-9 codes
        icd9_codes = [ICD9_MAP.get(c, "799.9") for c in patient_comorbidities]
        
        cases.append({
            'patient_id': f"MIMIC-{10000 + i}",
            'note_text': note_text,
            'comorbidities': patient_comorbidities,
            'icd9_codes': icd9_codes,
            'procedure': procedure,
            'risk_level': risk,
            'age': age,
            'sex': sex,
            'bmi': round(bmi, 1),
            'asa_class': asa
        })
    
    return cases

if __name__ == "__main__":
    cases = generate_mimic_cases(n_cases=10)
    for case in cases[:2]:
        print(f"Patient: {case['patient_id']}")
        print(f"Comorbidities: {case['comorbidities']}")
        print(f"ICD-9: {case['icd9_codes']}")
        print(f"Risk: {case['risk_level']}")
        print(f"Note preview: {case['note_text'][:200]}")
        print("-" * 60)