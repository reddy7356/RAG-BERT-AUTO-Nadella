"""
Synthetic MIMIC-III preoperative notes with realistic ICD-9 comorbidity labels.
Based on actual MIMIC-III note structure and common preoperative comorbidities.
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

# ICD-9 comorbidity codes for preoperative assessment (Charlson Comorbidity Index)
ICD9_COMORBIDITIES = {
    '410': 'Acute Myocardial Infarction',
    '414': 'Coronary Artery Disease',
    '425': 'Cardiomyopathy',
    '427': 'Cardiac Arrhythmia',
    '428': 'Congestive Heart Failure',
    '401': 'Hypertension',
    '250': 'Diabetes Mellitus',
    '585': 'Chronic Kidney Disease',
    '496': 'COPD',
    '493': 'Asthma',
    '571': 'Liver Disease/Cirrhosis',
    '290': 'Dementia',
    '431': 'Cerebrovascular Disease',
    '440': 'Peripheral Vascular Disease',
    '196': 'Metastatic Cancer',
    '042': 'HIV/AIDS',
    '714': 'Rheumatoid Arthritis',
    '531': 'Peptic Ulcer Disease',
    '415': 'Pulmonary Embolism',
    '276': 'Electrolyte Disorders',
}

SURGICAL_PROCEDURES = [
    'elective hip replacement',
    'coronary artery bypass graft',
    'laparoscopic cholecystectomy',
    'total knee arthroplasty',
    'appendectomy',
    'colectomy',
    'carotid endarterectomy',
    'abdominal aortic aneurysm repair',
    'mitral valve replacement',
    'lumbar spinal fusion',
    'radical prostatectomy',
    'thyroidectomy',
    'nephrectomy',
    'pancreaticoduodenectomy (Whipple)',
    'liver resection',
]

MEDICATION_TEMPLATES = [
    'metoprolol 25mg daily, aspirin 81mg daily',
    'lisinopril 10mg daily, furosemide 40mg daily, digoxin 0.125mg daily',
    'metformin 1000mg BID, insulin glargine 20 units nightly',
    'warfarin 5mg daily (INR 2.3), clopidogrel 75mg daily',
    'albuterol PRN, fluticasone 250mcg BID, tiotropium daily',
    'amlodipine 10mg daily, atorvastatin 40mg nightly',
    'prednisone 10mg daily, methotrexate 15mg weekly',
    'tacrolimus 2mg BID, mycophenolate 500mg BID',
    'carvedilol 12.5mg BID, spironolactone 25mg daily',
    'gabapentin 300mg TID, oxycodone 5mg PRN',
]

LAB_TEMPLATES = [
    'Hgb 11.2, Hct 33.4, WBC 8.5, Plt 245, Na 138, K 4.1, Cr 1.2, BUN 22, Glucose 142',
    'Hgb 9.8, Hct 29.5, WBC 12.3, Plt 180, Na 134, K 5.2, Cr 2.8, BUN 45, Glucose 210',
    'Hgb 13.5, Hct 40.2, WBC 7.2, Plt 320, Na 140, K 3.9, Cr 0.9, BUN 18, Glucose 98',
    'Hgb 10.5, Hct 31.8, WBC 9.1, Plt 156, Na 136, K 4.5, Cr 1.8, BUN 35, Glucose 178',
    'Hgb 14.2, Hct 42.1, WBC 6.8, Plt 289, Na 141, K 4.0, Cr 1.0, BUN 16, Glucose 105',
    'Hgb 8.9, Hct 27.2, WBC 15.4, Plt 98, Na 130, K 5.8, Cr 3.5, BUN 68, Glucose 95',
    'Hgb 12.1, Hct 36.5, WBC 8.9, Plt 412, Na 139, K 3.7, Cr 1.1, BUN 20, Glucose 165',
    'Hgb 11.8, Hct 35.1, WBC 10.2, Plt 201, Na 137, K 4.3, Cr 1.5, BUN 28, Glucose 220',
]

VITAL_TEMPLATES = [
    'BP 138/82, HR 72, RR 16, SpO2 98% on RA, Temp 37.1C, BMI 28.4',
    'BP 165/95, HR 88, RR 18, SpO2 96% on RA, Temp 37.0C, BMI 32.1',
    'BP 122/74, HR 64, RR 14, SpO2 99% on RA, Temp 36.9C, BMI 24.7',
    'BP 152/90, HR 95, RR 20, SpO2 94% on 2L NC, Temp 37.3C, BMI 35.8',
    'BP 178/102, HR 78, RR 16, SpO2 97% on RA, Temp 37.2C, BMI 29.6',
    'BP 110/68, HR 102, RR 22, SpO2 92% on 4L NC, Temp 38.1C, BMI 22.3',
    'BP 145/88, HR 82, RR 17, SpO2 97% on RA, Temp 37.0C, BMI 31.2',
]

def generate_preop_note(
    patient_id: int,
    age: int,
    gender: str,
    surgery: str,
    comorbidities: List[Tuple[str, str]],
    medications: str,
    labs: str,
    vitals: str,
    asa_class: int,
    rng: np.random.RandomState
) -> str:
    """Generate a realistic preoperative assessment note."""
    
    comorbidity_text = ', '.join([f"{name} (ICD-9: {code})" 
                                   for code, name in comorbidities])
    
    risk_factors = []
    for code, name in comorbidities:
        if code in ['428', '410', '414']:
            risk_factors.append('significant cardiac risk')
        if code in ['250']:
            risk_factors.append('glycemic management required perioperatively')
        if code in ['585']:
            risk_factors.append('renal dose adjustment for anesthetics')
        if code in ['496', '493']:
            risk_factors.append('pulmonary optimization recommended')
        if code in ['571']:
            risk_factors.append('coagulopathy screening indicated')
    
    risk_text = '; '.join(list(set(risk_factors))) if risk_factors else 'no major additional risk factors identified'
    
    note = f"""PREOPERATIVE ASSESSMENT NOTE
Patient ID: {patient_id:06d}
Date: 2024-01-{(patient_id % 28) + 1:02d}

DEMOGRAPHICS:
Age: {age} years | Gender: {gender} | ASA Physical Status: Class {asa_class}

PLANNED PROCEDURE:
{surgery.upper()}
Surgical Service: {'Cardiac Surgery' if 'bypass' in surgery or 'valve' in surgery else 'General Surgery' if 'laparoscopic' in surgery or 'colectomy' in surgery or 'appendectomy' in surgery else 'Orthopedic Surgery' if 'hip' in surgery or 'knee' in surgery else 'Vascular Surgery' if 'carotid' in surgery or 'aortic' in surgery else 'Urology' if 'prostatectomy' in surgery else 'Other Surgery'}
Anesthesia Plan: {'General' if rng.random() > 0.3 else 'Regional/Neuraxial'} anesthesia

PREOPERATIVE COMORBIDITIES:
{comorbidity_text if comorbidity_text else 'No significant comorbidities documented'}

CURRENT MEDICATIONS:
{medications}

ALLERGIES:
{'Penicillin (rash)' if rng.random() > 0.7 else 'NKDA'}

VITAL SIGNS:
{vitals}

LABORATORY VALUES:
{labs}

CARDIAC ASSESSMENT:
{'Patient has known coronary artery disease with prior CABG. Last stress test showed no inducible ischemia. EF 45% on recent echocardiogram.' if any(c[0] in ['410', '414', '428'] for c in comorbidities) else 'No significant cardiac history. Regular rate and rhythm on examination. No murmurs appreciated.'}

PULMONARY ASSESSMENT:
{'Patient has COPD with FEV1 62% predicted. Current on bronchodilator therapy. No recent exacerbations. Chest X-ray shows hyperinflation.' if any(c[0] in ['496', '493'] for c in comorbidities) else 'Lungs clear to auscultation bilaterally. No respiratory complaints.'}

RENAL ASSESSMENT:
{'Chronic kidney disease stage 3. Baseline creatinine 1.8-2.2. Not on dialysis. Nephrology consulted for perioperative management.' if any(c[0] in ['585'] for c in comorbidities) else 'Renal function within normal limits.'}

ENDOCRINE ASSESSMENT:
{'Diabetes mellitus type 2, on insulin therapy. HbA1c 7.8%. Endocrinology recommends insulin drip protocol intraoperatively.' if any(c[0] in ['250'] for c in comorbidities) else 'No endocrine disorders.'}

PERIOPERATIVE RISK SUMMARY:
{risk_text.capitalize()}.
Estimated perioperative cardiac risk: {'High (>5%)' if asa_class >= 4 else 'Intermediate (1-5%)' if asa_class == 3 else 'Low (<1%)'}.

ANESTHESIA PLAN:
Standard ASA monitors, arterial line for {'hemodynamic monitoring given cardiac history' if any(c[0] in ['428', '410'] for c in comorbidities) else 'blood pressure monitoring'}.
{'TEE monitoring planned intraoperatively.' if 'bypass' in surgery or 'valve' in surgery else ''}
Postoperative disposition: {'ICU' if asa_class >= 4 else 'PACU then floor'}.

ATTENDING ANESTHESIOLOGIST SIGNATURE: [Electronically signed]
"""
    return note.strip()

def create_mimic_corpus(n_cases: int = 200, seed: int = 42) -> pd.DataFrame:
    """
    Create a synthetic MIMIC-III-style preoperative corpus.
    Returns DataFrame with patient_id, note_text, icd9_codes, comorbidity_labels, surgery.
    """
    rng = np.random.RandomState(seed)
    
    records = []
    comorbidity_list = list(ICD9_COMORBIDITIES.items())  # (code, name) pairs
    
    for i in range(n_cases):
        patient_id = 10000 + i
        age = int(rng.randint(18, 90))
        gender = 'Male' if rng.random() > 0.45 else 'Female'
        surgery = SURGICAL_PROCEDURES[rng.randint(0, len(SURGICAL_PROCEDURES))]
        
        # Assign 1-5 comorbidities based on age
        n_comorbidities = int(rng.choice([1, 2, 3, 4, 5], 
                                          p=[0.2, 0.35, 0.25, 0.15, 0.05]))
        if age < 40:
            n_comorbidities = max(1, n_comorbidities - 1)
        elif age > 70:
            n_comorbidities = min(5, n_comorbidities + 1)
        
        selected_indices = rng.choice(len(comorbidity_list), 
                                       size=n_comorbidities, replace=False)
        comorbidities = [comorbidity_list[idx] for idx in selected_indices]
        
        # ASA class based on comorbidities
        asa_class = min(4, 1 + n_comorbidities // 2 + (1 if age > 70 else 0))
        
        medications = MEDICATION_TEMPLATES[rng.randint(0, len(MEDICATION_TEMPLATES))]
        labs = LAB_TEMPLATES[rng.randint(0, len(LAB_TEMPLATES))]
        vitals = VITAL_TEMPLATES[rng.randint(0, len(VITAL_TEMPLATES))]
        
        note_text = generate_preop_note(
            patient_id, age, gender, surgery, comorbidities,
            medications, labs, vitals, asa_class, rng
        )
        
        icd9_codes = [c[0] for c in comorbidities]
        comorbidity_names = [c[1] for c in comorbidities]
        
        records.append({
            'patient_id': patient_id,
            'age': age,
            'gender': gender,
            'surgery': surgery,
            'asa_class': asa_class,
            'note_text': note_text,
            'icd9_codes': icd9_codes,
            'comorbidity_labels': comorbidity_names,
            'n_comorbidities': n_comorbidities,
        })
    
    df = pd.DataFrame(records)
    print(f"Created MIMIC-III synthetic corpus: {len(df)} preoperative cases")
    print(f"Comorbidity distribution: mean={df['n_comorbidities'].mean():.1f}, "
          f"max={df['n_comorbidities'].max()}")
    print(f"Surgery types: {df['surgery'].nunique()} unique procedures")
    return df

if __name__ == '__main__':
    df = create_mimic_corpus(n_cases=50)
    print("\nSample note:")
    print(df.iloc[0]['note_text'][:500])
    print(f"\nICD-9 codes: {df.iloc[0]['icd9_codes']}")