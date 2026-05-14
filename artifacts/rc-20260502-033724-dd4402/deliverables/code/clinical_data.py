"""
Synthetic preoperative clinical notes with labeled comorbidities.
Simulates realistic EHR data for experimentation.
"""

import numpy as np

# ICD-10 based comorbidity categories
COMORBIDITY_CATEGORIES = [
    "hypertension",
    "diabetes_mellitus",
    "coronary_artery_disease",
    "heart_failure",
    "atrial_fibrillation",
    "chronic_kidney_disease",
    "copd",
    "asthma",
    "obesity",
    "sleep_apnea",
    "hypothyroidism",
    "hyperthyroidism",
    "anemia",
    "coagulopathy",
    "liver_disease",
    "stroke_tia",
    "peripheral_vascular_disease",
    "depression",
    "anxiety",
    "osteoarthritis",
]

# ICD-10 codes for each comorbidity
ICD10_CODES = {
    "hypertension": ["I10", "I11", "I12", "I13"],
    "diabetes_mellitus": ["E11", "E10", "E13", "E11.9"],
    "coronary_artery_disease": ["I25", "I25.1", "I25.10"],
    "heart_failure": ["I50", "I50.9", "I50.1"],
    "atrial_fibrillation": ["I48", "I48.0", "I48.1", "I48.91"],
    "chronic_kidney_disease": ["N18", "N18.3", "N18.4", "N18.5"],
    "copd": ["J44", "J44.1", "J44.0"],
    "asthma": ["J45", "J45.9", "J45.20"],
    "obesity": ["E66", "E66.0", "E66.9"],
    "sleep_apnea": ["G47.33", "G47.3"],
    "hypothyroidism": ["E03", "E03.9"],
    "hyperthyroidism": ["E05", "E05.9"],
    "anemia": ["D64", "D50", "D64.9"],
    "coagulopathy": ["D68", "D65", "D68.9"],
    "liver_disease": ["K70", "K74", "K76.0"],
    "stroke_tia": ["I63", "G45", "I69"],
    "peripheral_vascular_disease": ["I73", "I70", "I73.9"],
    "depression": ["F32", "F33", "F32.9"],
    "anxiety": ["F41", "F41.1", "F41.9"],
    "osteoarthritis": ["M19", "M15", "M19.90"],
}

# Clinical synonyms and variations for each comorbidity
COMORBIDITY_SYNONYMS = {
    "hypertension": [
        "hypertension", "HTN", "high blood pressure", "elevated BP",
        "hypertensive", "blood pressure poorly controlled", "essential hypertension"
    ],
    "diabetes_mellitus": [
        "diabetes", "DM", "diabetes mellitus", "type 2 diabetes", "T2DM",
        "type 1 diabetes", "T1DM", "diabetic", "hyperglycemia", "insulin-dependent"
    ],
    "coronary_artery_disease": [
        "coronary artery disease", "CAD", "ischemic heart disease", "IHD",
        "angina", "myocardial infarction", "MI", "CABG", "stent placement",
        "coronary stents", "prior MI"
    ],
    "heart_failure": [
        "heart failure", "CHF", "congestive heart failure", "systolic dysfunction",
        "diastolic dysfunction", "reduced ejection fraction", "HFrEF", "HFpEF",
        "cardiomyopathy"
    ],
    "atrial_fibrillation": [
        "atrial fibrillation", "AFib", "AF", "a-fib", "paroxysmal atrial fibrillation",
        "persistent atrial fibrillation", "chronic atrial fibrillation"
    ],
    "chronic_kidney_disease": [
        "chronic kidney disease", "CKD", "renal insufficiency", "renal failure",
        "ESRD", "end-stage renal disease", "dialysis", "nephropathy",
        "elevated creatinine", "GFR"
    ],
    "copd": [
        "COPD", "chronic obstructive pulmonary disease", "emphysema",
        "chronic bronchitis", "obstructive lung disease"
    ],
    "asthma": [
        "asthma", "reactive airway disease", "bronchospasm", "asthmatic",
        "inhaler use", "bronchodilator"
    ],
    "obesity": [
        "obesity", "obese", "BMI", "morbid obesity", "overweight",
        "body mass index", "bariatric"
    ],
    "sleep_apnea": [
        "sleep apnea", "OSA", "obstructive sleep apnea", "CPAP", "BiPAP",
        "sleep disordered breathing", "snoring"
    ],
    "hypothyroidism": [
        "hypothyroidism", "hypothyroid", "underactive thyroid", "levothyroxine",
        "synthroid", "thyroid replacement"
    ],
    "hyperthyroidism": [
        "hyperthyroidism", "hyperthyroid", "overactive thyroid", "Graves disease",
        "thyrotoxicosis"
    ],
    "anemia": [
        "anemia", "anaemia", "low hemoglobin", "low hgb", "iron deficiency",
        "hemoglobin", "hematocrit"
    ],
    "coagulopathy": [
        "coagulopathy", "bleeding disorder", "anticoagulation", "warfarin",
        "coumadin", "INR", "thrombocytopenia", "platelet disorder"
    ],
    "liver_disease": [
        "liver disease", "cirrhosis", "hepatitis", "liver failure",
        "elevated LFTs", "hepatic", "NAFLD", "alcoholic liver disease"
    ],
    "stroke_tia": [
        "stroke", "TIA", "transient ischemic attack", "CVA", "cerebrovascular accident",
        "prior stroke", "history of stroke"
    ],
    "peripheral_vascular_disease": [
        "peripheral vascular disease", "PVD", "PAD", "peripheral arterial disease",
        "claudication", "peripheral ischemia"
    ],
    "depression": [
        "depression", "major depressive disorder", "MDD", "depressive",
        "antidepressant", "SSRI", "mood disorder"
    ],
    "anxiety": [
        "anxiety", "anxiety disorder", "GAD", "generalized anxiety",
        "panic disorder", "anxiolytic", "benzodiazepine"
    ],
    "osteoarthritis": [
        "osteoarthritis", "OA", "degenerative joint disease", "DJD",
        "arthritis", "joint pain", "arthritic"
    ],
}

# Template clinical note components
NOTE_TEMPLATES = [
    """PREOPERATIVE ASSESSMENT NOTE
Patient: {name}, Age: {age}, Sex: {sex}
Procedure: {procedure}
ASA Classification: {asa}

PAST MEDICAL HISTORY:
{pmh}

MEDICATIONS:
{meds}

REVIEW OF SYSTEMS:
{ros}

PHYSICAL EXAMINATION:
BP: {bp} mmHg, HR: {hr} bpm, RR: {rr}/min, O2 Sat: {o2sat}%
Weight: {weight} kg, Height: {height} cm, BMI: {bmi}

ASSESSMENT AND PLAN:
{assessment}
""",
    """ANESTHESIA PREOPERATIVE EVALUATION
Patient: {name}
DOB: {age} years old
Planned Surgery: {procedure}

MEDICAL HISTORY:
{pmh}

CURRENT MEDICATIONS:
{meds}

PERTINENT FINDINGS:
{ros}

VITAL SIGNS:
Blood pressure: {bp}, Heart rate: {hr}, SpO2: {o2sat}%
BMI: {bmi} kg/m2

ANESTHETIC CONSIDERATIONS:
{assessment}
""",
]

def generate_synthetic_notes(n_patients=200, seed=42):
    """Generate synthetic preoperative clinical notes with ground truth labels."""
    rng = np.random.RandomState(seed)
    
    procedures = [
        "total knee replacement", "laparoscopic cholecystectomy",
        "coronary artery bypass grafting", "hip arthroplasty",
        "colectomy", "appendectomy", "hernia repair",
        "thyroidectomy", "prostatectomy", "hysterectomy",
        "spinal fusion", "carotid endarterectomy",
        "aortic valve replacement", "Whipple procedure"
    ]
    
    male_names = ["James", "Robert", "John", "Michael", "David", "William", "Richard",
                  "Joseph", "Thomas", "Charles", "Christopher", "Daniel", "Matthew"]
    female_names = ["Mary", "Patricia", "Jennifer", "Linda", "Barbara", "Elizabeth",
                    "Susan", "Jessica", "Sarah", "Karen", "Lisa", "Nancy", "Betty"]
    
    medication_map = {
        "hypertension": ["lisinopril 10mg daily", "amlodipine 5mg daily",
                         "metoprolol 25mg twice daily", "hydrochlorothiazide 25mg daily"],
        "diabetes_mellitus": ["metformin 1000mg twice daily", "insulin glargine 20 units nightly",
                              "glipizide 5mg daily", "sitagliptin 100mg daily"],
        "coronary_artery_disease": ["aspirin 81mg daily", "atorvastatin 40mg daily",
                                     "clopidogrel 75mg daily", "nitroglycerin PRN"],
        "heart_failure": ["furosemide 40mg daily", "carvedilol 12.5mg twice daily",
                          "spironolactone 25mg daily", "sacubitril/valsartan 24/26mg twice daily"],
        "atrial_fibrillation": ["apixaban 5mg twice daily", "warfarin 5mg daily",
                                "digoxin 0.125mg daily", "amiodarone 200mg daily"],
        "chronic_kidney_disease": ["sevelamer 800mg three times daily", "epoetin alfa weekly",
                                   "sodium bicarbonate 650mg three times daily"],
        "copd": ["tiotropium inhaler daily", "albuterol inhaler PRN",
                 "fluticasone/salmeterol inhaler twice daily", "prednisone 10mg daily"],
        "asthma": ["albuterol inhaler PRN", "fluticasone inhaler twice daily",
                   "montelukast 10mg daily"],
        "hypothyroidism": ["levothyroxine 100mcg daily", "synthroid 75mcg daily"],
        "depression": ["sertraline 100mg daily", "fluoxetine 20mg daily",
                       "escitalopram 10mg daily", "bupropion 150mg daily"],
        "anxiety": ["lorazepam 0.5mg PRN", "buspirone 10mg twice daily",
                    "clonazepam 0.5mg daily"],
        "coagulopathy": ["warfarin 5mg daily", "heparin 5000 units subcutaneous",
                         "enoxaparin 40mg daily"],
    }
    
    patients = []
    
    for i in range(n_patients):
        sex = "Male" if rng.rand() > 0.5 else "Female"
        age = int(rng.randint(35, 85))
        name = rng.choice(male_names if sex == "Male" else female_names)
        procedure = rng.choice(procedures)
        
        # Assign comorbidities with realistic prevalence
        comorbidity_probs = {
            "hypertension": 0.65,
            "diabetes_mellitus": 0.35,
            "coronary_artery_disease": 0.25,
            "heart_failure": 0.15,
            "atrial_fibrillation": 0.20,
            "chronic_kidney_disease": 0.20,
            "copd": 0.18,
            "asthma": 0.12,
            "obesity": 0.40,
            "sleep_apnea": 0.25,
            "hypothyroidism": 0.15,
            "hyperthyroidism": 0.05,
            "anemia": 0.20,
            "coagulopathy": 0.10,
            "liver_disease": 0.08,
            "stroke_tia": 0.10,
            "peripheral_vascular_disease": 0.12,
            "depression": 0.22,
            "anxiety": 0.20,
            "osteoarthritis": 0.30,
        }
        
        # Age-adjust probabilities
        age_factor = (age - 35) / 50.0
        patient_comorbidities = []
        for comorb, base_prob in comorbidity_probs.items():
            adjusted_prob = min(0.95, base_prob * (1 + 0.5 * age_factor))
            if rng.rand() < adjusted_prob:
                patient_comorbidities.append(comorb)
        
        # Ensure at least 1 comorbidity
        if not patient_comorbidities:
            patient_comorbidities = [rng.choice(list(comorbidity_probs.keys()))]
        
        # Generate PMH text
        pmh_items = []
        for comorb in patient_comorbidities:
            # Use random synonym for variety
            synonyms = COMORBIDITY_SYNONYMS[comorb]
            chosen_term = rng.choice(synonyms)
            pmh_items.append(f"- {chosen_term.capitalize()}")
        pmh_text = "\n".join(pmh_items)
        
        # Generate medications
        med_items = []
        for comorb in patient_comorbidities:
            if comorb in medication_map:
                med = rng.choice(medication_map[comorb])
                med_items.append(f"- {med}")
        if not med_items:
            med_items = ["- No current medications"]
        meds_text = "\n".join(med_items[:6])  # limit to 6 meds
        
        # Generate ROS
        ros_items = []
        if "hypertension" in patient_comorbidities:
            ros_items.append("Cardiovascular: Known hypertension, on antihypertensive therapy")
        if "diabetes_mellitus" in patient_comorbidities:
            ros_items.append("Endocrine: Diabetes mellitus, glucose monitoring at home")
        if "copd" in patient_comorbidities or "asthma" in patient_comorbidities:
            ros_items.append("Respiratory: Chronic lung disease, uses inhalers")
        if "heart_failure" in patient_comorbidities:
            ros_items.append("Cardiovascular: Dyspnea on exertion, lower extremity edema")
        if not ros_items:
            ros_items = ["No significant findings on review of systems"]
        ros_text = ". ".join(ros_items)
        
        # Vitals
        bmi = float(rng.randint(22, 45) if "obesity" in patient_comorbidities else rng.randint(18, 30))
        height = float(rng.randint(155, 190))
        weight = round(bmi * (height / 100) ** 2, 1)
        bp_sys = rng.randint(130, 170) if "hypertension" in patient_comorbidities else rng.randint(110, 135)
        bp_dia = rng.randint(80, 100) if "hypertension" in patient_comorbidities else rng.randint(65, 85)
        hr = rng.randint(60, 110)
        o2sat = rng.randint(92, 99) if "copd" in patient_comorbidities else rng.randint(96, 100)
        
        # ASA classification
        n_major = sum(1 for c in patient_comorbidities if c in [
            "coronary_artery_disease", "heart_failure", "chronic_kidney_disease",
            "liver_disease", "stroke_tia", "coagulopathy"
        ])
        if n_major >= 2:
            asa = "IV"
        elif n_major == 1 or len(patient_comorbidities) >= 3:
            asa = "III"
        elif len(patient_comorbidities) >= 1:
            asa = "II"
        else:
            asa = "I"
        
        # Assessment
        assessment_parts = [f"Patient presents for {procedure}."]
        if patient_comorbidities:
            assessment_parts.append(
                f"Significant comorbidities include {', '.join(patient_comorbidities[:3])}."
            )
        assessment_parts.append(f"Anesthetic risk: ASA {asa}.")
        assessment_text = " ".join(assessment_parts)
        
        # Choose template
        template = NOTE_TEMPLATES[i % len(NOTE_TEMPLATES)]
        note_text = template.format(
            name=name,
            age=age,
            sex=sex,
            procedure=procedure,
            asa=asa,
            pmh=pmh_text,
            meds=meds_text,
            ros=ros_text,
            bp=f"{bp_sys}/{bp_dia}",
            hr=str(hr),
            rr="16",
            o2sat=str(o2sat),
            weight=str(weight),
            height=str(height),
            bmi=str(round(bmi, 1)),
            assessment=assessment_text,
        )
        
        patients.append({
            "patient_id": f"PT{i+1:04d}",
            "note": note_text,
            "ground_truth_comorbidities": patient_comorbidities,
            "asa_class": asa,
            "age": age,
            "sex": sex,
            "procedure": procedure,
        })
    
    return patients