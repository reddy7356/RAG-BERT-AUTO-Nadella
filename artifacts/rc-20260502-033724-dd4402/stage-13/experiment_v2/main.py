"""
Clinical data definitions: comorbidity categories, synonyms, ICD codes.
"""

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