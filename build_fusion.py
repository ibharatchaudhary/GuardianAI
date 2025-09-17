# build_fusion.py
import joblib
import pandas as pd
import numpy as np
from text_knowledge import query_notes
from pathlib import Path

MODEL_BUNDLE = Path("abnormality_rf_model.joblib")

# mapping tests -> conditions (starter)
CONDITION_MAP = {
    "Diabetes Mellitus": ["Fasting Blood Sugar", "HbA1c", "Mean Blood Glucose"],
    "Anemia": ["Hemoglobin", "MCV", "MCH", "Hematocrit"],
    "Acute Kidney Injury": ["Creatinine", "Urea", "Blood Urea Nitrogen"],
    "Liver Dysfunction": ["SGPT", "SGOT", "Total Bilirubin"],
    "Prostate Risk": ["PSA"],
    "Vitamin D Deficiency": ["Vitamin D"]
}

def load_model():
    return joblib.load(MODEL_BUNDLE)

def score_conditions_from_labs(df):
    # df has Test_Name, Result (numeric), Lower_Bound, Upper_Bound, is_abnormal
    scores = {}
    for cond, tests in CONDITION_MAP.items():
        relevant = df[df['Test_Name'].isin(tests)]
        if len(relevant) == 0:
            scores[cond] = 0.0
        else:
            scores[cond] = relevant['is_abnormal'].sum() / len(relevant)
    return scores

def fuse(df, clinical_note):
    # structured evidence
    lab_scores = score_conditions_from_labs(df)
    # text evidence
    text_hits = query_notes(clinical_note, top_k=6)
    text_scores = {h['diagnosis']: h['score'] for h in text_hits}

    # combine: normalized lab score [0,1] and text cosine [-1,1] -> map to [0,1]
    def norm_text(s):
        return (s + 1)/2 if s is not None else 0.0

    all_conditions = set(list(lab_scores.keys()) + list(text_scores.keys()))
    fused = []
    for cond in all_conditions:
        ls = lab_scores.get(cond, 0.0)
        ts = norm_text(text_scores.get(cond, 0.0))
        # weights: labs 0.6, text 0.4 (tunable)
        combined = 0.6*ls + 0.4*ts
        fused.append({'condition': cond, 'lab_score': ls, 'text_score': ts, 'combined_score': combined})
    fused = sorted(fused, key=lambda x: x['combined_score'], reverse=True)
    return fused, text_hits

if __name__ == "__main__":
    print("Run fuse(df, clinical_note) after importing.")
