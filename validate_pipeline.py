# validate_pipeline.py
import pandas as pd
import numpy as np
from train_model import extract_bounds  # if refactored, otherwise re-implement
from build_fusion import fuse
import joblib

df = pd.read_csv("data.csv")
# Simple checks
print("Total tests:", len(df))
print("Abnormal fraction:", df.get('is_abnormal', df.apply(lambda r: 0, axis=1)).mean())

# Synthetic stress tests
stress = []
# generate extreme hyperglycemia
stress.append({'Patient_Name':'SYN1','Age':60,'Sex':'M','Test_Name':'Fasting Blood Sugar','Result':500,'Reference_Interval':'74 - 106','Flag':'H'})
# severe anemia
stress.append({'Patient_Name':'SYN2','Age':35,'Sex':'F','Test_Name':'Hemoglobin','Result':6,'Reference_Interval':'13.0 - 16.5','Flag':'L'})

stress_df = pd.DataFrame(stress)
stress_df.to_csv("stress_cases.csv", index=False)
print("Created stress_cases.csv — run the app and upload this file to verify red-flagging & ranking.")
