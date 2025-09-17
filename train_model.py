# train_model.py
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = Path("data.csv")
OUT_MODEL = Path("abnormality_rf_model.joblib")

def extract_bounds(ref):
    if pd.isna(ref):
        return (np.nan, np.nan)
    s = str(ref).strip()
    try:
        if "-" in s:
            low, high = s.split("-")
            return float(low.strip().split()[0]), float(high.strip().split()[0])
        if s.startswith("<"):
            return (np.nan, float(s.replace("<","").strip().split()[0]))
        if s.startswith(">"):
            return (float(s.replace(">","").strip().split()[0]), np.nan)
    except Exception:
        return (np.nan, np.nan)
    return (np.nan, np.nan)

def main():
    df = pd.read_csv(DATA_PATH)

    # Required columns: Test_Name, Result, Flag, Reference_Interval, Age, Sex
    df.columns = [c.strip() for c in df.columns]

    # Parse reference intervals
    df[['Lower_Bound','Upper_Bound']] = df['Reference_Interval'].apply(
        lambda x: pd.Series(extract_bounds(x))
    )

    # Numeric result
    df['Result_num'] = pd.to_numeric(df['Result'], errors='coerce')

    # Label
    def label_row(r):
        flag = str(r.get('Flag','')).strip().upper()
        if flag in ['H','L','A','AB','AA','+']:
            return 1
        val, lo, hi = r['Result_num'], r['Lower_Bound'], r['Upper_Bound']
        if pd.notna(lo) and pd.notna(hi):
            return 1 if (pd.notna(val) and (val < lo or val > hi)) else 0
        if pd.isna(lo) and pd.notna(hi):
            return 1 if (pd.notna(val) and val > hi) else 0
        if pd.notna(lo) and pd.isna(hi):
            return 1 if (pd.notna(val) and val < lo) else 0
        return 0

    df['is_abnormal'] = df.apply(label_row, axis=1).astype(int)

    # Features
    df['Age_num'] = pd.to_numeric(df.get('Age', 0), errors='coerce').fillna(0)
    sex_dummies = pd.get_dummies(df.get('Sex', 'U').fillna('U'), prefix='sex', dtype=int)
    test_dummies = pd.get_dummies(df['Test_Name'].fillna('UNKNOWN'), prefix='T', dtype=int)

    X = pd.concat([df[['Result_num','Age_num']].fillna(0), sex_dummies, test_dummies], axis=1)
    y = df['is_abnormal'].astype(int)

    # Train
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    # Save model + features + training data
    joblib.dump(
        {"model": model, "features": X.columns.tolist(), "X_train": X, "y_train": y},
        OUT_MODEL
    )
    print(f"✅ Model saved to: {OUT_MODEL}")

if __name__ == "__main__":
    main()
