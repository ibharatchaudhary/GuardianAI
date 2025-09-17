# streamlit_app.py
"""
AI Diagnostic & Triage Support System - Streamlit app
Prereqs (same folder):
 - data.csv
 - abnormality_rf_model.joblib  (bundle contains: model, features, X_train)
 - kb_embeddings.joblib         (created by compute_kb_embeddings())
 - text_knowledge.py
 - build_fusion.py
Run:
    streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from io import BytesIO
import os
import json

st.set_page_config(page_title="AI Diagnostic & Triage Assistant", layout="wide")
st.title("Guardian AI")

# --- Utilities / config ---
MODEL_BUNDLE = Path("abnormality_rf_model.joblib")
KB_EMB = Path("kb_embeddings.joblib")
DEFAULT_CSV = Path("data.csv")

# Risk thresholds (tunable)
RISK_THRESHOLDS = {
    "high": 0.70,
    "medium": 0.40
}

# Red-flag rules (lab name -> (comparison, threshold, message, urgency_level))
LAB_RED_FLAG_RULES = {
    "Fasting Blood Sugar": (">", 200, "Critical hyperglycemia (possible hyperosmolar state/DKA)", "High"),
    "Hemoglobin": ("<", 8, "Severe anemia", "High"),
    "Creatinine": (">", 2.0, "Acute/Severe kidney injury possible", "High"),
    "PSA": (">", 10, "High PSA — urgent urology review suggested", "High"),
    "Troponin": (">", 0.04, "Troponin elevated — possible myocardial injury", "High"),  # example
    "Platelet Count": ("<", 50000, "Severe thrombocytopenia — bleeding risk", "High"),
}

# Urgent keyterms for clinical notes that suggest immediate escalation
URGENT_NOTE_KEYWORDS = {
    "sepsis": "Suspected sepsis / systemic infection — urgent escalation",
    "stroke": "Possible stroke — immediate neuro evaluation (time-sensitive)",
    "mi": "Possible myocardial infarction (MI) — urgent cardiology/ER",
    "myocardial infarction": "Possible myocardial infarction (MI) — urgent cardiology/ER",
    "chest pain": "Chest pain with high-risk features — consider ACS pathway",
    "shortness of breath": "Respiratory distress — consider immediate review",
    "collapse": "Collapse/LOC — urgent evaluation",
    "hypotension": "Hypotension — urgent hemodynamic assessment",
    "tachycardia": "Marked tachycardia — consider sepsis/arrhythmia",
}

# --- load model bundle safely ---
@st.cache_data(show_spinner=False)
def load_model_bundle(path=MODEL_BUNDLE):
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found at {path}. Run train_model.py first.")
    bundle = joblib.load(path)
    model = bundle.get("model")
    features = bundle.get("features")
    X_train = bundle.get("X_train", None)
    return model, features, X_train

# --- attempt to import fusion & text modules, fallback if missing ---
try:
    from build_fusion import fuse as fusion_fuse
except Exception:
    fusion_fuse = None

try:
    from text_knowledge import query_notes, compute_kb_embeddings
except Exception:
    query_notes = None
    compute_kb_embeddings = None

# --- load model ---
try:
    model, feature_cols, X_train_bundle = load_model_bundle()
except Exception as e:
    st.error(f"Failed to load model bundle: {e}")
    st.stop()

# Ensure KB embeddings exist
if compute_kb_embeddings is not None and not KB_EMB.exists():
    with st.spinner("Building text KB embeddings (one-time)..."):
        compute_kb_embeddings()

# --- UI: upload & notes ---
st.sidebar.header("Patient & Data")
uploaded = st.sidebar.file_uploader(
    "Upload lab CSV (columns: Patient_Name, Age, Sex, Test_Name, Result, Flag, Unit, Reference_Interval)",
    type=["csv"]
)
note_text = st.sidebar.text_area("Clinical note / presenting complaint (optional)", height=200)
run_btn = st.sidebar.button("Run diagnostic")

# If no upload, use default data.csv
if uploaded:
    df_raw = pd.read_csv(uploaded)
else:
    if DEFAULT_CSV.exists():
        df_raw = pd.read_csv(DEFAULT_CSV)
    else:
        st.error("No input CSV provided and default data.csv not found.")
        st.stop()

# --- Preprocess labs ---
def preprocess_labs(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    def extract_bounds(ref):
        if pd.isna(ref): return (np.nan, np.nan)
        s = str(ref).strip()
        try:
            if '-' in s:
                parts = s.split('-')
                return float(parts[0].strip().split()[0]), float(parts[1].strip().split()[0])
            if s.startswith('<'):
                return (np.nan, float(s.replace('<','').strip().split()[0]))
            if s.startswith('>'):
                return (float(s.replace('>','').strip().split()[0]), np.nan)
        except:
            return (np.nan, np.nan)
        return (np.nan, np.nan)

    df[['Lower_Bound','Upper_Bound']] = df['Reference_Interval'].apply(lambda x: pd.Series(extract_bounds(x)))
    df['Result_num'] = pd.to_numeric(df['Result'], errors='coerce')

    def label_row(r):
        flag = str(r.get('Flag','')).strip().upper()
        if flag in ['H','L','A','AB','AA','+']:
            return 1
        val = r['Result_num']
        lo, hi = r['Lower_Bound'], r['Upper_Bound']
        if pd.notna(lo) and pd.notna(hi):
            return 1 if (pd.notna(val) and (val < lo or val > hi)) else 0
        if pd.isna(lo) and pd.notna(hi):
            return 1 if (pd.notna(val) and val > hi) else 0
        if pd.notna(lo) and pd.isna(hi):
            return 1 if (pd.notna(val) and val < lo) else 0
        return 0

    df['is_abnormal'] = df.apply(label_row, axis=1).astype(int)
    df['Age_num'] = pd.to_numeric(df.get('Age', 0), errors='coerce').fillna(0)
    return df

df = preprocess_labs(df_raw)

# --- Build feature matrix ---
def build_feature_matrix(df, feature_cols):
    sex_dummies = pd.get_dummies(df.get('Sex','U').fillna('U'), prefix='sex', dtype=int)
    test_dummies = pd.get_dummies(df['Test_Name'].fillna('UNKNOWN'), prefix='T', dtype=int)
    X = pd.concat([df[['Result_num','Age_num']].fillna(0), sex_dummies, test_dummies], axis=1)
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0
    X = X[feature_cols]
    return X

X = build_feature_matrix(df, feature_cols)

try:
    probs = model.predict_proba(X)
except Exception:
    probs = None

preds = model.predict(X)
df['pred_is_abnormal'] = preds
if probs is not None:
    df['pred_prob_abnormal'] = probs[:, 1]

# --- Fusion: labs + notes ---
def simple_lab_condition_scores(df):
    cond_map = {
        "Diabetes Mellitus": ["Fasting Blood Sugar", "HbA1c", "Mean Blood Glucose"],
        "Anemia": ["Hemoglobin", "MCV", "MCH", "Hematocrit"],
        "Acute Kidney Injury": ["Creatinine", "Urea", "Blood Urea Nitrogen"],
        "Liver Dysfunction": ["SGPT", "SGOT", "Total Bilirubin"],
        "Prostate Risk": ["PSA"],
        "Vitamin D Deficiency": ["Vitamin D"],
        "Dyslipidemia": ["Cholesterol","Triglyceride","HDL Cholesterol","LDL Cholesterol"]
    }
    scores = {}
    for cond, tests in cond_map.items():
        relevant = df[df['Test_Name'].isin(tests)]
        scores[cond] = relevant['is_abnormal'].sum() / len(relevant) if len(relevant) else 0.0
    return scores

def get_text_scores(note):
    if query_notes is None or not note or not str(note).strip():
        return {}
    hits = query_notes(note, top_k=8)
    return {h['diagnosis']: float(h['score']) for h in hits}

def fuse_scores(df, note):
    if fusion_fuse is not None:
        fused, text_hits = fusion_fuse(df, note)
        return fused, text_hits
    lab_scores = simple_lab_condition_scores(df)
    text_scores_map = get_text_scores(note)
    all_conditions = set(list(lab_scores.keys()) + list(text_scores_map.keys()))
    fused = []
    for cond in all_conditions:
        ls = lab_scores.get(cond, 0.0)
        ts_raw = text_scores_map.get(cond, 0.0)
        ts = (ts_raw + 1.0)/2.0 if ts_raw < 0.0 else ts_raw
        combined = 0.6 * ls + 0.4 * ts
        fused.append({"condition": cond, "lab_score": float(ls), "text_score": float(ts), "combined_score": float(combined)})
    fused = sorted(fused, key=lambda x: x['combined_score'], reverse=True)
    text_hits = [{"diagnosis": k, "score": v} for k, v in text_scores_map.items()]
    return fused, text_hits

# --- Gemini explanation helper ---
import google.generativeai as genai
genai.configure(api_key=os.environ.get("GEMINI_API_KEY", "AIzaSyB2DBL5MrTaJ2c5_i1ZkxGZnrSbVbFaw9s"))

def explain_text_hits(note, hits):
    if not note or not note.strip():
        return "⚠️ No patient note provided. Cannot generate clinical explanation."
    if not hits:
        return "No evidence to explain."
    diagnoses = "\n".join([f"- {h['diagnosis']} (score {h['score']:.2f})" for h in hits])
    prompt = f"""
    You are a medical reasoning assistant. A patient presents with the note:
    "{note}"

    Candidate diagnoses from semantic search:
    {diagnoses}

    Please explain, in 3–4 concise clinician-facing sentences, why these diagnoses
    might be considered based on the note, and what additional context would support or refute them.
    """
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        resp = model.generate_content(prompt)
        return resp.text
    except Exception as e:
        return f"⚠️ Gemini API failed: {e}"

# --- Run ---
if run_btn:
    fused, text_hits = fuse_scores(df, note_text)

    def risk_label(score):
        if score >= RISK_THRESHOLDS['high']:
            return ("High", "Red")
        if score >= RISK_THRESHOLDS['medium']:
            return ("Medium", "Orange")
        return ("Low", "Green")

    red_alerts = []
    for _, row in df.iterrows():
        t = row['Test_Name']; val = row['Result_num']
        if t in LAB_RED_FLAG_RULES and pd.notna(val):
            op, thr, msg, urgency = LAB_RED_FLAG_RULES[t]
            if op == ">" and val > thr:
                red_alerts.append((urgency, msg, f"{t}: {val}"))
            if op == "<" and val < thr:
                red_alerts.append((urgency, msg, f"{t}: {val}"))

    note_lower = (note_text or "").lower()
    for k, v in URGENT_NOTE_KEYWORDS.items():
        if k in note_lower:
            red_alerts.append(("High", v, f"Keyword found in notes: '{k}'"))

    st.subheader("1) Structured Lab Results (with model predictions)")
    st.dataframe(df[['Patient_Name','Age','Sex','Test_Name','Result','Unit','Reference_Interval','Flag','pred_is_abnormal']])

    st.subheader("2) Red-flag Alerts (generated)")
    if red_alerts:
        for level, msg, detail in red_alerts:
            st.error(f"{level} — {msg} | {detail}")
    else:
        st.success("No immediate red-flag alerts detected.")

    st.subheader("3) Ranked Diagnoses (fusion of labs + notes)")
    fused_df = pd.DataFrame(fused)
    if not fused_df.empty:
        fused_df['risk_label'] = fused_df['combined_score'].apply(lambda s: risk_label(s)[0])
        fused_df['risk_color'] = fused_df['combined_score'].apply(lambda s: risk_label(s)[1])
        st.table(fused_df[['condition','combined_score','lab_score','text_score','risk_label']].head(10))
    else:
        st.write("No conditions found by the fusion logic.")

    st.subheader("4) Text-based Evidence (from notes)")
    if not note_text or not note_text.strip():
        st.error("⚠️ No clinical note provided. Please add one in the sidebar for text-based reasoning.")
    elif text_hits:
        st.write("**Raw hits:**")
        for h in text_hits:
            st.write(f"- {h['diagnosis']} (score {h['score']:.3f})")
        st.write("**Explanation (via Gemini):**")
        st.info(explain_text_hits(note_text, text_hits[:5]))
    else:
        st.write("No text evidence (no matches found).")

    # SHAP explainability
    st.subheader("5) Explainability — SHAP (structured model)")
    try:
        background = X_train_bundle if X_train_bundle is not None else X
        explainer = shap.TreeExplainer(model, data=background)
        raw_shap = explainer.shap_values(X, check_additivity=False) if hasattr(explainer, "shap_values") else explainer(X)

        if isinstance(raw_shap, list):
            shap_arr = np.abs(np.array(raw_shap)).mean(axis=0)
        else:
            shap_arr = np.abs(raw_shap)
            if shap_arr.ndim == 3:
                shap_arr = shap_arr.mean(axis=2)

        if shap_arr.ndim == 1:
            shap_arr = shap_arr.reshape(1, -1)

        shap_mean = shap_arr.mean(axis=0)

        fig, ax = plt.subplots(figsize=(10, 3))
        ax.bar(range(len(shap_mean)), shap_mean)
        ax.set_xticks(range(len(feature_cols)))
        tick_labels = [f if len(f)<=25 else f[:22]+"..." for f in feature_cols]
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=8)
        ax.set_title("Mean |SHAP value| per feature (importance)")
        plt.tight_layout()
        st.pyplot(fig)

        if X.shape[0] > 0:
            st.subheader("Top feature contributions for first sample")
            sample_sv = raw_shap[0][0] if isinstance(raw_shap, list) else raw_shap[0]
            contribs = list(zip(feature_cols, sample_sv))
            top_contribs = sorted(contribs, key=lambda x: abs(x[1]), reverse=True)[:10]
            for fname, val in top_contribs:
                st.write(f"{fname}: {val:.4f}")

    except Exception as e:
        st.warning(f"SHAP explainability failed: {e}")

    st.subheader("6) Export")
    report = {
        "patient_summary": {
            "patient_sample": df.get('Patient_Name', pd.Series(["Unknown"])).iloc[0] if 'Patient_Name' in df.columns else "Unknown",
            "note_text": note_text
        },
        "ranked_diagnoses": fused,
        "red_alerts": red_alerts
    }

    csv_buf = BytesIO()
    df.to_csv(csv_buf, index=False); csv_buf.seek(0)
    json_buf = BytesIO()
    json_buf.write(json.dumps(report, indent=2).encode("utf-8")); json_buf.seek(0)

    st.download_button("Download full lab table (CSV)", csv_buf, file_name="labs_with_preds.csv", mime="text/csv")
    st.download_button("Download diagnostic report (JSON)", json_buf, file_name="diagnostic_report.json", mime="application/json")

    st.success("Run complete. Review the ranked diagnoses, SHAP explainability and red-flag alerts above.")
else:
    st.info("Upload a CSV or use default data.csv, optionally paste clinical notes, then click 'Run diagnostic' in the sidebar.")
