# text_knowledge.py
from sentence_transformers import SentenceTransformer
import numpy as np
import joblib
import json
from pathlib import Path

MODEL_NAME = "all-MiniLM-L6-v2"  # small and fast
KB_PATH = Path("diagnosis_kb.json")
EMB_PATH = Path("kb_embeddings.joblib")

# Example KB: list of diagnoses with canonical evidence phrases.
DEFAULT_KB = [
    {"diagnosis": "Diabetes Mellitus", 
     "phrases": ["polyuria", "polydipsia", "elevated blood glucose", "high HbA1c", "hyperglycemia", "frequent urination"]},

    {"diagnosis": "Anemia", 
     "phrases": ["low hemoglobin", "fatigue", "pallor", "low hematocrit", "microcytic", "low MCV"]},

    {"diagnosis": "Acute Kidney Injury", 
     "phrases": ["elevated creatinine", "reduced urine output", "high urea", "azotemia"]},

    {"diagnosis": "Chronic Kidney Disease", 
     "phrases": ["persistent high creatinine", "low eGFR", "proteinuria", "chronic renal impairment"]},

    {"diagnosis": "Liver Dysfunction", 
     "phrases": ["elevated bilirubin", "jaundice", "high SGPT", "high SGOT", "liver enzymes elevated"]},

    {"diagnosis": "Sepsis", 
     "phrases": ["fever", "hypotension", "tachycardia", "elevated lactate", "signs of infection"]},

    {"diagnosis": "Myocardial Infarction", 
     "phrases": ["chest pain", "troponin rise", "ECG changes", "shortness of breath"]},

    {"diagnosis": "Vitamin D Deficiency", 
     "phrases": ["low vitamin d", "bone pain", "osteopenia", "low bone density"]},

    {"diagnosis": "Dyslipidemia", 
     "phrases": ["high cholesterol", "high triglycerides", "elevated LDL", "low HDL", "lipid abnormality"]},

    {"diagnosis": "Prostate Cancer Risk", 
     "phrases": ["elevated PSA", "prostate enlargement", "urinary obstruction symptoms"]},

    {"diagnosis": "Infection", 
     "phrases": ["high WBC", "fever", "neutrophilia", "leukocytosis", "bacterial infection"]},

    {"diagnosis": "Leukopenia", 
     "phrases": ["low WBC", "viral infection", "immunosuppression", "neutropenia"]},

    {"diagnosis": "Thrombocytopenia", 
     "phrases": ["low platelets", "easy bruising", "bleeding tendency"]},

    {"diagnosis": "Electrolyte Imbalance", 
     "phrases": ["low sodium", "high potassium", "hypocalcemia", "hyperkalemia", "electrolyte disturbance"]}
]


def build_kb(path=KB_PATH):
    if not path.exists():
        path.write_text(json.dumps(DEFAULT_KB, indent=2))
    return path

def load_kb(path=KB_PATH):
    return json.loads(Path(path).read_text())

def compute_kb_embeddings(model_name=MODEL_NAME, kb_path=KB_PATH, emb_path=EMB_PATH):
    kb = load_kb(kb_path)
    model = SentenceTransformer(model_name)
    diag_texts = []
    mapping = []
    for d in kb:
        text = " . ".join(d['phrases'])
        diag_texts.append(text)
        mapping.append(d['diagnosis'])
    embeddings = model.encode(diag_texts, convert_to_numpy=True, normalize_embeddings=True)
    joblib.dump({'mapping': mapping, 'embeddings': embeddings}, emb_path)
    return emb_path

def query_notes(notes, top_k=3, model_name=MODEL_NAME, emb_path=EMB_PATH):
    # notes: single string (clinical note)
    from numpy import dot
    import joblib
    model = SentenceTransformer(model_name)
    bundle = joblib.load(emb_path)
    mapping = bundle['mapping']
    kb_emb = bundle['embeddings']
    note_emb = model.encode([notes], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = kb_emb.dot(note_emb)  # cosine since normalized
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = []
    for i in top_idx:
        results.append({'diagnosis': mapping[i], 'score': float(sims[i])})
    return results

if __name__ == "__main__":
    build_kb()
    compute_kb_embeddings()
    print("KB ready. Run query_notes('your note here') after importing this module.")
