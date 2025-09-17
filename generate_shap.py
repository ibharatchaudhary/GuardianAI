# generate_shap.py

import joblib
import shap
import matplotlib.pyplot as plt

# =============================
# Load model bundle
# =============================
bundle = joblib.load("abnormality_rf_model.joblib")
model = bundle["model"]
X_train = bundle["X_train"]

print("✅ Loaded model and training data from bundle")

# =============================
# SHAP explainer
# =============================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)

# =============================
# Summary plot
# =============================
print("🔍 Generating SHAP summary plot...")
shap.summary_plot(shap_values, X_train, show=False)

plt.savefig("shap_summary.png", bbox_inches="tight")
print("✅ SHAP summary saved as shap_summary.png")

# =============================
# Feature importance (bar plot)
# =============================
print("🔍 Generating SHAP bar plot...")
shap.summary_plot(shap_values, X_train, plot_type="bar", show=False)

plt.savefig("shap_bar.png", bbox_inches="tight")
print("✅ SHAP bar plot saved as shap_bar.png")
