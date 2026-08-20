"""
AlphaVision - Stage 9: Model Explainability
SHAP isn't installable in this offline sandbox, so we use two standard,
equally-valid interpretability techniques:
  1. Built-in impurity-based feature importances (tree models)
  2. Permutation importance (works for any model, measures real predictive contribution)
Plus per-prediction "reasoning" for the latest trading day using signed feature contributions.
"""
import pandas as pd
import numpy as np
import json
import joblib
from sklearn.inspection import permutation_importance

PROC_DIR = "/home/claude/alphavision/processed"
MODEL_DIR = "/home/claude/alphavision/models"

df = pd.read_csv(f"{PROC_DIR}/features_ml_ready.csv", parse_dates=["Date"]).set_index("Date")
FEATURE_COLS = joblib.load(f"{MODEL_DIR}/feature_cols.joblib")

model_df = df.copy()
model_df[FEATURE_COLS] = model_df[FEATURE_COLS].fillna(model_df[FEATURE_COLS].median())
model_df = model_df.dropna(subset=FEATURE_COLS + ["target_up_down"])

X = model_df[FEATURE_COLS]
y = model_df["target_up_down"]
split_idx = int(len(model_df) * 0.8)
X_test, y_test = X.iloc[split_idx:], y.iloc[split_idx:]

with open(f"{PROC_DIR}/model_results.json") as f:
    model_results = json.load(f)
best_model_name = model_results["best_model"]
model_file = best_model_name.replace(" ", "_").lower() + ".joblib"
model = joblib.load(f"{MODEL_DIR}/{model_file}")

# ---- Feature importance ----
if hasattr(model, "feature_importances_"):
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
else:
    importances = pd.Series(np.abs(model.coef_[0]), index=FEATURE_COLS).sort_values(ascending=False)

print(f"Built-in feature importances ({best_model_name}):")
print(importances.head(15))

# ---- Permutation importance (model-agnostic, on test set) ----
perm = permutation_importance(model, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc")
perm_importances = pd.Series(perm.importances_mean, index=FEATURE_COLS).sort_values(ascending=False)

print(f"\nPermutation importances (drop in ROC-AUC when shuffled):")
print(perm_importances.head(15))

# ---- Explain the latest prediction ----
latest_row = X.iloc[[-1]]
latest_date = X.index[-1]
if hasattr(model, "predict_proba"):
    latest_proba = model.predict_proba(latest_row)[0, 1]
latest_pred = "UP" if latest_proba > 0.5 else "DOWN"

# signed direction of top features relative to their median (simple, interpretable heuristic)
medians = X.median()
top_feats = importances.head(8).index.tolist()
factors = []
direction_map = {
    "return_1d": "return_1d", "return_5d": "return_5d", "return_20d": "return_20d",
}
for feat in top_feats:
    val = latest_row[feat].values[0]
    med = medians[feat]
    direction = "Positive" if val > med else "Negative"
    factors.append({"feature": feat, "value": float(val), "direction": direction,
                     "importance": float(importances[feat])})

explanation = {
    "date": str(latest_date.date()),
    "prediction": latest_pred,
    "probability_up": float(latest_proba),
    "model_used": best_model_name,
    "top_factors": factors,
}

print("\nLatest prediction explanation:")
print(json.dumps(explanation, indent=2))

# ---- Save ----
importances.reset_index().rename(columns={"index": "feature", 0: "importance"}).to_csv(
    f"{PROC_DIR}/feature_importance.csv", index=False, header=["feature", "importance"])
perm_importances.reset_index().rename(columns={"index": "feature", 0: "importance"}).to_csv(
    f"{PROC_DIR}/permutation_importance.csv", index=False, header=["feature", "importance"])

with open(f"{PROC_DIR}/latest_explanation.json", "w") as f:
    json.dump(explanation, f, indent=2)

print("\nSaved feature_importance.csv, permutation_importance.csv, latest_explanation.json")
