"""
AlphaVision - Stage 7 & 8: ML Prediction + Time-Aware Model Evaluation
Compares Logistic Regression, Random Forest, and Gradient Boosting
(sklearn's GBM stands in for XGBoost, which isn't installable offline)
on next-day UP/DOWN direction prediction using chronological train/test splits.
"""
import pandas as pd
import numpy as np
import json
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, roc_curve)

PROC_DIR = "/home/claude/alphavision/processed"
MODEL_DIR = "/home/claude/alphavision/models"

df = pd.read_csv(f"{PROC_DIR}/features_ml_ready.csv", parse_dates=["Date"]).set_index("Date")

FEATURE_COLS = [
    "return_1d", "return_5d", "return_20d", "dist_from_sma20", "dist_from_sma50",
    "dist_from_sma200", "macd", "macd_hist", "rsi_14", "momentum_10",
    "volatility_20", "volatility_50", "volume_change", "volume_ratio",
    "hl_range", "oc_range", "bb_width", "bb_pct", "drawdown",
    "days_since_earnings", "days_to_earnings", "last_earnings_surprise", "is_earnings_week",
    "upgrades_30d", "downgrades_30d", "net_analyst_sentiment_30d", "price_target_gap_pct",
]
# handle any remaining NaNs (e.g. price_target_gap_pct / earnings features before first event)
model_df = df.copy()
model_df[FEATURE_COLS] = model_df[FEATURE_COLS].fillna(model_df[FEATURE_COLS].median())
model_df = model_df.dropna(subset=FEATURE_COLS + ["target_up_down"])

X = model_df[FEATURE_COLS]
y = model_df["target_up_down"]

# ---- Chronological split: 80% train (past) / 20% test (future) ----
split_idx = int(len(model_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
train_dates = (model_df.index[0].date(), model_df.index[split_idx-1].date())
test_dates = (model_df.index[split_idx].date(), model_df.index[-1].date())
print(f"Train: {train_dates[0]} -> {train_dates[1]}  ({len(X_train)} rows)")
print(f"Test:  {test_dates[0]} -> {test_dates[1]}  ({len(X_test)} rows)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
}

results = {}
roc_data = {}
predictions = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    results[name] = {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
    }
    roc_data[name] = {"fpr": fpr.tolist()[::5], "tpr": tpr.tolist()[::5]}  # thin for size
    predictions[name] = y_pred.tolist()

    print(f"\n{name}: acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f} auc={auc:.3f}")
    print("Confusion matrix:\n", cm)
    joblib.dump(model, f"{MODEL_DIR}/{name.replace(' ', '_').lower()}.joblib")

joblib.dump(scaler, f"{MODEL_DIR}/scaler.joblib")
joblib.dump(FEATURE_COLS, f"{MODEL_DIR}/feature_cols.joblib")

best_model_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\nBest model by ROC-AUC: {best_model_name}")

# ---- Baseline vs technical-features ablation: naive "yesterday's direction persists" baseline ----
naive_pred = (X_test["return_1d"] > 0).astype(int)
naive_acc = accuracy_score(y_test, naive_pred)
print(f"Naive baseline (yesterday's direction persists) accuracy: {naive_acc:.3f}")

# save test set actuals + best model predictions for dashboard / explainability
export_df = model_df.iloc[split_idx:][["Adj_Close", "target_up_down"]].copy()
export_df["predicted"] = predictions[best_model_name]
export_df = export_df.reset_index()
export_df["Date"] = export_df["Date"].dt.strftime("%Y-%m-%d")
export_df.to_csv(f"{PROC_DIR}/test_predictions.csv", index=False)

with open(f"{PROC_DIR}/model_results.json", "w") as f:
    json.dump({
        "results": results,
        "roc_curves": roc_data,
        "best_model": best_model_name,
        "naive_baseline_accuracy": naive_acc,
        "train_range": [str(train_dates[0]), str(train_dates[1])],
        "test_range": [str(test_dates[0]), str(test_dates[1])],
        "n_train": len(X_train), "n_test": len(X_test),
        "feature_cols": FEATURE_COLS,
    }, f, indent=2, default=str)

print("\nSaved models, model_results.json, test_predictions.csv")
