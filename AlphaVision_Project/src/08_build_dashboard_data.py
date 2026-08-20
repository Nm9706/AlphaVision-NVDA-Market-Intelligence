"""
AlphaVision - Assembles all pipeline outputs into one dashboard_data.json
consumed by the HTML dashboard (and mirrored by the Streamlit app).
"""
import pandas as pd
import json

PROC_DIR = "/home/claude/alphavision/processed"

with open(f"{PROC_DIR}/eda_summary.json") as f:
    eda = json.load(f)
with open(f"{PROC_DIR}/regime_summary.json") as f:
    regimes = json.load(f)
with open(f"{PROC_DIR}/model_results.json") as f:
    model_results = json.load(f)
with open(f"{PROC_DIR}/latest_explanation.json") as f:
    explanation = json.load(f)

feat_imp = pd.read_csv(f"{PROC_DIR}/feature_importance.csv").head(12).to_dict(orient="records")
perm_imp = pd.read_csv(f"{PROC_DIR}/permutation_importance.csv").head(12).to_dict(orient="records")
anomalies = pd.read_csv(f"{PROC_DIR}/anomalies.csv").to_dict(orient="records")
anomaly_series = pd.read_csv(f"{PROC_DIR}/anomaly_series.csv").to_dict(orient="records")

# Regime timeline (weekly-sampled for dashboard chart size)
regime_df = pd.read_csv(f"{PROC_DIR}/regimes.csv", parse_dates=["Date"]).set_index("Date")
regime_weekly = regime_df["regime"].resample("W").agg(lambda x: x.mode()[0] if len(x) else None).reset_index()
regime_weekly["Date"] = regime_weekly["Date"].dt.strftime("%Y-%m-%d")
regime_timeline = regime_weekly.rename(columns={"regime": "value"}).to_dict(orient="records")

# Latest snapshot (Home / Overview)
feats = pd.read_csv(f"{PROC_DIR}/features_full.csv", parse_dates=["Date"]).set_index("Date")
latest = feats.iloc[-1]
prev = feats.iloc[-2]
overview = {
    "latest_date": str(feats.index[-1].date()),
    "latest_price": round(float(latest["Adj_Close"]), 2),
    "daily_return_pct": round(float(latest["return_1d"]) * 100, 2) if pd.notna(latest["return_1d"]) else None,
    "current_regime": regime_df["regime"].iloc[-1],
    "current_volatility": round(float(latest["volatility_20"]) * 100, 2) if pd.notna(latest["volatility_20"]) else None,
    "current_rsi": round(float(latest["rsi_14"]), 1) if pd.notna(latest["rsi_14"]) else None,
    "sma_20": round(float(latest["sma_20"]), 2) if pd.notna(latest["sma_20"]) else None,
    "sma_50": round(float(latest["sma_50"]), 2) if pd.notna(latest["sma_50"]) else None,
    "sma_200": round(float(latest["sma_200"]), 2) if pd.notna(latest["sma_200"]) else None,
    "trend": "Uptrend" if latest["Adj_Close"] > latest["sma_50"] else "Downtrend",
}

# Technical analysis series (last 2 years, daily -> for zoomed technical chart)
cutoff = feats.index.max() - pd.Timedelta(days=730)
tech = feats[feats.index >= cutoff][["Adj_Close", "sma_20", "sma_50", "sma_200", "rsi_14",
                             "macd", "macd_signal", "bb_upper", "bb_lower"]].reset_index()
tech["Date"] = tech["Date"].dt.strftime("%Y-%m-%d")
technical_series = tech.to_dict(orient="records")

test_preds = pd.read_csv(f"{PROC_DIR}/test_predictions.csv").to_dict(orient="records")

dashboard_data = {
    "pred_series": test_preds,
    "overview": overview,
    "eda": eda,
    "technical_series": technical_series,
    "regimes": regimes,
    "regime_timeline": regime_timeline,
    "anomalies": anomalies,
    "anomaly_series": anomaly_series,
    "model_results": model_results,
    "feature_importance": feat_imp,
    "permutation_importance": perm_imp,
    "latest_explanation": explanation,
}

with open(f"{PROC_DIR}/dashboard_data.json", "w") as f:
    json.dump(dashboard_data, f, default=str)

import os
size_kb = os.path.getsize(f"{PROC_DIR}/dashboard_data.json") / 1024
print(f"dashboard_data.json built: {size_kb:.1f} KB")
