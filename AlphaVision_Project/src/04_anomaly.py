"""
AlphaVision - Stage 6: Anomaly Detection (Isolation Forest)
Flags trading days with unusual behavior vs historical norms.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import json

PROC_DIR = "/home/claude/alphavision/processed"

df = pd.read_csv(f"{PROC_DIR}/features_full.csv", parse_dates=["Date"]).set_index("Date")

anomaly_features = ["return_1d", "volume_ratio", "volatility_20", "momentum_10", "hl_range"]
adf = df.dropna(subset=anomaly_features).copy()

iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=42)
adf["anomaly_flag"] = iso.fit_predict(adf[anomaly_features])  # -1 = anomaly, 1 = normal
adf["anomaly_score"] = -iso.score_samples(adf[anomaly_features])  # higher = more anomalous

anomalies = adf[adf["anomaly_flag"] == -1].copy()
anomalies = anomalies.sort_values("anomaly_score", ascending=False)

print(f"Total trading days analyzed: {len(adf)}")
print(f"Anomalies detected: {len(anomalies)} ({len(anomalies)/len(adf)*100:.2f}%)")
print("\nTop 10 most anomalous days:")
print(anomalies[["return_1d", "Volume", "volatility_20", "anomaly_score"]].head(10))

out_cols = ["Adj_Close", "return_1d", "Volume", "volatility_20", "momentum_10", "hl_range", "anomaly_score"]
anomalies_export = anomalies[out_cols].reset_index()
anomalies_export["Date"] = anomalies_export["Date"].dt.strftime("%Y-%m-%d")
anomalies_export.to_csv(f"{PROC_DIR}/anomalies.csv", index=False)

# full series with flag for charting
full_flags = adf[["Adj_Close", "anomaly_flag", "anomaly_score"]].reset_index()
full_flags["Date"] = full_flags["Date"].dt.strftime("%Y-%m-%d")
full_flags.to_csv(f"{PROC_DIR}/anomaly_series.csv", index=False)

print("\nSaved anomalies.csv and anomaly_series.csv")
