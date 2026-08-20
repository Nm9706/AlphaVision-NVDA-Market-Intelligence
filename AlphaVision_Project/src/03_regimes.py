"""
AlphaVision - Stage 5: Market Regime Detection (K-Means)
Clusters daily market behavior into regimes, then interprets each cluster
based on its actual statistical characteristics (not assumed beforehand).
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import json

PROC_DIR = "/home/claude/alphavision/processed"

df = pd.read_csv(f"{PROC_DIR}/features_full.csv", parse_dates=["Date"]).set_index("Date")

regime_features = ["return_20d", "volatility_20", "momentum_10", "volume_ratio", "rsi_14"]
regime_df = df.dropna(subset=regime_features).copy()

X = regime_df[regime_features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

N_CLUSTERS = 4
km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
regime_df["cluster"] = km.fit_predict(X_scaled)

# ---- Characterize each cluster ----
summary = regime_df.groupby("cluster").agg(
    avg_return_20d=("return_20d", "mean"),
    avg_volatility=("volatility_20", "mean"),
    avg_momentum=("momentum_10", "mean"),
    avg_volume_ratio=("volume_ratio", "mean"),
    avg_rsi=("rsi_14", "mean"),
    count=("cluster", "size"),
)
summary["pct_of_days"] = (summary["count"] / summary["count"].sum() * 100).round(1)

print("Cluster characteristics:\n", summary)

# ---- Assign human-readable regime names based on actual cluster stats ----
med_return = summary["avg_return_20d"].median()
med_vol = summary["avg_volatility"].median()

def name_regime(row):
    high_return = row["avg_return_20d"] > med_return
    high_vol = row["avg_volatility"] > med_vol
    if high_return and not high_vol:
        return "Strong Bullish"
    elif high_return and high_vol:
        return "High-Volatility Growth"
    elif not high_return and high_vol:
        return "Bearish / High Risk"
    else:
        return "Sideways / Stable"

summary["regime_name"] = summary.apply(name_regime, axis=1)

# handle potential name collisions (if two clusters map to same label) by adding volatility rank
if summary["regime_name"].duplicated().any():
    summary = summary.sort_values("avg_volatility")
    labels_used = {}
    new_names = []
    for name in summary["regime_name"]:
        if name in labels_used:
            labels_used[name] += 1
            new_names.append(f"{name} ({labels_used[name]})")
        else:
            labels_used[name] = 1
            new_names.append(name)
    summary["regime_name"] = new_names

cluster_to_name = summary["regime_name"].to_dict()
regime_df["regime"] = regime_df["cluster"].map(cluster_to_name)

# ---- Regime duration & transition stats ----
regime_df["regime_change"] = (regime_df["regime"] != regime_df["regime"].shift(1)).astype(int)
regime_df["regime_run_id"] = regime_df["regime_change"].cumsum()
run_lengths = regime_df.groupby("regime_run_id").agg(
    regime=("regime", "first"),
    start=("regime", lambda x: x.index[0]),
    length=("regime", "size"),
)
avg_duration = run_lengths.groupby("regime")["length"].mean().round(1)
n_transitions = int(regime_df["regime_change"].sum())

print("\nAverage regime duration (trading days):\n", avg_duration)
print(f"\nTotal regime transitions: {n_transitions}")
print(f"\nCurrent regime (latest date {regime_df.index.max().date()}): {regime_df['regime'].iloc[-1]}")

# ---- Save ----
out = regime_df[["regime", "cluster"]].copy()
out.to_csv(f"{PROC_DIR}/regimes.csv")

summary_export = summary.reset_index().to_dict(orient="records")
with open(f"{PROC_DIR}/regime_summary.json", "w") as f:
    json.dump({
        "clusters": summary_export,
        "avg_duration_days": avg_duration.to_dict(),
        "total_transitions": n_transitions,
        "current_regime": regime_df["regime"].iloc[-1],
    }, f, indent=2, default=str)

print("\nSaved regimes.csv and regime_summary.json")
