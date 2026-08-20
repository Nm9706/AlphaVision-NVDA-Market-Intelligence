"""
AlphaVision - Stage 3: Exploratory Data Analysis
Computes summary statistics used to drive dashboard EDA charts
(price history, returns, volatility, drawdown, yearly performance, correlation).
"""
import pandas as pd
import numpy as np
import json

PROC_DIR = "/home/claude/alphavision/processed"

df = pd.read_csv(f"{PROC_DIR}/features_full.csv", parse_dates=["Date"]).set_index("Date")

# ---- Yearly performance ----
yearly = df["Adj_Close"].resample("YE").agg(["first", "last"])
yearly["return_pct"] = (yearly["last"] / yearly["first"] - 1) * 100
yearly = yearly.reset_index()
yearly["year"] = yearly["Date"].dt.year

# ---- Return distribution stats ----
returns = df["return_1d"].dropna()
return_stats = {
    "mean": float(returns.mean()), "std": float(returns.std()),
    "skew": float(returns.skew()), "kurtosis": float(returns.kurtosis()),
    "min": float(returns.min()), "max": float(returns.max()),
    "pct_positive_days": float((returns > 0).mean() * 100),
}

# histogram bins for distribution chart
hist, bin_edges = np.histogram(returns.clip(-0.15, 0.15), bins=40)

# ---- Max drawdown ----
max_dd = float(df["drawdown"].min())
max_dd_date = str(df["drawdown"].idxmin().date())

# ---- Rolling volatility series (monthly-sampled for chart size) ----
vol_series = df["volatility_20"].dropna().resample("W").mean().reset_index()
vol_series["Date"] = vol_series["Date"].dt.strftime("%Y-%m-%d")

# ---- Price series (weekly-sampled for chart size on long history) ----
price_series = df["Adj_Close"].resample("W").last().reset_index()
price_series["Date"] = price_series["Date"].dt.strftime("%Y-%m-%d")

# ---- Volume series (weekly avg) ----
volume_series = df["Volume"].resample("W").mean().reset_index()
volume_series["Date"] = volume_series["Date"].dt.strftime("%Y-%m-%d")

# ---- Drawdown series (weekly) ----
dd_series = df["drawdown"].resample("W").min().reset_index()
dd_series["Date"] = dd_series["Date"].dt.strftime("%Y-%m-%d")

# ---- Correlation heatmap (subset of key features) ----
corr_cols = ["return_1d", "volume_ratio", "volatility_20", "rsi_14", "macd_hist",
             "momentum_10", "net_analyst_sentiment_30d", "bb_width"]
corr = df[corr_cols].corr().round(3)

eda_summary = {
    "yearly_performance": yearly[["year", "return_pct"]].dropna().to_dict(orient="records"),
    "return_stats": return_stats,
    "return_histogram": {"counts": hist.tolist(), "bin_edges": bin_edges.tolist()},
    "max_drawdown_pct": max_dd * 100,
    "max_drawdown_date": max_dd_date,
    "volatility_series": vol_series.rename(columns={"volatility_20": "value"}).to_dict(orient="records"),
    "price_series": price_series.rename(columns={"Adj_Close": "value"}).to_dict(orient="records"),
    "volume_series": volume_series.rename(columns={"Volume": "value"}).to_dict(orient="records"),
    "drawdown_series": dd_series.rename(columns={"drawdown": "value"}).to_dict(orient="records"),
    "correlation_matrix": {"columns": corr_cols, "values": corr.values.tolist()},
}

with open(f"{PROC_DIR}/eda_summary.json", "w") as f:
    json.dump(eda_summary, f, indent=2, default=str)

print("Yearly performance (last 8 years):")
print(yearly[["year", "return_pct"]].dropna().tail(8))
print(f"\nReturn stats: {return_stats}")
print(f"Max drawdown: {max_dd*100:.1f}% on {max_dd_date}")
print("\nSaved eda_summary.json")
