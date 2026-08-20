"""
AlphaVision - Stage 4: Feature Engineering
Builds technical indicators + earnings/analyst-derived features + next-day direction target.
"""
import pandas as pd
import numpy as np
import os

PROC_DIR = "/home/claude/alphavision/processed"

price = pd.read_csv(f"{PROC_DIR}/master_price.csv", parse_dates=["Date"]).set_index("Date")
earn = pd.read_csv(f"{PROC_DIR}/clean_earnings.csv", parse_dates=["Earnings_Date"])
grades = pd.read_csv(f"{PROC_DIR}/clean_grades.csv", parse_dates=["GradeDate"])

df = price.copy()
close = df["Adj_Close"]

# ---------- RETURNS ----------
df["return_1d"] = close.pct_change()
df["return_5d"] = close.pct_change(5)
df["return_20d"] = close.pct_change(20)
df["log_return_1d"] = np.log(close / close.shift(1))

# ---------- MOVING AVERAGES ----------
df["sma_20"] = close.rolling(20).mean()
df["sma_50"] = close.rolling(50).mean()
df["sma_200"] = close.rolling(200).mean()
df["ema_12"] = close.ewm(span=12, adjust=False).mean()
df["ema_26"] = close.ewm(span=26, adjust=False).mean()

df["dist_from_sma20"] = (close - df["sma_20"]) / df["sma_20"]
df["dist_from_sma50"] = (close - df["sma_50"]) / df["sma_50"]
df["dist_from_sma200"] = (close - df["sma_200"]) / df["sma_200"]

# ---------- MACD ----------
df["macd"] = df["ema_12"] - df["ema_26"]
df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
df["macd_hist"] = df["macd"] - df["macd_signal"]

# ---------- RSI (14) ----------
delta = close.diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
df["rsi_14"] = 100 - (100 / (1 + rs))

# ---------- MOMENTUM ----------
df["momentum_10"] = close - close.shift(10)

# ---------- VOLATILITY ----------
df["volatility_20"] = df["return_1d"].rolling(20).std()
df["volatility_50"] = df["return_1d"].rolling(50).std()

# ---------- VOLUME FEATURES ----------
df["volume_change"] = df["Volume"].pct_change()
df["volume_sma_20"] = df["Volume"].rolling(20).mean()
df["volume_ratio"] = df["Volume"] / df["volume_sma_20"]

# ---------- HIGH-LOW RANGE ----------
df["hl_range"] = (df["High"] - df["Low"]) / close
df["oc_range"] = (df["Close"] - df["Open"]) / df["Open"]

# ---------- BOLLINGER BANDS ----------
bb_mid = df["sma_20"]
bb_std = close.rolling(20).std()
df["bb_upper"] = bb_mid + 2 * bb_std
df["bb_lower"] = bb_mid - 2 * bb_std
df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mid
df["bb_pct"] = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

# ---------- DRAWDOWN ----------
running_max = close.cummax()
df["drawdown"] = (close - running_max) / running_max

# ================= EARNINGS-DERIVED FEATURES =================
df = df.reset_index()
earn_dates = earn["Earnings_Date"].sort_values().values

def days_since_last_earnings(d, dates):
    past = dates[dates <= d]
    if len(past) == 0:
        return np.nan
    return (d - past[-1]).astype('timedelta64[D]') / np.timedelta64(1, 'D')

def days_to_next_earnings(d, dates):
    fut = dates[dates > d]
    if len(fut) == 0:
        return np.nan
    return (fut[0] - d).astype('timedelta64[D]') / np.timedelta64(1, 'D')

def last_surprise(d, earn_df):
    past = earn_df[earn_df["Earnings_Date"] <= d]
    if len(past) == 0:
        return np.nan
    return past.iloc[-1]["Surprise"]

dates_arr = df["Date"].values
df["days_since_earnings"] = [days_since_last_earnings(d, earn_dates) for d in dates_arr]
df["days_to_earnings"] = [days_to_next_earnings(d, earn_dates) for d in dates_arr]
df["last_earnings_surprise"] = [last_surprise(pd.Timestamp(d), earn) for d in dates_arr]
df["is_earnings_week"] = ((df["days_since_earnings"] <= 3) | (df["days_to_earnings"] <= 3)).astype(int)

# ================= ANALYST ACTION FEATURES =================
grades_sorted = grades.sort_values("GradeDate")

def rolling_analyst_counts(d, window_days=30):
    window_start = d - pd.Timedelta(days=window_days)
    mask = (grades_sorted["GradeDate"] > window_start) & (grades_sorted["GradeDate"] <= d)
    sub = grades_sorted[mask]
    ups = (sub["Action"] == "up").sum()
    downs = (sub["Action"] == "down").sum()
    inits = (sub["Action"] == "init").sum()
    return ups, downs, inits

# vectorized-ish via merge_asof for efficiency instead of per-row loop for large data
grades_sorted["is_up"] = (grades_sorted["Action"] == "up").astype(int)
grades_sorted["is_down"] = (grades_sorted["Action"] == "down").astype(int)
grades_sorted["is_init"] = (grades_sorted["Action"] == "init").astype(int)
grades_sorted["cum_up"] = grades_sorted["is_up"].cumsum()
grades_sorted["cum_down"] = grades_sorted["is_down"].cumsum()
grades_sorted["cum_init"] = grades_sorted["is_init"].cumsum()

df_sorted = df.sort_values("Date")
merged = pd.merge_asof(df_sorted, grades_sorted[["GradeDate", "cum_up", "cum_down", "cum_init", "currentPriceTarget"]],
                        left_on="Date", right_on="GradeDate", direction="backward")

# 30-day trailing net analyst sentiment: cum at t minus cum at (t-30d)
grades_30ago = grades_sorted[["GradeDate", "cum_up", "cum_down"]].rename(
    columns={"cum_up": "cum_up_30ago", "cum_down": "cum_down_30ago"}
)
merged_30 = pd.merge_asof(
    df_sorted.assign(Date_minus_30=df_sorted["Date"] - pd.Timedelta(days=30)),
    grades_30ago,
    left_on="Date_minus_30", right_on="GradeDate", direction="backward",
)

merged["cum_up_30ago"] = merged_30["cum_up_30ago"].values
merged["cum_down_30ago"] = merged_30["cum_down_30ago"].values
merged["upgrades_30d"] = (merged["cum_up"] - merged["cum_up_30ago"]).fillna(0)
merged["downgrades_30d"] = (merged["cum_down"] - merged["cum_down_30ago"]).fillna(0)
merged["net_analyst_sentiment_30d"] = merged["upgrades_30d"] - merged["downgrades_30d"]
merged["latest_price_target"] = merged["currentPriceTarget"]
merged["price_target_gap_pct"] = (merged["latest_price_target"] - merged["Adj_Close"]) / merged["Adj_Close"]

df = merged.drop(columns=["GradeDate", "cum_up", "cum_down", "cum_init", "currentPriceTarget",
                           "cum_up_30ago", "cum_down_30ago"])

# ================= TARGET =================
df["next_close"] = df["Adj_Close"].shift(-1)
df["target_up_down"] = (df["next_close"] > df["Adj_Close"]).astype(int)

df = df.set_index("Date")
df.to_csv(f"{PROC_DIR}/features_full.csv")

# ML-ready subset: drop rows without enough history (need 200 for SMA200) and last row (no target)
ml_df = df.dropna(subset=["sma_200", "rsi_14", "macd", "volatility_50", "target_up_down"]).copy()
ml_df = ml_df.iloc[:-0] if len(df) == 0 else ml_df  # no-op guard
ml_df = ml_df[ml_df.index < df.index.max()]  # drop last row where target might be NaN due to shift
ml_df.to_csv(f"{PROC_DIR}/features_ml_ready.csv")

print(f"Full feature set shape: {df.shape}")
print(f"ML-ready shape (post NaN-drop for warmup): {ml_df.shape}")
print(f"ML-ready date range: {ml_df.index.min().date()} -> {ml_df.index.max().date()}")
print(f"Target balance: {ml_df['target_up_down'].mean():.3f} up-days")
print("\nColumns:", list(df.columns))
