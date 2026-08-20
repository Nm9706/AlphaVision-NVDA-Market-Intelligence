"""
AlphaVision - Stage 1 & 2: Data Understanding + Data Cleaning
Builds a clean, chronologically-ordered master price dataset,
plus cleaned auxiliary event tables (earnings, upgrades/downgrades, splits, dividends).
"""
import pandas as pd
import numpy as np
import os

DATA_DIR = "/home/claude/alphavision/data"
OUT_DIR = "/home/claude/alphavision/processed"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------- PRICE DATA ----------
price = pd.read_csv(f"{DATA_DIR}/NVDA_price.csv", parse_dates=["Date"])

before = len(price)
price = price.drop_duplicates(subset="Date")
price = price.dropna(subset=["Open", "High", "Low", "Close", "Adj_Close", "Volume"])
price = price[(price[["Open", "High", "Low", "Close", "Adj_Close"]] > 0).all(axis=1)]
price = price[price["Volume"] >= 0]
price = price.sort_values("Date").reset_index(drop=True)
after = len(price)

# sanity: High >= Low, High >= Close, Low <= Close
bad_rows = price[(price["High"] < price["Low"])]
price = price.drop(bad_rows.index)

print(f"[Price] rows before clean: {before}, after clean: {len(price)} (removed {before-len(price)})")
print(f"[Price] date range: {price['Date'].min().date()} -> {price['Date'].max().date()}")

# ---------- SPLITS (for reference / event markers) ----------
splits = pd.read_csv(f"{DATA_DIR}/NVDA_splits.csv", parse_dates=["Date"])
splits["Date"] = splits["Date"].dt.tz_localize(None).dt.normalize()

# ---------- DIVIDENDS ----------
divs = pd.read_csv(f"{DATA_DIR}/NVDA_dividends.csv", parse_dates=["Date"])
divs["Date"] = divs["Date"].dt.tz_localize(None).dt.normalize()

# ---------- EARNINGS ----------
earn = pd.read_csv(f"{DATA_DIR}/NVDA_earnings_dates.csv", parse_dates=["Earnings_Date"])
earn["Earnings_Date"] = pd.to_datetime(earn["Earnings_Date"], utc=True).dt.tz_localize(None).dt.normalize()
earn = earn.dropna(subset=["Reported_EPS"])  # keep only actually-reported earnings for feature use
earn = earn.sort_values("Earnings_Date").reset_index(drop=True)
print(f"[Earnings] {len(earn)} reported earnings events, {earn['Earnings_Date'].min().date()} -> {earn['Earnings_Date'].max().date()}")

# ---------- UPGRADES / DOWNGRADES ----------
grades = pd.read_csv(f"{DATA_DIR}/NVDA_upgrades_downgrades.csv", parse_dates=["GradeDate"])
grades["GradeDate"] = pd.to_datetime(grades["GradeDate"]).dt.tz_localize(None).dt.normalize()
grades = grades.sort_values("GradeDate").reset_index(drop=True)
print(f"[Analyst actions] {len(grades)} events, {grades['GradeDate'].min().date()} -> {grades['GradeDate'].max().date()}")
print(grades['Action'].value_counts().to_dict())

# ---------- SAVE CLEAN MASTER TABLES ----------
price.to_csv(f"{OUT_DIR}/master_price.csv", index=False)
splits.to_csv(f"{OUT_DIR}/clean_splits.csv", index=False)
divs.to_csv(f"{OUT_DIR}/clean_dividends.csv", index=False)
earn.to_csv(f"{OUT_DIR}/clean_earnings.csv", index=False)
grades.to_csv(f"{OUT_DIR}/clean_grades.csv", index=False)

print("\nSaved cleaned tables to", OUT_DIR)
