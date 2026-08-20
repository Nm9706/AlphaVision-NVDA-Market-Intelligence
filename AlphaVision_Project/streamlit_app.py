"""
AlphaVision — NVIDIA Quantitative Market Intelligence Dashboard (Streamlit)
Run locally with:
    pip install streamlit pandas numpy plotly scikit-learn joblib
    streamlit run streamlit_app.py

Expects the /processed and /models folders (produced by the pipeline scripts
in /src) to sit alongside this file, OR set the paths below.
"""
import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="AlphaVision — NVIDIA", layout="wide", page_icon="📈")

BASE = Path(__file__).parent
PROC = BASE / "processed"

@st.cache_data
def load_json(name):
    with open(PROC / name) as f:
        return json.load(f)

@st.cache_data
def load_csv(name, **kwargs):
    return pd.read_csv(PROC / name, **kwargs)

# ---------- Load all data ----------
eda = load_json("eda_summary.json")
regimes = load_json("regime_summary.json")
model_results = load_json("model_results.json")
explanation = load_json("latest_explanation.json")
feats = load_csv("features_full.csv", parse_dates=["Date"]).set_index("Date")
regime_df = load_csv("regimes.csv", parse_dates=["Date"]).set_index("Date")
anomalies = load_csv("anomalies.csv")
anomaly_series = load_csv("anomaly_series.csv", parse_dates=["Date"])
feat_imp = load_csv("feature_importance.csv")
perm_imp = load_csv("permutation_importance.csv")
test_preds = load_csv("test_predictions.csv", parse_dates=["Date"])

REGIME_COLORS = {
    "Strong Bullish": "#4ADE9E",
    "Bearish / High Risk": "#F2665B",
    "Sideways / Stable": "#6EA8FE",
    "High-Volatility Growth": "#F2C14E",
}
def regime_color(name):
    for k, v in REGIME_COLORS.items():
        if k.split(" ")[0] in str(name):
            return v
    return "#B79CFF"

# ---------- Sidebar / Status ----------
latest = feats.iloc[-1]
st.title("📈 AlphaVision — NVIDIA Quantitative Market Intelligence")
st.caption("End-to-end analysis of NVDA's full trading history: regimes, anomalies, next-day direction modeling, and explainability.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Latest Price", f"${latest['Adj_Close']:.2f}")
c2.metric("Daily Return", f"{latest['return_1d']*100:+.2f}%")
c3.metric("Current Regime", regime_df['regime'].iloc[-1])
c4.metric("20d Volatility", f"{latest['volatility_20']*100:.2f}%")
c5.metric("RSI(14)", f"{latest['rsi_14']:.1f}")

tabs = st.tabs(["Overview", "Historical Analysis", "Technical Analysis", "Market Regime", "Anomaly Detection", "ML Prediction"])

# ================= OVERVIEW =================
with tabs[0]:
    price_series = pd.DataFrame(eda["price_series"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=price_series["Date"], y=price_series["value"], mode="lines",
                              line=dict(color="#4ADE9E", width=1.5), fill="tozeroy",
                              fillcolor="rgba(74,222,158,0.08)"))
    fig.update_yaxes(type="log", title="Price ($)")
    fig.update_layout(title="Full Price History (log scale)", height=420, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Trend Signal")
        st.write(f"SMA 20: **${latest['sma_20']:.2f}**")
        st.write(f"SMA 50: **${latest['sma_50']:.2f}**")
        st.write(f"SMA 200: **${latest['sma_200']:.2f}**")
        trend = "Uptrend" if latest["Adj_Close"] > latest["sma_50"] else "Downtrend"
        st.write(f"Trend: **{trend}**")
    with col2:
        st.subheader("Latest Model Read")
        st.write(f"Prediction: **{explanation['prediction']}** ({explanation['probability_up']*100:.1f}% prob. up)")
        st.write(f"Model: {explanation['model_used']}")
        st.info("See ML Prediction tab for full accuracy context.")

# ================= HISTORICAL / EDA =================
with tabs[1]:
    yp = pd.DataFrame(eda["yearly_performance"])
    fig = px.bar(yp, x="year", y="return_pct", title="Yearly Performance (%)",
                 color=yp["return_pct"] >= 0, color_discrete_map={True: "#4ADE9E", False: "#F2665B"})
    fig.update_layout(template="plotly_dark", showlegend=False, height=350)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        vs = pd.DataFrame(eda["volume_series"])
        fig = px.bar(vs, x="Date", y="value", title="Weekly Avg Volume")
        fig.update_layout(template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        dd = pd.DataFrame(eda["drawdown_series"])
        fig = px.area(dd, x="Date", y=dd["value"]*100, title="Drawdown from All-Time High (%)")
        fig.update_traces(line_color="#F2665B")
        fig.update_layout(template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        hist = eda["return_histogram"]
        edges = hist["bin_edges"]
        centers = [(edges[i]+edges[i+1])/2*100 for i in range(len(edges)-1)]
        fig = go.Figure(go.Bar(x=centers, y=hist["counts"], marker_color="#B79CFF"))
        fig.update_layout(title="Daily Return Distribution", template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)
        rs = eda["return_stats"]
        st.caption(f"Mean {rs['mean']*100:.3f}% · Std {rs['std']*100:.2f}% · Skew {rs['skew']:.2f} · Kurtosis {rs['kurtosis']:.1f} · % Up days {rs['pct_positive_days']:.1f}%")
    with col2:
        vol = pd.DataFrame(eda["volatility_series"])
        fig = px.line(vol, x="Date", y="value", title="Rolling 20d Volatility (weekly avg)")
        fig.update_traces(line_color="#F2C14E")
        fig.update_layout(template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Correlation Heatmap")
    corr = eda["correlation_matrix"]
    fig = px.imshow(corr["values"], x=corr["columns"], y=corr["columns"], color_continuous_scale="RdYlGn",
                     zmin=-1, zmax=1, text_auto=".2f")
    fig.update_layout(template="plotly_dark", height=450)
    st.plotly_chart(fig, use_container_width=True)

# ================= TECHNICAL =================
with tabs[2]:
    cutoff = feats.index.max() - pd.Timedelta(days=730)
    tech = feats[feats.index >= cutoff]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tech.index, y=tech["Adj_Close"], name="Price", line=dict(color="#E8EAED", width=1.5)))
    fig.add_trace(go.Scatter(x=tech.index, y=tech["sma_20"], name="SMA 20", line=dict(color="#4ADE9E", width=1)))
    fig.add_trace(go.Scatter(x=tech.index, y=tech["sma_50"], name="SMA 50", line=dict(color="#6EA8FE", width=1)))
    fig.add_trace(go.Scatter(x=tech.index, y=tech["bb_upper"], name="BB Upper", line=dict(color="#5C6473", width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=tech.index, y=tech["bb_lower"], name="BB Lower", line=dict(color="#5C6473", width=1, dash="dot")))
    fig.update_layout(title="Price with Moving Averages & Bollinger Bands (last ~2yrs)", template="plotly_dark", height=450)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(tech, x=tech.index, y="rsi_14", title="RSI (14)")
        fig.update_traces(line_color="#B79CFF")
        fig.add_hline(y=70, line_dash="dot", line_color="#F2665B")
        fig.add_hline(y=30, line_dash="dot", line_color="#4ADE9E")
        fig.update_layout(template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tech.index, y=tech["macd"], name="MACD", line=dict(color="#4ADE9E")))
        fig.add_trace(go.Scatter(x=tech.index, y=tech["macd_signal"], name="Signal", line=dict(color="#F2665B")))
        fig.update_layout(title="MACD", template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)

# ================= REGIME =================
with tabs[3]:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Current Regime")
        st.markdown(f"### :large_green_circle: {regime_df['regime'].iloc[-1]}")
    with col2:
        st.subheader("Regime Transitions")
        st.metric("Total regime changes (full history)", regimes["total_transitions"])

    st.subheader("Regime Timeline")
    rt = regime_df.reset_index()
    fig = px.scatter(rt, x="Date", y=[1]*len(rt), color="regime",
                      color_discrete_map={k: regime_color(k) for k in rt["regime"].unique()})
    fig.update_traces(marker=dict(size=4, symbol="square"))
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_dark", height=150, showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Regime Characteristics")
    clusters_df = pd.DataFrame(regimes["clusters"]).sort_values("pct_of_days", ascending=False)
    clusters_df["avg_duration"] = clusters_df["regime_name"].map(regimes["avg_duration_days"])
    st.dataframe(clusters_df[["regime_name", "pct_of_days", "avg_return_20d", "avg_volatility", "avg_rsi", "avg_duration"]],
                 use_container_width=True, hide_index=True)

# ================= ANOMALY =================
with tabs[4]:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=anomaly_series["Date"], y=anomaly_series["Adj_Close"], mode="lines",
                              line=dict(color="#5C6473", width=1), name="Price"))
    anom_pts = anomaly_series[anomaly_series["anomaly_flag"] == -1]
    fig.add_trace(go.Scatter(x=anom_pts["Date"], y=anom_pts["Adj_Close"], mode="markers",
                              marker=dict(color="#F2665B", size=7), name="Anomaly"))
    fig.update_yaxes(type="log")
    fig.update_layout(title="Anomalies on Price Timeline", template="plotly_dark", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top Anomalous Trading Days")
    st.dataframe(anomalies.head(20), use_container_width=True, hide_index=True)

# ================= ML PREDICTION =================
with tabs[5]:
    mr = model_results
    st.caption(f"Train: {mr['train_range'][0]} → {mr['train_range'][1]} ({mr['n_train']} days) · "
               f"Test: {mr['test_range'][0]} → {mr['test_range'][1]} ({mr['n_test']} days) · "
               f"Naive baseline accuracy: {mr['naive_baseline_accuracy']*100:.1f}%")

    for name, res in mr["results"].items():
        best_tag = " ⭐ BEST" if name == mr["best_model"] else ""
        st.write(f"**{name}{best_tag}** — Acc {res['accuracy']*100:.1f}% · Prec {res['precision']*100:.1f}% · "
                 f"Rec {res['recall']*100:.1f}% · F1 {res['f1']*100:.1f}% · AUC {res['roc_auc']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        for name, d in mr["roc_curves"].items():
            fig.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines", name=name))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
        fig.update_layout(title="ROC Curves", template="plotly_dark", height=380,
                           xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        correct = test_preds[test_preds["predicted"] == test_preds["target_up_down"]]
        wrong = test_preds[test_preds["predicted"] != test_preds["target_up_down"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test_preds["Date"], y=test_preds["Adj_Close"], mode="lines",
                                  line=dict(color="#5C6473", width=1), name="Price"))
        fig.add_trace(go.Scatter(x=correct["Date"], y=correct["Adj_Close"], mode="markers",
                                  marker=dict(color="#4ADE9E", size=4), name="Correct call"))
        fig.add_trace(go.Scatter(x=wrong["Date"], y=wrong["Adj_Close"], mode="markers",
                                  marker=dict(color="#F2665B", size=4), name="Wrong call"))
        fig.update_layout(title="Test-Period Predictions vs Actual", template="plotly_dark", height=380)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Built-in Feature Importance")
        fig = px.bar(feat_imp.head(12), x="importance", y="feature", orientation="h", color_discrete_sequence=["#4ADE9E"])
        fig.update_layout(template="plotly_dark", height=400, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Permutation Importance (ROC-AUC drop)")
        fig = px.bar(perm_imp.head(12), x="importance", y="feature", orientation="h", color_discrete_sequence=["#6EA8FE"])
        fig.update_layout(template="plotly_dark", height=400, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latest Prediction Explained")
    st.write(f"**{explanation['prediction']}** — {explanation['probability_up']*100:.1f}% probability, "
             f"{explanation['model_used']}, {explanation['date']}")
    for f in explanation["top_factors"]:
        st.write(f"- **{f['feature']}**: {f['direction']} (importance {f['importance']:.3f})")

    st.warning(
        "**Honest read:** next-day direction accuracy across all models (~50-52%) is statistically "
        "indistinguishable from the naive baseline and a coin flip (ROC-AUC ≈ 0.50-0.52). This matches "
        "established finance research — daily stock direction is close to a random walk. AlphaVision's "
        "analytical value is in the regime detection, anomaly detection, and explainability, not an "
        "inflated accuracy claim."
    )
