"""Compare page — side-by-side provider comparison."""

import streamlit as st

st.set_page_config(page_title="Compare Providers", layout="wide")
st.title("Compare Providers")

import numpy as np

from dashboard.components.charts import plot_cost_comparison, plot_radar, plot_scatter_wer_latency
from stt_leaderboard.storage import load_leaderboard, load_run_samples

df = load_leaderboard()

if df.empty or len(df) < 2:
    st.info("Need at least 2 benchmark runs to compare. Run more benchmarks first.")
    st.stop()

providers = df["provider"].unique().tolist()

col1, col2 = st.columns(2)
provider_a = col1.selectbox("Provider A", providers, index=0)
provider_b = col2.selectbox("Provider B", providers, index=min(1, len(providers) - 1))

if provider_a == provider_b:
    st.warning("Select two different providers to compare.")
    st.stop()

# Get the best run for each provider
run_a = df[df["provider"] == provider_a].iloc[0]
run_b = df[df["provider"] == provider_b].iloc[0]

# Metrics comparison table
st.subheader("Metrics Comparison")
metrics_table = {
    "Metric": ["WER", "CER", "Latency (s)", "RTF", "Cost ($/min)"],
    provider_a: [run_a["avg_wer"], run_a["avg_cer"], run_a["avg_latency"], run_a["avg_rtf"], run_a["cost_per_minute"]],
    provider_b: [run_b["avg_wer"], run_b["avg_cer"], run_b["avg_latency"], run_b["avg_rtf"], run_b["cost_per_minute"]],
}
st.table(metrics_table)

# Radar chart (normalize metrics to 0-1 for fair comparison)
st.subheader("Normalized Comparison")
metric_keys = ["avg_wer", "avg_cer", "avg_latency", "avg_rtf", "cost_per_minute"]
metric_labels = ["WER", "CER", "Latency", "RTF", "Cost"]

values_a = []
values_b = []
valid_labels = []

for key, label in zip(metric_keys, metric_labels):
    va, vb = run_a[key], run_b[key]
    if va is not None and vb is not None and not (np.isnan(va) and np.isnan(vb)):
        max_val = max(abs(va), abs(vb), 1e-9)
        values_a.append(va / max_val)
        values_b.append(vb / max_val)
        valid_labels.append(label)

if valid_labels:
    metrics_data = {label: [va, vb] for label, va, vb in zip(valid_labels, values_a, values_b)}
    fig = plot_radar([provider_a, provider_b], metrics_data)
    st.plotly_chart(fig, use_container_width=True)

# Cost comparison
st.subheader("Cost Comparison")
fig = plot_cost_comparison(df[df["provider"].isin([provider_a, provider_b])])
st.plotly_chart(fig, use_container_width=True)
