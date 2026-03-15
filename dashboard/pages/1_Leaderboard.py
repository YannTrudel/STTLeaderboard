"""Leaderboard page — main ranking table with charts."""

import streamlit as st

st.set_page_config(page_title="Leaderboard", layout="wide")
st.title("Leaderboard")

from dashboard.components.charts import plot_metric_bars
from dashboard.components.filters import dataset_filter, metric_selector, provider_filter
from stt_leaderboard.datasets import list_datasets
from stt_leaderboard.storage import load_leaderboard

# Sidebar filters
datasets = list_datasets()
selected_dataset = dataset_filter(datasets)
selected_metric = metric_selector()

# Load data
df = load_leaderboard(dataset=selected_dataset)

if df.empty:
    st.info("No benchmark results yet. Run a benchmark first.")
    st.stop()

# Provider filter
providers = df["provider"].unique().tolist()
selected_providers = provider_filter(providers)
df = df[df["provider"].isin(selected_providers)]

if df.empty:
    st.warning("No results match the selected filters.")
    st.stop()

# Ranking table
st.subheader("Rankings")
display_cols = ["provider", "model", "dataset", "avg_wer", "avg_cer", "avg_latency", "avg_rtf", "cost_per_minute"]
display_df = df[display_cols].sort_values(selected_metric)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "avg_wer": st.column_config.NumberColumn("WER", format="%.4f"),
        "avg_cer": st.column_config.NumberColumn("CER", format="%.4f"),
        "avg_latency": st.column_config.NumberColumn("Latency (s)", format="%.2f"),
        "avg_rtf": st.column_config.NumberColumn("RTF", format="%.3f"),
        "cost_per_minute": st.column_config.NumberColumn("Cost ($/min)", format="%.4f"),
    },
)

# Bar chart
st.divider()
st.subheader("Comparison Chart")
fig = plot_metric_bars(df, selected_metric)
st.plotly_chart(fig, use_container_width=True)
