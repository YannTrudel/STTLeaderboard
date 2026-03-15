"""Reusable sidebar filter widgets for the STT Leaderboard dashboard."""

import streamlit as st


def dataset_filter(datasets: list[str]) -> str | None:
    """Dataset selector in the sidebar."""
    if not datasets:
        return None
    options = ["All"] + datasets
    selection = st.sidebar.selectbox("Dataset", options)
    return None if selection == "All" else selection


def provider_filter(providers: list[str]) -> list[str]:
    """Provider multi-select in the sidebar."""
    return st.sidebar.multiselect(
        "Providers",
        options=providers,
        default=providers,
    )


def metric_selector(default: str = "avg_wer") -> str:
    """Metric selector for sorting/display."""
    metrics = {
        "avg_wer": "WER (Word Error Rate)",
        "avg_cer": "CER (Character Error Rate)",
        "avg_latency": "Latency (seconds)",
        "avg_rtf": "Real-Time Factor",
        "cost_per_minute": "Cost (USD/min)",
    }
    selected = st.sidebar.selectbox(
        "Sort by metric",
        options=list(metrics.keys()),
        format_func=lambda x: metrics[x],
        index=list(metrics.keys()).index(default),
    )
    return selected
