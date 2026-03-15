"""Reusable Plotly chart builders for the STT Leaderboard dashboard."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_metric_bars(df: pd.DataFrame, metric: str, title: str = "") -> go.Figure:
    """Create a bar chart comparing providers on a single metric."""
    fig = px.bar(
        df.sort_values(metric),
        x="provider",
        y=metric,
        color="provider",
        title=title or f"Provider Comparison: {metric}",
        text_auto=".3f",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=metric)
    return fig


def plot_radar(providers: list[str], metrics_data: dict[str, list[float]]) -> go.Figure:
    """Create a radar chart comparing two providers across metrics.

    Args:
        providers: List of provider names.
        metrics_data: Dict mapping metric name to list of values (one per provider).
    """
    categories = list(metrics_data.keys())
    fig = go.Figure()

    for i, provider in enumerate(providers):
        values = [metrics_data[cat][i] for cat in categories]
        # Close the polygon
        values.append(values[0])
        cats = categories + [categories[0]]

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=cats,
            fill="toself",
            name=provider,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="Provider Comparison (normalized)",
    )
    return fig


def plot_scatter_wer_latency(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of WER vs latency per sample, colored by provider."""
    fig = px.scatter(
        df,
        x="latency",
        y="wer",
        color="provider" if "provider" in df.columns else None,
        hover_data=["audio_file"] if "audio_file" in df.columns else None,
        title="WER vs Latency",
        labels={"latency": "Latency (seconds)", "wer": "Word Error Rate"},
    )
    return fig


def plot_cost_comparison(df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing cost per minute across providers."""
    cost_df = df[df["cost_per_minute"].notna() & (df["cost_per_minute"] > 0)]
    if cost_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No cost data available", xref="paper", yref="paper",
                           x=0.5, y=0.5, showarrow=False)
        return fig

    fig = px.bar(
        cost_df.sort_values("cost_per_minute"),
        x="provider",
        y="cost_per_minute",
        color="provider",
        title="Cost per Minute (USD)",
        text_auto="$.4f",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="USD/min")
    return fig
