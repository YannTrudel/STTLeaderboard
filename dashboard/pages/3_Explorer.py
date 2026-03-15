"""Explorer page — per-sample drill-down with audio player and diff."""

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Sample Explorer", layout="wide")
st.title("Sample Explorer")

from stt_leaderboard.storage import get_runs_list, load_run_samples

runs = get_runs_list()

if runs.empty:
    st.info("No benchmark runs available. Run a benchmark first.")
    st.stop()

# Run selector
run_options = {
    row["run_id"]: f"{row['provider']} / {row['model']} / {row['dataset']} ({row['started_at'][:19]})"
    for _, row in runs.iterrows()
}
selected_run = st.selectbox("Select a run", options=list(run_options.keys()), format_func=lambda x: run_options[x])

samples = load_run_samples(selected_run)

if samples.empty:
    st.warning("No samples found for this run.")
    st.stop()

st.subheader(f"Samples ({len(samples)} total)")

# Sample navigator
sample_idx = st.slider("Sample", 0, len(samples) - 1, 0)
sample = samples.iloc[sample_idx]

col1, col2, col3 = st.columns(3)
col1.metric("WER", f"{sample['wer']:.4f}")
col2.metric("CER", f"{sample['cer']:.4f}")
col3.metric("Latency", f"{sample['latency']:.2f}s")

# Audio player
audio_path = Path(sample["audio_file"])
if audio_path.exists():
    st.audio(str(audio_path))
else:
    st.caption(f"Audio file not found: {audio_path}")

# Reference vs Hypothesis with diff highlighting
st.subheader("Transcription Comparison")

ref_words = sample["reference"].split()
hyp_words = sample["hypothesis"].split()

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Reference:**")
    st.text(sample["reference"])

with col2:
    st.markdown("**Hypothesis:**")
    st.text(sample["hypothesis"])

# Error breakdown
st.subheader("Error Breakdown")
err_col1, err_col2, err_col3, err_col4 = st.columns(4)
err_col1.metric("Hits", int(sample.get("hits", 0)))
err_col2.metric("Substitutions", int(sample.get("substitutions", 0)))
err_col3.metric("Insertions", int(sample.get("insertions", 0)))
err_col4.metric("Deletions", int(sample.get("deletions", 0)))

# Full samples table
st.divider()
st.subheader("All Samples")
st.dataframe(
    samples[["audio_file", "wer", "cer", "latency", "rtf"]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "wer": st.column_config.NumberColumn("WER", format="%.4f"),
        "cer": st.column_config.NumberColumn("CER", format="%.4f"),
        "latency": st.column_config.NumberColumn("Latency (s)", format="%.2f"),
        "rtf": st.column_config.NumberColumn("RTF", format="%.3f"),
    },
)
