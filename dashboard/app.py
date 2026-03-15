"""STT Leaderboard — Streamlit Dashboard."""

import streamlit as st

st.set_page_config(
    page_title="STT Leaderboard",
    page_icon="\U0001f399\ufe0f",
    layout="wide",
)

st.title("Speech-to-Text Leaderboard")
st.markdown("Compare STT providers on accuracy, speed, and cost.")

# Summary cards on the landing page
try:
    from stt_leaderboard.storage import load_leaderboard

    df = load_leaderboard()

    if not df.empty:
        col1, col2, col3, col4 = st.columns(4)

        best_wer = df.loc[df["avg_wer"].idxmin()]
        col1.metric("Best WER", f"{best_wer['avg_wer']:.2%}", best_wer["provider"])

        best_latency = df.loc[df["avg_latency"].idxmin()]
        col2.metric("Fastest", f"{best_latency['avg_latency']:.2f}s", best_latency["provider"])

        cloud_df = df[df["cost_per_minute"].notna() & (df["cost_per_minute"] > 0)]
        if not cloud_df.empty:
            cheapest = cloud_df.loc[cloud_df["cost_per_minute"].idxmin()]
            col3.metric("Cheapest", f"${cheapest['cost_per_minute']:.4f}/min", cheapest["provider"])
        else:
            col3.metric("Cheapest", "N/A", "No cloud providers")

        col4.metric("Total Runs", len(df))

        st.divider()
        st.subheader("Recent Benchmark Runs")
        st.dataframe(
            df[["provider", "model", "dataset", "avg_wer", "avg_cer", "avg_latency", "cost_per_minute", "started_at"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "No benchmark results yet. Run a benchmark from the **Run Benchmark** page "
            "or use the CLI:\n\n"
            "```bash\npython scripts/run_benchmark.py --provider whisper_local --dataset librispeech_test_clean_sample\n```"
        )
except Exception as e:
    st.warning(f"Could not load results: {e}")
    st.info("Run your first benchmark to see results here.")
