"""Run Benchmark page — trigger benchmarks from the UI."""

import streamlit as st

st.set_page_config(page_title="Run Benchmark", layout="wide")
st.title("Run Benchmark")

from stt_leaderboard.config import load_config
from stt_leaderboard.datasets import list_datasets
from stt_leaderboard.providers import STTProvider

# Load config and available providers
cfg = load_config()
available_providers = STTProvider.available_providers()
datasets = list_datasets()

if not available_providers:
    st.error("No STT providers are available. Install provider SDKs to get started.")
    st.stop()

if not datasets:
    st.warning(
        "No datasets found. Download one first:\n\n"
        "```bash\npython scripts/download_librispeech.py\n```"
    )
    st.stop()

# Benchmark configuration form
with st.form("benchmark_form"):
    provider = st.selectbox("Provider", available_providers)
    dataset = st.selectbox("Dataset", datasets)
    language = st.text_input("Language code", value=cfg.get("language", "en"))
    submitted = st.form_submit_button("Run Benchmark")

if submitted:
    from stt_leaderboard.runner import run_benchmark

    progress_bar = st.progress(0, text="Starting benchmark...")
    status = st.status("Running benchmark...", expanded=True)

    def update_progress(current: int, total: int):
        progress_bar.progress(current / total, text=f"Processing sample {current}/{total}")
        status.write(f"Sample {current}/{total} complete")

    try:
        provider_config = cfg.get("providers", {})
        provider_config["language"] = language

        run_id = run_benchmark(
            provider_name=provider,
            dataset_name=dataset,
            config=provider_config,
            progress_callback=update_progress,
        )

        progress_bar.progress(1.0, text="Complete!")
        status.update(label="Benchmark complete!", state="complete")

        st.success(f"Benchmark finished! Run ID: `{run_id}`")
        st.info("View results on the **Leaderboard** or **Explorer** pages.")

    except Exception as e:
        status.update(label="Benchmark failed", state="error")
        st.error(f"Benchmark failed: {e}")
