"""Benchmark orchestrator for STT providers."""

import uuid
from collections.abc import Callable

from stt_leaderboard.datasets import load_manifest
from stt_leaderboard.metrics import compute_metrics
from stt_leaderboard.providers import STTProvider
from stt_leaderboard.storage import save_run
from stt_leaderboard.utils import normalize_text


def run_benchmark(
    provider_name: str,
    dataset_name: str,
    config: dict,
    progress_callback: Callable[[int, int], None] | None = None,
) -> str:
    """Run a full benchmark for a provider on a dataset.

    Args:
        provider_name: Registered provider name.
        dataset_name: Name of the dataset manifest.
        config: Provider configuration dict (from config.yaml providers section).
        progress_callback: Optional callback(current, total) for progress updates.

    Returns:
        The run_id for this benchmark run.
    """
    provider_config = config.get(provider_name, {})
    provider = STTProvider.get_provider(provider_name, **provider_config)
    manifest = load_manifest(dataset_name)

    run_id = str(uuid.uuid4())
    samples = []

    for i, item in enumerate(manifest):
        result = provider.transcribe(
            item["audio_path"],
            language=config.get("language", "en"),
        )

        # Normalize both texts for fair comparison
        ref_normalized = normalize_text(item["reference"])
        hyp_normalized = normalize_text(result.text)

        metrics = compute_metrics(
            reference=ref_normalized,
            hypothesis=hyp_normalized,
            latency=result.latency_seconds,
            audio_duration=result.audio_duration_seconds,
            cost_usd=result.cost_usd,
        )

        samples.append({
            **metrics,
            "audio_file": item["audio_path"],
            "reference": item["reference"],
            "hypothesis": result.text,
        })

        if progress_callback:
            progress_callback(i + 1, len(manifest))

    save_run(
        run_id=run_id,
        provider=provider_name,
        model=result.model_name,
        dataset=dataset_name,
        samples=samples,
        config=provider_config,
    )

    return run_id
