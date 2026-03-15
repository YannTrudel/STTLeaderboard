"""Metrics computation for STT evaluation."""

import jiwer


def compute_metrics(
    reference: str,
    hypothesis: str,
    latency: float,
    audio_duration: float,
    cost_usd: float | None,
) -> dict:
    """Compute WER, CER, and derived metrics.

    Args:
        reference: Ground truth transcription.
        hypothesis: Model-generated transcription.
        latency: Wall-clock seconds for the transcription call.
        audio_duration: Duration of the audio file in seconds.
        cost_usd: Cost in USD for this transcription (None for free models).

    Returns:
        Dictionary with all computed metrics.
    """
    wer_result = jiwer.process_words(reference, hypothesis)
    cer_result = jiwer.process_characters(reference, hypothesis)

    return {
        "wer": wer_result.wer,
        "cer": cer_result.cer,
        "latency_seconds": latency,
        "real_time_factor": latency / audio_duration if audio_duration > 0 else None,
        "cost_per_minute_usd": cost_usd,
        "insertions": wer_result.insertions,
        "deletions": wer_result.deletions,
        "substitutions": wer_result.substitutions,
        "hits": wer_result.hits,
    }
