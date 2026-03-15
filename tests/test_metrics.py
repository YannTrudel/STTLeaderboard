"""Tests for metrics computation."""

import pytest

from stt_leaderboard.metrics import compute_metrics


def test_perfect_transcription():
    """WER and CER should be 0 for identical texts."""
    result = compute_metrics(
        reference="hello world",
        hypothesis="hello world",
        latency=1.0,
        audio_duration=2.0,
        cost_usd=0.01,
    )
    assert result["wer"] == 0.0
    assert result["cer"] == 0.0
    assert result["latency_seconds"] == 1.0
    assert result["real_time_factor"] == pytest.approx(0.5)
    assert result["cost_per_minute_usd"] == 0.01
    assert result["substitutions"] == 0
    assert result["insertions"] == 0
    assert result["deletions"] == 0


def test_completely_wrong_transcription():
    """WER should be 1.0 when all words are wrong."""
    result = compute_metrics(
        reference="hello world",
        hypothesis="goodbye earth",
        latency=1.0,
        audio_duration=2.0,
        cost_usd=None,
    )
    assert result["wer"] == 1.0
    assert result["substitutions"] == 2
    assert result["cost_per_minute_usd"] is None


def test_partial_error():
    """WER should reflect partial errors correctly."""
    result = compute_metrics(
        reference="the cat sat on the mat",
        hypothesis="the cat sat on a mat",
        latency=0.5,
        audio_duration=3.0,
        cost_usd=0.0,
    )
    # 1 substitution out of 6 words
    assert result["wer"] == pytest.approx(1 / 6, rel=1e-2)
    assert result["substitutions"] == 1
    assert result["hits"] == 5


def test_insertion():
    """Insertions should be counted correctly."""
    result = compute_metrics(
        reference="hello world",
        hypothesis="hello beautiful world",
        latency=1.0,
        audio_duration=2.0,
        cost_usd=0.0,
    )
    assert result["insertions"] == 1
    assert result["hits"] == 2


def test_deletion():
    """Deletions should be counted correctly."""
    result = compute_metrics(
        reference="hello beautiful world",
        hypothesis="hello world",
        latency=1.0,
        audio_duration=2.0,
        cost_usd=0.0,
    )
    assert result["deletions"] == 1
    assert result["hits"] == 2


def test_empty_hypothesis():
    """Empty hypothesis should give 100% deletion rate."""
    result = compute_metrics(
        reference="hello world",
        hypothesis="",
        latency=1.0,
        audio_duration=2.0,
        cost_usd=0.0,
    )
    assert result["wer"] == 1.0
    assert result["deletions"] == 2


def test_zero_audio_duration():
    """Zero audio duration should return None for RTF."""
    result = compute_metrics(
        reference="hello",
        hypothesis="hello",
        latency=1.0,
        audio_duration=0.0,
        cost_usd=0.0,
    )
    assert result["real_time_factor"] is None
