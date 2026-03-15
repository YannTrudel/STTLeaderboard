"""Tests for storage module."""

import tempfile
from pathlib import Path

import pytest

from stt_leaderboard.storage import (
    export_json,
    get_runs_list,
    load_leaderboard,
    load_run_samples,
    save_run,
)


@pytest.fixture
def db_path(tmp_path):
    """Create a temporary database path."""
    return tmp_path / "test_results.db"


@pytest.fixture
def sample_data():
    """Sample benchmark data."""
    return [
        {
            "wer": 0.1,
            "cer": 0.05,
            "latency_seconds": 1.5,
            "real_time_factor": 0.5,
            "cost_per_minute_usd": 0.006,
            "insertions": 1,
            "deletions": 0,
            "substitutions": 1,
            "hits": 8,
            "audio_file": "test1.wav",
            "reference": "hello world how are you",
            "hypothesis": "hello world how are we",
        },
        {
            "wer": 0.2,
            "cer": 0.1,
            "latency_seconds": 2.0,
            "real_time_factor": 0.67,
            "cost_per_minute_usd": 0.006,
            "insertions": 0,
            "deletions": 1,
            "substitutions": 1,
            "hits": 7,
            "audio_file": "test2.wav",
            "reference": "the quick brown fox jumps",
            "hypothesis": "the quick brown fox",
        },
    ]


def test_save_and_load_run(db_path, sample_data):
    """Test saving and loading a benchmark run."""
    save_run(
        run_id="test-run-1",
        provider="whisper_local",
        model="whisper-base",
        dataset="test_dataset",
        samples=sample_data,
        db_path=db_path,
    )

    df = load_leaderboard(db_path=db_path)
    assert len(df) == 1
    assert df.iloc[0]["provider"] == "whisper_local"
    assert df.iloc[0]["model"] == "whisper-base"
    assert df.iloc[0]["avg_wer"] == pytest.approx(0.15)  # (0.1 + 0.2) / 2


def test_load_run_samples(db_path, sample_data):
    """Test loading per-sample results."""
    save_run(
        run_id="test-run-2",
        provider="whisper_local",
        model="whisper-base",
        dataset="test_dataset",
        samples=sample_data,
        db_path=db_path,
    )

    samples = load_run_samples("test-run-2", db_path=db_path)
    assert len(samples) == 2
    assert samples.iloc[0]["reference"] == "hello world how are you"
    assert samples.iloc[1]["hypothesis"] == "the quick brown fox"


def test_load_leaderboard_filter_dataset(db_path, sample_data):
    """Test filtering leaderboard by dataset."""
    save_run("run-a", "provider_a", "model_a", "dataset_1", sample_data, db_path=db_path)
    save_run("run-b", "provider_b", "model_b", "dataset_2", sample_data, db_path=db_path)

    all_runs = load_leaderboard(db_path=db_path)
    assert len(all_runs) == 2

    filtered = load_leaderboard(dataset="dataset_1", db_path=db_path)
    assert len(filtered) == 1
    assert filtered.iloc[0]["provider"] == "provider_a"


def test_get_runs_list(db_path, sample_data):
    """Test getting the runs summary list."""
    save_run("run-1", "provider_a", "model_a", "ds", sample_data, db_path=db_path)
    save_run("run-2", "provider_b", "model_b", "ds", sample_data, db_path=db_path)

    runs = get_runs_list(db_path=db_path)
    assert len(runs) == 2


def test_export_json(db_path, sample_data):
    """Test exporting a run as JSON."""
    save_run("run-export", "whisper", "base", "ds", sample_data, db_path=db_path)

    result = export_json("run-export", db_path=db_path)
    assert result["run_id"] == "run-export"
    assert result["provider"] == "whisper"
    assert len(result["samples"]) == 2


def test_export_json_not_found(db_path):
    """Test exporting a non-existent run raises ValueError."""
    with pytest.raises(ValueError, match="not found"):
        export_json("nonexistent", db_path=db_path)
