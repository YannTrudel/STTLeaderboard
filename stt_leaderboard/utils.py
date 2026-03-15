"""Utility functions for audio processing and text normalization."""

import re

import soundfile as sf


def get_audio_duration(path: str) -> float:
    """Get the duration of an audio file in seconds."""
    info = sf.info(path)
    return info.duration


def normalize_text(text: str) -> str:
    """Normalize text for fair comparison.

    Lowercases, strips punctuation, and collapses whitespace.
    """
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text
