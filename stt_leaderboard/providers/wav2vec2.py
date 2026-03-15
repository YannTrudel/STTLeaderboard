"""Wav2Vec2 (HuggingFace Transformers) provider."""

import time

from .base import STTProvider, TranscriptionResult


class Wav2Vec2Provider(STTProvider):
    name = "wav2vec2"

    def __init__(self, model_name: str = "facebook/wav2vec2-large-960h", **kwargs):
        from transformers import pipeline
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
        )
        self.model_name = model_name

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        start = time.perf_counter()
        result = self.pipe(audio_path)
        latency = time.perf_counter() - start

        return TranscriptionResult(
            text=result["text"].strip(),
            latency_seconds=latency,
            provider_name=self.name,
            model_name=self.model_name.split("/")[-1],
            audio_duration_seconds=duration,
            cost_usd=0.0,
        )
