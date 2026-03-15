"""OpenAI Whisper API provider."""

import time

from .base import STTProvider, TranscriptionResult


class OpenAIWhisperAPI(STTProvider):
    name = "openai_whisper_api"
    COST_PER_MINUTE = 0.006

    def __init__(self, api_key: str, model: str = "whisper-1", **kwargs):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        start = time.perf_counter()
        with open(audio_path, "rb") as f:
            resp = self.client.audio.transcriptions.create(
                model=self.model, file=f, language=language
            )
        latency = time.perf_counter() - start

        return TranscriptionResult(
            text=resp.text,
            latency_seconds=latency,
            provider_name=self.name,
            model_name=self.model,
            audio_duration_seconds=duration,
            cost_usd=(duration / 60) * self.COST_PER_MINUTE,
        )
