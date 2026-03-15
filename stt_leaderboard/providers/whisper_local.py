"""Local Whisper model provider."""

import time

from .base import STTProvider, TranscriptionResult


class WhisperLocal(STTProvider):
    name = "whisper_local"

    def __init__(self, model_size: str = "base", **kwargs):
        import whisper
        self.model = whisper.load_model(model_size)
        self.model_size = model_size

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        start = time.perf_counter()
        result = self.model.transcribe(audio_path, language=language)
        latency = time.perf_counter() - start

        return TranscriptionResult(
            text=result["text"].strip(),
            latency_seconds=latency,
            provider_name=self.name,
            model_name=f"whisper-{self.model_size}",
            audio_duration_seconds=duration,
            cost_usd=0.0,
        )
