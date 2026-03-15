"""Google Gemini STT provider."""

import time

from .base import STTProvider, TranscriptionResult


class GeminiSTT(STTProvider):
    name = "gemini_stt"
    COST_PER_MINUTE = 0.00125  # Gemini 2.0 Flash audio input pricing

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash", **kwargs):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from google.genai import types
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        prompt = (
            f"Transcribe this audio exactly. Language: {language}. "
            "Output only the transcription text, nothing else."
        )

        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                types.Content(
                    parts=[
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                        types.Part.from_text(text=prompt),
                    ]
                )
            ],
        )
        latency = time.perf_counter() - start

        return TranscriptionResult(
            text=response.text.strip(),
            latency_seconds=latency,
            provider_name=self.name,
            model_name=self.model,
            audio_duration_seconds=duration,
            cost_usd=(duration / 60) * self.COST_PER_MINUTE,
        )
