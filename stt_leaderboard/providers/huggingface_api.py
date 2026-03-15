"""HuggingFace Inference API provider."""

import time

import requests

from .base import STTProvider, TranscriptionResult


class HuggingFaceAPI(STTProvider):
    name = "huggingface_api"

    def __init__(
        self,
        api_key: str,
        model: str = "openai/whisper-large-v3",
        **kwargs,
    ):
        self.api_key = api_key
        self.model = model
        self.api_url = f"https://api-inference.huggingface.co/models/{self.model}"

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        headers = {"Authorization": f"Bearer {self.api_key}"}

        start = time.perf_counter()
        resp = requests.post(
            self.api_url, headers=headers, data=audio_bytes, timeout=120
        )
        resp.raise_for_status()
        latency = time.perf_counter() - start

        result = resp.json()
        text = result.get("text", "")

        return TranscriptionResult(
            text=text.strip(),
            latency_seconds=latency,
            provider_name=self.name,
            model_name=self.model,
            audio_duration_seconds=duration,
            cost_usd=None,  # HF Inference API is free-tier / pay-per-token varies
        )
