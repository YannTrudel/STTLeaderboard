"""Google Cloud Speech-to-Text provider."""

import time

from .base import STTProvider, TranscriptionResult


class GoogleSTT(STTProvider):
    name = "google_stt"
    COST_PER_MINUTE = 0.006

    def __init__(self, api_key: str = "", encoding: str = "LINEAR16", **kwargs):
        from google.cloud import speech_v1
        self.client = speech_v1.SpeechClient()
        self.encoding_name = encoding

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from google.cloud import speech_v1
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        with open(audio_path, "rb") as f:
            content = f.read()

        audio = speech_v1.RecognitionAudio(content=content)
        config = speech_v1.RecognitionConfig(
            encoding=getattr(speech_v1.RecognitionConfig.AudioEncoding, self.encoding_name, 0),
            language_code=language,
            enable_automatic_punctuation=False,
        )

        start = time.perf_counter()
        response = self.client.recognize(config=config, audio=audio)
        latency = time.perf_counter() - start

        text = " ".join(
            result.alternatives[0].transcript
            for result in response.results
            if result.alternatives
        )

        return TranscriptionResult(
            text=text,
            latency_seconds=latency,
            provider_name=self.name,
            model_name="google_speech_v1",
            audio_duration_seconds=duration,
            cost_usd=(duration / 60) * self.COST_PER_MINUTE,
        )
