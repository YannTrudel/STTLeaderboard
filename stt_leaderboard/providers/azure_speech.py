"""Azure Cognitive Services Speech provider."""

import time

from .base import STTProvider, TranscriptionResult


class AzureSpeech(STTProvider):
    name = "azure_speech"
    COST_PER_MINUTE = 0.01

    def __init__(self, api_key: str = "", region: str = "eastus", **kwargs):
        import azure.cognitiveservices.speech as speechsdk
        self.speech_config = speechsdk.SpeechConfig(
            subscription=api_key, region=region
        )
        self._speechsdk = speechsdk

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)
        language_code = f"{language}-US" if len(language) == 2 else language
        self.speech_config.speech_recognition_language = language_code

        audio_config = self._speechsdk.AudioConfig(filename=audio_path)
        recognizer = self._speechsdk.SpeechRecognizer(
            speech_config=self.speech_config, audio_config=audio_config
        )

        start = time.perf_counter()
        result = recognizer.recognize_once()
        latency = time.perf_counter() - start

        if result.reason == self._speechsdk.ResultReason.RecognizedSpeech:
            text = result.text
        else:
            text = ""

        return TranscriptionResult(
            text=text,
            latency_seconds=latency,
            provider_name=self.name,
            model_name="azure_speech",
            audio_duration_seconds=duration,
            cost_usd=(duration / 60) * self.COST_PER_MINUTE,
        )
