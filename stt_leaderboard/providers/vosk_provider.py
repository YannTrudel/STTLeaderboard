"""Vosk offline speech recognition provider."""

import json
import time
import wave

from .base import STTProvider, TranscriptionResult


class VoskProvider(STTProvider):
    name = "vosk"

    def __init__(self, model_path: str, **kwargs):
        from vosk import Model
        self.model = Model(model_path)

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from vosk import KaldiRecognizer
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        wf = wave.open(audio_path, "rb")
        rec = KaldiRecognizer(self.model, wf.getframerate())
        rec.SetWords(False)

        start = time.perf_counter()
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            rec.AcceptWaveform(data)
        result = json.loads(rec.FinalResult())
        latency = time.perf_counter() - start
        wf.close()

        return TranscriptionResult(
            text=result.get("text", ""),
            latency_seconds=latency,
            provider_name=self.name,
            model_name="vosk",
            audio_duration_seconds=duration,
            cost_usd=0.0,
        )
