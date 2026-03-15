"""Mozilla DeepSpeech provider."""

import time
import wave

import numpy as np

from .base import STTProvider, TranscriptionResult


class DeepSpeechProvider(STTProvider):
    name = "deepspeech"

    def __init__(self, model_path: str, scorer_path: str = "", **kwargs):
        from deepspeech import Model
        self.model = Model(model_path)
        if scorer_path:
            self.model.enableExternalScorer(scorer_path)

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        from stt_leaderboard.utils import get_audio_duration

        duration = get_audio_duration(audio_path)

        # DeepSpeech expects 16kHz 16-bit mono PCM
        with wave.open(audio_path, "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16)

        start = time.perf_counter()
        text = self.model.stt(audio)
        latency = time.perf_counter() - start

        return TranscriptionResult(
            text=text,
            latency_seconds=latency,
            provider_name=self.name,
            model_name="deepspeech-0.9.3",
            audio_duration_seconds=duration,
            cost_usd=0.0,
        )
