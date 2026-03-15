"""STT provider registry with auto-import."""

import importlib

from .base import STTProvider, TranscriptionResult  # noqa: F401

# Import each provider to trigger __init_subclass__ registration.
# Wrapped in try/except so missing optional dependencies don't break everything.
_provider_modules = [
    "openai_whisper_api",
    "google_stt",
    "aws_transcribe",
    "azure_speech",
    "whisper_local",
    "wav2vec2",
    "deepspeech",
    "vosk_provider",
    "gemini_stt",
    "huggingface_api",
]

for _mod in _provider_modules:
    try:
        importlib.import_module(f".{_mod}", package=__name__)
    except ImportError:
        pass  # Provider SDK not installed; skip silently
