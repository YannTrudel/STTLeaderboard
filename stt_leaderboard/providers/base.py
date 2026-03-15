"""Base class and registry for STT providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar


@dataclass
class TranscriptionResult:
    """Result from a single transcription call."""

    text: str
    latency_seconds: float
    provider_name: str
    model_name: str
    audio_duration_seconds: float
    cost_usd: float | None  # None for free/local models


class STTProvider(ABC):
    """Abstract base class for all STT providers.

    Subclasses auto-register by setting a non-empty `name` class attribute.
    """

    _registry: ClassVar[dict[str, type["STTProvider"]]] = {}
    name: str = ""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name:
            STTProvider._registry[cls.name] = cls

    @abstractmethod
    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        """Transcribe an audio file and return the result."""
        ...

    @classmethod
    def get_provider(cls, name: str, **kwargs) -> "STTProvider":
        """Instantiate a registered provider by name."""
        if name not in cls._registry:
            available = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Unknown provider '{name}'. Available: {available}"
            )
        return cls._registry[name](**kwargs)

    @classmethod
    def available_providers(cls) -> list[str]:
        """Return names of all registered providers."""
        return list(cls._registry.keys())
