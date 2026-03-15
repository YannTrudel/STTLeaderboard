"""Configuration loader for STT Leaderboard."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv


def load_config(path: str = "config.yaml") -> dict:
    """Load configuration from YAML file with environment variable overrides.

    API keys are injected from environment variables (or .env file),
    never stored in the YAML config.
    """
    load_dotenv()

    config_path = Path(path)
    if not config_path.exists():
        return {"language": "en", "datasets": [], "providers": {}}

    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}

    # Inject secrets from environment
    secrets_map = {
        "openai_whisper_api": "OPENAI_API_KEY",
        "google_stt": "GOOGLE_APPLICATION_CREDENTIALS",
        "aws_transcribe": "AWS_ACCESS_KEY_ID",
        "azure_speech": "AZURE_SPEECH_KEY",
        "gemini_stt": "GEMINI_API_KEY",
        "huggingface_api": "HUGGINGFACE_API_KEY",
    }

    providers = cfg.get("providers", {})
    for provider, env_var in secrets_map.items():
        if provider in providers:
            val = os.environ.get(env_var, "")
            if val:
                providers[provider]["api_key"] = val

    return cfg
