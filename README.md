# STT Leaderboard

Benchmark and compare Speech-to-Text providers on accuracy, speed, and cost.

Features a CLI benchmark runner and a Streamlit web dashboard for interactive comparison.

## Quick Start

```bash
# Install core dependencies
pip install -e "."

# (Optional) Install cloud provider SDKs
pip install -e ".[cloud]"

# (Optional) Install local model dependencies
pip install -e ".[local]"

# (Optional) Install everything
pip install -e ".[all]"

# Set up API keys
cp .env.example .env
# Edit .env with your API keys

# Download sample dataset
python scripts/download_librispeech.py

# Run a benchmark
python scripts/run_benchmark.py --provider whisper_local --dataset librispeech_test_clean_sample

# Launch the dashboard
streamlit run dashboard/app.py
```

## Supported Providers

| Provider | Type | Requires |
|---|---|---|
| OpenAI Whisper API | Cloud | `OPENAI_API_KEY` |
| Google Cloud STT | Cloud | `GOOGLE_APPLICATION_CREDENTIALS` |
| AWS Transcribe | Cloud | AWS credentials |
| Azure Speech | Cloud | `AZURE_SPEECH_KEY` |
| Whisper (local) | Local | GPU recommended |
| Wav2Vec2 | Local | GPU recommended |
| DeepSpeech | Local | Model download |
| Vosk | Local | Model download |

## Metrics

- **WER** - Word Error Rate (lower is better)
- **CER** - Character Error Rate (lower is better)
- **Latency** - Wall-clock seconds per utterance
- **RTF** - Real-Time Factor (latency / audio duration; <1 = faster than real-time)
- **Cost** - USD per minute of audio (cloud providers only)

## Dashboard Pages

- **Leaderboard** - Sortable ranking table with bar charts
- **Compare** - Side-by-side radar chart and scatter plots for two providers
- **Explorer** - Per-sample drill-down with audio player and error breakdown
- **Run Benchmark** - Trigger benchmarks directly from the UI

## Adding a New Provider

1. Create `stt_leaderboard/providers/my_provider.py`
2. Subclass `STTProvider`, set `name = "my_provider"`, implement `transcribe()`
3. Add config section to `config.yaml`
4. Add the module name to the `_provider_modules` list in `stt_leaderboard/providers/__init__.py`

Example:

```python
from .base import STTProvider, TranscriptionResult

class MyProvider(STTProvider):
    name = "my_provider"

    def __init__(self, api_key: str = "", **kwargs):
        # Initialize your SDK client
        pass

    def transcribe(self, audio_path: str, language: str = "en") -> TranscriptionResult:
        # Call your STT API/model and return a TranscriptionResult
        ...
```

## Datasets

- **LibriSpeech test-clean** - Default sample (50 utterances). Download with `python scripts/download_librispeech.py`
- **Custom** - Add a JSON manifest to `data/manifests/` with the format:

```json
[
  {
    "audio_path": "data/audio/my_audio.wav",
    "reference": "the ground truth transcription",
    "duration_seconds": 5.2
  }
]
```

## Configuration

Edit `config.yaml` for provider-specific settings. API keys are loaded from environment variables (`.env` file) and never stored in the YAML config.

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```

## Project Structure

```
stt_leaderboard/         # Core library
  providers/             # STT provider adapters (plugin pattern)
  metrics.py             # WER, CER computation
  runner.py              # Benchmark orchestrator
  storage.py             # SQLite results persistence
dashboard/               # Streamlit web app
  pages/                 # Multi-page dashboard
  components/            # Reusable chart/filter widgets
scripts/                 # CLI tools
data/                    # Audio, manifests, results (mostly gitignored)
```
