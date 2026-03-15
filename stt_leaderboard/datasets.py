"""Dataset manifest management for STT benchmarks."""

import json
from pathlib import Path

MANIFESTS_DIR = Path("data/manifests")


def load_manifest(dataset_name: str, manifests_dir: Path | None = None) -> list[dict]:
    """Load a dataset manifest by name.

    Each manifest is a JSON file containing a list of entries:
    [
        {
            "audio_path": "data/audio/librispeech/1089-134686-0000.flac",
            "reference": "he hoped there would be stew for dinner",
            "duration_seconds": 5.2
        },
        ...
    ]

    Args:
        dataset_name: Name of the dataset (filename without .json).
        manifests_dir: Directory containing manifests. Defaults to data/manifests/.

    Returns:
        List of manifest entries.
    """
    base_dir = manifests_dir or MANIFESTS_DIR
    manifest_path = base_dir / f"{dataset_name}.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            f"Run 'python scripts/download_librispeech.py' to create one."
        )

    with open(manifest_path) as f:
        return json.load(f)


def save_manifest(dataset_name: str, entries: list[dict], manifests_dir: Path | None = None) -> Path:
    """Save a dataset manifest to JSON.

    Args:
        dataset_name: Name for the manifest file.
        entries: List of manifest entries.
        manifests_dir: Directory to save to. Defaults to data/manifests/.

    Returns:
        Path to the saved manifest file.
    """
    base_dir = manifests_dir or MANIFESTS_DIR
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_dir / f"{dataset_name}.json"

    with open(manifest_path, "w") as f:
        json.dump(entries, f, indent=2)

    return manifest_path


def list_datasets(manifests_dir: Path | None = None) -> list[str]:
    """List available dataset names."""
    base_dir = manifests_dir or MANIFESTS_DIR
    if not base_dir.exists():
        return []
    return [p.stem for p in base_dir.glob("*.json")]
