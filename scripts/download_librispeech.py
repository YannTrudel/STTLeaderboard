#!/usr/bin/env python3
"""Download a sample of LibriSpeech test-clean for benchmarking."""

import io
import json
import tarfile
from pathlib import Path

import requests

# LibriSpeech test-clean URL
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
AUDIO_DIR = Path("data/audio/librispeech")
MANIFEST_DIR = Path("data/manifests")


def download_and_extract(url: str, max_samples: int = 50) -> list[dict]:
    """Download LibriSpeech test-clean and extract a sample.

    Args:
        url: URL to the tar.gz file.
        max_samples: Maximum number of samples to include.

    Returns:
        List of manifest entries.
    """
    print(f"Downloading LibriSpeech test-clean from {url}...")
    print("(This may take a while for the first download)")

    response = requests.get(url, stream=True, timeout=600)
    response.raise_for_status()

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    entries = []
    content = io.BytesIO(response.content)

    with tarfile.open(fileobj=content, mode="r:gz") as tar:
        # Find all .flac files and their transcripts
        transcripts = {}
        flac_members = []

        for member in tar.getmembers():
            if member.name.endswith(".trans.txt"):
                f = tar.extractfile(member)
                if f:
                    for line in f.read().decode("utf-8").strip().split("\n"):
                        parts = line.split(" ", 1)
                        if len(parts) == 2:
                            transcripts[parts[0]] = parts[1]
            elif member.name.endswith(".flac"):
                flac_members.append(member)

        # Extract up to max_samples .flac files
        for member in flac_members[:max_samples]:
            filename = Path(member.name).name
            utterance_id = filename.replace(".flac", "")

            if utterance_id not in transcripts:
                continue

            # Extract the audio file
            output_path = AUDIO_DIR / filename
            f = tar.extractfile(member)
            if f:
                output_path.write_bytes(f.read())

            entries.append({
                "audio_path": str(output_path),
                "reference": transcripts[utterance_id],
                "duration_seconds": None,  # Will be computed at benchmark time
            })

    return entries


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download LibriSpeech test-clean sample")
    parser.add_argument(
        "--max-samples", type=int, default=50,
        help="Maximum number of samples to download (default: 50)",
    )
    args = parser.parse_args()

    entries = download_and_extract(LIBRISPEECH_URL, max_samples=args.max_samples)

    manifest_path = MANIFEST_DIR / "librispeech_test_clean_sample.json"
    with open(manifest_path, "w") as f:
        json.dump(entries, f, indent=2)

    print(f"Downloaded {len(entries)} samples")
    print(f"Audio saved to: {AUDIO_DIR}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
