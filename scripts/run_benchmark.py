#!/usr/bin/env python3
"""CLI entry point for running STT benchmarks."""

import argparse
import sys

from stt_leaderboard.config import load_config
from stt_leaderboard.providers import STTProvider  # noqa: triggers registration


def main():
    parser = argparse.ArgumentParser(description="Run an STT benchmark")
    parser.add_argument(
        "--provider", required=True,
        help=f"Provider name. Available: {', '.join(STTProvider.available_providers())}",
    )
    parser.add_argument(
        "--dataset", default="librispeech_test_clean_sample",
        help="Dataset manifest name (default: librispeech_test_clean_sample)",
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config file (default: config.yaml)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.provider not in STTProvider.available_providers():
        print(f"Error: Unknown provider '{args.provider}'")
        print(f"Available: {', '.join(STTProvider.available_providers())}")
        sys.exit(1)

    from stt_leaderboard.runner import run_benchmark

    def progress(current, total):
        print(f"\r  [{current}/{total}] Processing samples...", end="", flush=True)

    print(f"Running benchmark: provider={args.provider}, dataset={args.dataset}")
    run_id = run_benchmark(
        provider_name=args.provider,
        dataset_name=args.dataset,
        config=cfg.get("providers", {}),
        progress_callback=progress,
    )
    print(f"\nBenchmark complete. Run ID: {run_id}")


if __name__ == "__main__":
    main()
