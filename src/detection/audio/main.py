"""
main.py  (standalone audio CLI)
================================
Run the audio pipeline on a single video file.

Usage
-----
    python -m your_pipeline.audio.main --video input.mp4
    python -m your_pipeline.audio.main --video input.mp4 --pann-checkpoint models/CNN14_16k.pth
    python -m your_pipeline.audio.main --video input.mp4 --debug

Output (JSON to stdout)
-----------------------
    {
        "label":        "speaking",
        "confidence":   0.8712,
        "speech_ratio": 0.6000,
        "music_ratio":  0.0500
    }
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .pipeline import PipelineConfig, run_audio_pipeline_detailed


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m your_pipeline.audio.main",
        description="Speech vs. music audio classifier",
    )
    p.add_argument("--video", required=True, help="Path to input video file")
    p.add_argument(
        "--pann-checkpoint",
        default=None,
        help="Path to CNN14_16k.pth checkpoint (overrides config default)",
    )
    p.add_argument(
        "--chunk-sec", type=float, default=2.0,
        help="Chunk duration in seconds (default: 2.0)",
    )
    p.add_argument(
        "--hop-sec", type=float, default=1.0,
        help="Hop between chunks in seconds (default: 1.0)",
    )
    p.add_argument(
        "--speech-ratio-min", type=float, default=0.25,
        help="Min fraction of speech chunks to label as speaking (default: 0.25)",
    )
    p.add_argument(
        "--music-ratio-max", type=float, default=0.60,
        help="Max fraction of music chunks before rejecting speech (default: 0.60)",
    )
    p.add_argument(
        "--device", default=None, choices=["cpu", "cuda"],
        help="Force compute device (default: auto)",
    )
    p.add_argument(
        "--debug", action="store_true",
        help="Enable DEBUG-level logging",
    )
    return p


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = PipelineConfig(
        chunk_sec=args.chunk_sec,
        hop_sec=args.hop_sec,
        speech_ratio_min=args.speech_ratio_min,
        music_ratio_max=args.music_ratio_max,
        device=args.device,
    )
    if args.pann_checkpoint:
        cfg.pann_checkpoint = args.pann_checkpoint

    try:
        result = run_audio_pipeline_detailed(args.video, config=cfg)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Print result as JSON (machine-parseable)
    print(json.dumps(result.to_dict(), indent=2))

    # Human-readable summary to stderr so JSON stays clean on stdout
    print(f"\n→ {result}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
