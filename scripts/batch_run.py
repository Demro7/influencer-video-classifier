"""
batch_run.py
============
Main entry point for batch influencer classification.

Usage
-----
    python batch_run.py --input influencers.xlsx --output results.xlsx
    python batch_run.py --input influencers.xlsx --output results.xlsx --limit 3
    python batch_run.py --input influencers.xlsx --output results.xlsx --dry-run 10

Arguments
---------
--input     Path to Excel file with 3 sheets (Instagram / TikTok / Snapchat).
            Each sheet must have columns: user_name, profile_link.
--output    Path for the results Excel file (default: output/results.xlsx).
--proxies   Path to proxies.txt (default: proxies.txt).
--limit     Number of videos to scrape per influencer (default: 6).
--dry-run   Process only the first N influencers (for smoke-testing).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

from src.detection.audio.pipeline import run_audio_pipeline
from src.ingestion.aggregator import aggregate
from src.ingestion.reader import load as load_influencers
from src.scraper.scraper.base import BlockedError, download_video, make_temp_video_path
from src.ingestion.writer import ResultWriter
from src.detection.merger.classify import classify
from src.shared.models import Category
from src.detection.vision.face_pipeline import run_face_pipeline


def _get_scraper(platform: str):
    """Return the scraper module for the given platform name."""
    p = platform.strip().lower()
    if p == "instagram":
        from src.scraper.scraper import instagram
        return instagram
    if p == "tiktok":
        from src.scraper.scraper import tiktok
        return tiktok
    if p in ("snapchat", "snap"):
        from src.scraper.scraper import snapchat
        return snapchat
    raise ValueError(f"Unknown platform: {platform!r}")


def _confidence_for(face_result, audio_result) -> float:
    """Derive a [0, 1] confidence score from pipeline results."""
    try:
        from src.scoring.strict_classifier import classify_video_strict
    except ImportError:
        from scratch.strict_classifier import classify_video_strict
    decision = classify_video_strict(
        frames_with_face=face_result.frames_with_face,
        total_frames_sampled=face_result.total_frames,
        mean_speech=audio_result.mean_speech,
        speech_ratio=audio_result.speech_ratio,
        lip_sync_score=face_result.lip_sync_score,
        video_duration_sec=audio_result.video_duration_sec,
        multiple_faces_inconsistent=face_result.multiple_faces_inconsistent,
        face_ratio=face_result.face_ratio,
        validated_face_frames=getattr(face_result, "validated_face_frames", 0),
        validated_face_ratio=getattr(face_result, "validated_face_ratio", 0.0),
        face_validation_status=getattr(face_result, "face_validation_status", "RAW_ONLY"),
        effective_face_ratio=getattr(face_result, "effective_face_ratio", None),
        effective_face_frames=getattr(face_result, "effective_face_frames", None),
    )
    if decision["has_face"] and face_result.face_ratio > 0:
        return float(face_result.face_ratio)
    
    has_speech = (audio_result.mean_speech >= 0.05 and audio_result.speech_ratio >= 0.2)
    if has_speech and audio_result.speech_ratio > 0:
        return float(audio_result.speech_ratio)
    return 0.5


def process_influencer(
    username: str,
    profile_link: str,
    platform: str,
    limit: int,
    proxies_file: str,
) -> tuple[str, float]:
    """Scrape + classify one influencer. Returns (label, confidence_pct)."""
    scraper = _get_scraper(platform)

    video_urls = scraper.get_video_urls(
        profile_link, limit=limit, proxies_file=proxies_file
    )

    if not video_urls:
        print(f"  [Warning] No video URLs found for @{username} ({platform})")
        return "Unknown", 0.0

    per_video: list[tuple[Category, float]] = []

    for i, url in enumerate(video_urls, 1):
        tmp_path = make_temp_video_path()
        try:
            print(f"    [{i}/{len(video_urls)}] Downloading: {url[:80]}…")
            download_video(url, tmp_path)

            face_result = run_face_pipeline(tmp_path)
            audio_result = run_audio_pipeline(tmp_path)
            category = classify(face_result, audio_result)
            conf = _confidence_for(face_result, audio_result)

            per_video.append((category, conf))
            print(f"    → Cat {category.value}  conf={conf:.3f}")

        except Exception as exc:
            print(f"    [Error] Video {i} failed: {exc}")
        finally:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)

    if not per_video:
        return "Unknown", 0.0

    return aggregate(per_video)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch influencer classifier")
    parser.add_argument("--input", required=True, help="Input Excel file")
    parser.add_argument("--output", default=os.path.join("output", "results.xlsx"))
    parser.add_argument("--proxies", default="proxies.txt")
    parser.add_argument("--limit", type=int, default=6, help="Videos per influencer")
    parser.add_argument("--dry-run", type=int, default=0, metavar="N",
                        help="Process only first N influencers")
    args = parser.parse_args()

    influencers = load_influencers(args.input)
    if args.dry_run > 0:
        influencers = influencers[: args.dry_run]
        print(f"[Dry run] Processing first {args.dry_run} influencers only.")

    print(f"[Batch] Loaded {len(influencers)} influencers from {args.input}")

    writer = ResultWriter(args.output)
    total = len(influencers)

    for idx, inf in enumerate(influencers, 1):
        username = inf["username"]
        profile_link = inf["profile_link"]
        platform = inf["platform"]

        print(f"\n[{idx}/{total}] @{username} ({platform})")

        try:
            label, confidence = process_influencer(
                username=username,
                profile_link=profile_link,
                platform=platform,
                limit=args.limit,
                proxies_file=args.proxies,
            )
            writer.append(username, profile_link, platform, label, confidence)
            print(f"  → {label}  {confidence:.1f}%")

        except BlockedError as exc:
            print(f"  [BLOCKED] {exc}")
            writer.append_failed(username, profile_link, platform, str(exc))

        except Exception as exc:
            print(f"  [ERROR] {exc}")
            writer.append_failed(username, profile_link, platform, str(exc))

    writer.save()
    print(
        f"\n[Done] {writer.count} classified, {writer.failed_count} failed."
        f"\nResults → {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
