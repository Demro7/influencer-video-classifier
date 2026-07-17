"""
media_probe.py
==============
Lightweight media-stream inspector using ffprobe.

Checks whether a downloaded video file actually contains both video and
audio streams **before** it enters the classification pipeline.  This is
critical for Instagram downloads where DASH manifests may serve video-only
MP4 files.

Usage::

    from src.shared.media_probe import probe_media
    result = probe_media("downloaded.mp4")
    print(result.has_audio)   # False → video-only stream
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class MediaProbeResult:
    """Result of probing a media file with ffprobe."""

    file_path: str
    file_size_bytes: int
    duration_sec: float
    has_video: bool
    has_audio: bool
    video_codec: Optional[str]
    audio_codec: Optional[str]
    stream_count: int
    width: int
    height: int
    error: Optional[str] = None

    @property
    def media_quality(self) -> str:
        """Human-readable quality tag for downstream metadata."""
        if self.error:
            return "probe_error"
        if self.has_video and self.has_audio:
            return "video_audio_ok"
        if self.has_video and not self.has_audio:
            return "video_only_no_audio"
        if not self.has_video and self.has_audio:
            return "audio_only"
        return "empty"


def _check_ffprobe() -> None:
    """Raise FileNotFoundError if ffprobe is not on PATH."""
    if shutil.which("ffprobe") is None:
        raise FileNotFoundError(
            "ffprobe not found on PATH.  Install ffmpeg from "
            "https://ffmpeg.org/download.html (ffprobe is bundled with it)."
        )


def probe_media(file_path: str, *, quiet: bool = False, timeout: int = 30) -> MediaProbeResult:
    """Probe a media file and return stream information.

    Parameters
    ----------
    file_path:
        Path to the media file to inspect.
    quiet:
        If True, suppress the ``[MEDIA PROBE]`` console log.
    timeout:
        The timeout in seconds for running ffprobe.

    Returns
    -------
    MediaProbeResult
        Structured result with stream details.
    """
    _check_ffprobe()

    file_path = os.path.abspath(file_path)
    file_size = os.path.getsize(file_path) if os.path.isfile(file_path) else 0

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        file_path,
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            result = MediaProbeResult(
                file_path=file_path,
                file_size_bytes=file_size,
                duration_sec=0.0,
                has_video=False,
                has_audio=False,
                video_codec=None,
                audio_codec=None,
                stream_count=0,
                width=0,
                height=0,
                error=f"ffprobe exit code {proc.returncode}: {proc.stderr[:200]}",
            )
            if not quiet:
                _log_result(result)
            return result

        data = json.loads(proc.stdout)
    except Exception as exc:
        result = MediaProbeResult(
            file_path=file_path,
            file_size_bytes=file_size,
            duration_sec=0.0,
            has_video=False,
            has_audio=False,
            video_codec=None,
            audio_codec=None,
            stream_count=0,
            width=0,
            height=0,
            error=str(exc),
        )
        if not quiet:
            _log_result(result)
        return result

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_codec = None
    audio_codec = None
    width = 0
    height = 0

    for s in streams:
        codec_type = s.get("codec_type", "")
        if codec_type == "video" and video_codec is None:
            video_codec = s.get("codec_name")
            width = int(s.get("width", 0))
            height = int(s.get("height", 0))
        elif codec_type == "audio" and audio_codec is None:
            audio_codec = s.get("codec_name")

    duration = float(fmt.get("duration", 0.0))

    result = MediaProbeResult(
        file_path=file_path,
        file_size_bytes=file_size,
        duration_sec=round(duration, 2),
        has_video=video_codec is not None,
        has_audio=audio_codec is not None,
        video_codec=video_codec,
        audio_codec=audio_codec,
        stream_count=len(streams),
        width=width,
        height=height,
    )

    if not quiet:
        _log_result(result)
    return result


def _log_result(result: MediaProbeResult) -> None:
    """Print a structured [MEDIA PROBE] log line."""
    print(
        f"[MEDIA PROBE] "
        f"file={os.path.basename(result.file_path)} "
        f"size={result.file_size_bytes:,}B "
        f"duration={result.duration_sec:.1f}s "
        f"has_video={result.has_video} "
        f"has_audio={result.has_audio} "
        f"video_codec={result.video_codec} "
        f"audio_codec={result.audio_codec} "
        f"streams={result.stream_count} "
        f"quality={result.media_quality}"
        + (f" error={result.error}" if result.error else ""),
        flush=True,
    )
