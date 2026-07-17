"""
extract.py
==========
Stage 1 – Audio Extraction.

Extracts the audio track from a video file using ffmpeg and writes it as a
mono, 16 kHz, 16-bit PCM WAV file.  The resulting file is self-contained and
ready for all downstream stages.

Usage (standalone)::

    from your_pipeline.audio.extract import extract_audio
    wav_path = extract_audio("video.mp4", "audio.wav")
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE: int = 16_000   # Hz  – required by Silero VAD & PANNs
CHANNELS: int = 1           # mono
ENCODING: str = "pcm_s16le"  # 16-bit signed PCM


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def extract_audio(video_path: str, output_wav: str) -> str:
    """Extract audio from *video_path* and write a mono 16 kHz WAV to *output_wav*.

    Parameters
    ----------
    video_path:
        Absolute or relative path to the source video (mp4, mkv, mov, …).
    output_wav:
        Destination path for the extracted WAV file. Parent directory must exist.

    Returns
    -------
    str
        The *output_wav* path (passthrough for chaining).

    Raises
    ------
    FileNotFoundError
        If ffmpeg is not on PATH or *video_path* does not exist.
    RuntimeError
        If ffmpeg exits with a non-zero return code.
    """
    _check_ffmpeg()

    video_path = str(Path(video_path).resolve())
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_wav = str(Path(output_wav).resolve())

    cmd = [
        "ffmpeg",
        "-y",                        # overwrite output without asking
        "-i", video_path,            # input file
        "-vn",                       # drop video stream
        "-acodec", ENCODING,         # PCM 16-bit
        "-ar", str(SAMPLE_RATE),     # sample rate
        "-ac", str(CHANNELS),        # channels (mono)
        "-loglevel", "error",        # suppress verbose output
        output_wav,
    ]

    logger.debug("Running ffmpeg: %s", " ".join(cmd))

    ffmpeg_timeout = float(os.getenv("FFMPEG_TIMEOUT_SEC", "180"))
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=ffmpeg_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        # Best-effort: include what we have, and fail fast so the batch
        # continues with another influencer/video.
        raise RuntimeError(
            f"ffmpeg timed out after {ffmpeg_timeout}s for input={video_path}"
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (code {result.returncode}):\n{result.stderr}"
        )

    logger.info("Audio extracted → %s", output_wav)
    return output_wav


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _check_ffmpeg() -> None:
    """Raise *FileNotFoundError* if ffmpeg is not available on PATH."""
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError(
            "ffmpeg not found on PATH.  Install it from https://ffmpeg.org/download.html "
            "and ensure it is accessible in your system PATH."
        )
