"""
preprocess.py
=============
Stage 2 – Preprocessing.

Loads a WAV file into a normalised float32 tensor ready for chunking.

Responsibilities:
- Load audio via torchaudio (fallback: soundfile)
- Resample if needed (should already be 16 kHz from extract.py)
- Peak-normalise to [-1, 1]
- Trim leading/trailing silence (optional, configurable)

Usage::

    from your_pipeline.audio.preprocess import load_and_normalise
    waveform, sr = load_and_normalise("audio.wav")
"""
from __future__ import annotations

import logging

import torch
import torchaudio
logger = logging.getLogger(__name__)

TARGET_SR: int = 16_000


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def load_and_normalise(
    wav_path: str,
    target_sr: int = TARGET_SR,
    trim_silence: bool = False,
) -> tuple[torch.Tensor, int]:
    """Load *wav_path* and return a peak-normalised mono waveform tensor.

    Parameters
    ----------
    wav_path:
        Path to a WAV file (any sample rate).
    target_sr:
        Desired output sample rate. Resampling applied if needed.
    trim_silence:
        If True, strip leading/trailing near-zero samples (threshold –40 dBFS).

    Returns
    -------
    waveform : torch.Tensor
        Shape ``(1, N)`` – float32, values in ``[-1, 1]``.
    sample_rate : int
        Actual sample rate (always *target_sr* after optional resampling).
    """
    try:
        waveform, sr = torchaudio.load(wav_path)           # (C, N)
    except Exception as exc:
        logger.warning("Failed to load audio from %s: %s -- returning empty waveform", wav_path, exc)
        print(f"[Audio Debug] LOAD FAILED: {wav_path} | error={exc}")
        return torch.zeros(1, 0, dtype=torch.float32), target_sr

    # Guard against invalid sample rate (e.g. Snapchat videos with sr=0)
    if sr <= 0:
        logger.warning("Invalid sample rate %d from %s -- returning empty waveform", sr, wav_path)
        print(f"[Audio Debug] INVALID SR={sr}: {wav_path}")
        return torch.zeros(1, 0, dtype=torch.float32), target_sr

    # ── Downmix to mono ─────────────────────────────────────────────────────
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # (1, N)

    # ── Resample if necessary ────────────────────────────────────────────────
    if sr != target_sr:
        try:
            logger.debug("Resampling %d Hz -> %d Hz", sr, target_sr)
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr, new_freq=target_sr
            )
            waveform = resampler(waveform)
            sr = target_sr
        except Exception as exc:
            logger.warning("Resampling failed for %s (%d Hz -> %d Hz): %s", wav_path, sr, target_sr, exc)
            print(f"[Audio Debug] RESAMPLE FAILED: {wav_path} | sr={sr} | error={exc}")
            return torch.zeros(1, 0, dtype=torch.float32), target_sr

    # ── Optional silence trimming ────────────────────────────────────────────
    if trim_silence:
        waveform = _trim_silence(waveform, sr)

    # ── Peak normalisation ───────────────────────────────────────────────────
    peak = waveform.abs().max()
    if peak > 1e-6:
        waveform = waveform / peak

    logger.debug(
        "Loaded audio: %.2f s @ %d Hz (shape=%s)",
        waveform.shape[-1] / sr,
        sr,
        tuple(waveform.shape),
    )
    return waveform, sr


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _trim_silence(
    waveform: torch.Tensor,
    sr: int,
    threshold_db: float = -40.0,
) -> torch.Tensor:
    """Remove leading/trailing samples below *threshold_db* dBFS."""
    threshold_linear = 10 ** (threshold_db / 20.0)
    mask = waveform.abs().squeeze(0) > threshold_linear
    indices = mask.nonzero(as_tuple=False)
    if indices.numel() == 0:
        return waveform
    first = int(indices[0].item())
    last = int(indices[-1].item()) + 1
    logger.debug("Trimmed silence: kept samples [%d, %d)", first, last)
    return waveform[:, first:last]
