"""
chunking.py
===========
Stage 3 – Chunking.

Splits a waveform tensor into fixed-length segments with optional overlap.
Short audio is zero-padded to fill at least one complete chunk.

Usage::

    from your_pipeline.audio.chunking import chunk_waveform
    chunks = chunk_waveform(waveform, sr=16000, chunk_sec=2.0, hop_sec=1.0)
"""

from __future__ import annotations

import logging
import math

import torch

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def chunk_waveform(
    waveform: torch.Tensor,
    sr: int = 16_000,
    chunk_sec: float = 2.0,
    hop_sec: float | None = None,
) -> list[torch.Tensor]:
    """Split *waveform* into fixed-length chunks.

    Parameters
    ----------
    waveform:
        Shape ``(1, N)`` float32 tensor.
    sr:
        Sample rate in Hz.
    chunk_sec:
        Length of each chunk in seconds.
    hop_sec:
        Stride between chunk starts (seconds).  Defaults to *chunk_sec*
        (non-overlapping).  Set to ``chunk_sec / 2`` for 50 % overlap.

    Returns
    -------
    list[torch.Tensor]
        Each element has shape ``(1, chunk_samples)``; the last chunk is
        zero-padded if the waveform does not evenly divide.
    """
    if hop_sec is None:
        hop_sec = chunk_sec

    chunk_samples = int(chunk_sec * sr)
    hop_samples = int(hop_sec * sr)
    total_samples = waveform.shape[-1]

    if total_samples < chunk_samples:
        # Pad short audio to exactly one chunk
        pad = chunk_samples - total_samples
        waveform = torch.nn.functional.pad(waveform, (0, pad))
        logger.debug("Short audio padded by %d samples", pad)
        total_samples = chunk_samples

    starts = list(range(0, total_samples - chunk_samples + 1, hop_samples))
    # Always include a chunk anchored at the very end
    last_start = total_samples - chunk_samples
    if starts and starts[-1] != last_start:
        starts.append(last_start)

    chunks: list[torch.Tensor] = []
    for s in starts:
        chunk = waveform[:, s : s + chunk_samples]
        if chunk.shape[-1] < chunk_samples:
            pad = chunk_samples - chunk.shape[-1]
            chunk = torch.nn.functional.pad(chunk, (0, pad))
        chunks.append(chunk)

    logger.debug(
        "Chunked %d samples → %d chunks (%.1f s each, hop %.1f s)",
        total_samples,
        len(chunks),
        chunk_sec,
        hop_sec,
    )
    return chunks
