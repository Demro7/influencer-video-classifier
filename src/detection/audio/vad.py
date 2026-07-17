"""
vad.py
======
Stage 4 – Voice Activity Detection via Silero VAD.

Wraps the Silero VAD model (loaded from ``torch.hub``) and provides a
chunk-level speech filtering API consumed by :pymod:`pipeline`.

The public class :class:`SileroVAD` analyses fixed-length audio chunks and
returns only those that contain a sufficient proportion of speech frames.

Usage::

    from src.detection.audio.vad import SileroVAD
    vad = SileroVAD(speech_threshold=0.5, min_speech_ratio=0.20)
    speech_chunks = vad.filter_chunks(chunks, sr=16000)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# Silero VAD operates on small fixed-size windows.
# The model supports 512 samples at 16 kHz (32 ms) as the smallest window.
_WINDOW_SAMPLES_16K: int = 512


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_device(device: Optional[str]) -> str:
    """Return the device string, defaulting to CUDA when available."""
    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


# ──────────────────────────────────────────────────────────────────────────────
# Public class
# ──────────────────────────────────────────────────────────────────────────────

class SileroVAD:
    """Silero VAD wrapper for chunk-level speech filtering.

    Parameters
    ----------
    speech_threshold:
        Probability threshold above which a single 32 ms window is
        considered speech.  Silero outputs values in ``[0, 1]``.
    min_speech_ratio:
        Minimum fraction of speech windows within a chunk for that chunk
        to be kept in the output of :meth:`filter_chunks`.
    device:
        ``"cpu"`` or ``"cuda"``.  ``None`` → auto-detect.
    """

    # torch.hub repo coordinates
    _REPO = "snakers4/silero-vad"
    _MODEL_NAME = "silero_vad"

    def __init__(
        self,
        speech_threshold: float = 0.5,
        min_speech_ratio: float = 0.20,
        device: Optional[str] = None,
    ) -> None:
        self.speech_threshold = speech_threshold
        self.min_speech_ratio = min_speech_ratio
        self.device = _resolve_device(device)

        self._model = self._load_model()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self) -> torch.nn.Module:
        """Download (or load from cache) the Silero VAD model via torch.hub."""
        logger.info(
            "Loading Silero VAD from torch.hub (%s) on %s …",
            self._REPO, self.device,
        )
        model, _utils = torch.hub.load(
            repo_or_dir=self._REPO,
            model=self._MODEL_NAME,
            trust_repo=True,
        )
        model = model.to(self.device)
        model.eval()
        logger.info("Silero VAD ready on %s.", self.device)
        return model

    # ── Core inference ────────────────────────────────────────────────────────

    @torch.no_grad()
    def _speech_ratio(
        self, chunk: torch.Tensor, sr: int
    ) -> float:
        """Compute the fraction of speech windows within a single chunk.

        Parameters
        ----------
        chunk:
            Audio tensor of shape ``(1, N)`` — a single chunk.
        sr:
            Sample rate in Hz (expected 16 000).

        Returns
        -------
        float
            Ratio of windows whose speech probability exceeds
            ``self.speech_threshold`` (0.0 – 1.0).
        """
        # Silero VAD expects a 1-D tensor
        audio = chunk.squeeze(0).to(self.device)      # (N,)
        total_samples = audio.shape[0]

        # Scale window size proportionally if sr != 16 000
        window_samples = int(_WINDOW_SAMPLES_16K * (sr / 16_000))
        if window_samples < 1:
            window_samples = _WINDOW_SAMPLES_16K

        n_windows = total_samples // window_samples
        if n_windows == 0:
            # Chunk shorter than a single window — run on the full chunk
            prob = self._model(audio.unsqueeze(0), sr).item()
            return 1.0 if prob >= self.speech_threshold else 0.0

        speech_windows = 0

        for i in range(n_windows):
            start = i * window_samples
            end = start + window_samples
            window = audio[start:end]
            prob = self._model(window, sr).item()
            if prob >= self.speech_threshold:
                speech_windows += 1

        ratio = speech_windows / n_windows

        return ratio

    # ── Public API (consumed by pipeline.py) ──────────────────────────────────

    def filter_chunks(
        self,
        chunks: list[torch.Tensor],
        sr: int = 16_000,
    ) -> list[tuple[int, torch.Tensor, float]]:
        """Analyse chunks and return those that contain speech.

        Parameters
        ----------
        chunks:
            List of ``(1, N)`` float32 tensors (from ``chunking.chunk_waveform``).
        sr:
            Sample rate in Hz.

        Returns
        -------
        list[tuple[int, torch.Tensor, float]]
            Each element is ``(original_index, chunk, vad_speech_ratio)``
            for chunks whose speech ratio ≥ ``self.min_speech_ratio``.

            ``pipeline.py`` iterates these tuples as::

                for idx, _chunk, ratio in vad_results:
                    ...
        """
        if not chunks:
            return []

        # Reset model state between calls (Silero VAD is stateful / streaming)
        self._model.reset_states()

        results: list[tuple[int, torch.Tensor, float]] = []
        speech_count = 0

        for i, chunk in enumerate(chunks):
            ratio = self._speech_ratio(chunk, sr)

            if ratio >= self.min_speech_ratio:
                results.append((i, chunk, ratio))
                speech_count += 1

        logger.info(
            "VAD: %d / %d chunks contain speech (threshold=%.2f, min_ratio=%.2f)",
            speech_count, len(chunks),
            self.speech_threshold, self.min_speech_ratio,
        )

        return results
