"""
features.py
===========
Stage 6 – Feature Engineering.

Combines VAD ratios and PANN scores from each chunk into a unified feature
dict per chunk, then aggregates them into video-level statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ChunkFeatures:
    """Feature vector for a single audio chunk."""
    chunk_index: int
    vad_speech_ratio: float
    speech_score: float
    music_score: float
    singing_score: float
    vocal_music_score: float
    _speech_pann_thresh: float = field(default=0.20, repr=False)
    _music_pann_thresh: float = field(default=0.25, repr=False)
    is_speech_candidate: bool = field(init=False)
    is_music_candidate: bool = field(init=False)

    def __post_init__(self) -> None:
        self.is_speech_candidate = (
            self.vad_speech_ratio >= 0.01
            and self.speech_score >= self._speech_pann_thresh
        )
        self.is_music_candidate = (
            (self.music_score >= self._music_pann_thresh
             or self.singing_score >= self._music_pann_thresh
             or self.vocal_music_score >= self._music_pann_thresh)
            and self.speech_score < 0.50
        )


@dataclass
class VideoFeatures:
    """Aggregated video-level feature summary."""
    total_chunks: int
    speech_chunks: int
    music_chunks: int
    speech_ratio: float
    music_ratio: float
    singing_ratio: float
    vocal_music_ratio: float
    mean_speech_score: float
    mean_music_score: float
    mean_singing_score: float
    mean_vocal_music_score: float
    mean_vad_ratio: float
    max_speech_score: float
    max_music_score: float
    audio_status: str = ""
    evidence: str = ""


def build_chunk_features(
    chunk_index: int,
    vad_speech_ratio: float,
    pann_scores: dict[str, Any],
    speech_pann_thresh: float = 0.20,
    music_pann_thresh: float = 0.25,
) -> ChunkFeatures:
    """Construct a ChunkFeatures from raw VAD and PANN outputs."""
    cf = ChunkFeatures(
        chunk_index=chunk_index,
        vad_speech_ratio=vad_speech_ratio,
        speech_score=pann_scores["speech_score"],
        music_score=pann_scores["music_score"],
        singing_score=pann_scores["singing_score"],
        vocal_music_score=pann_scores.get("vocal_music_score", 0.0),
        _speech_pann_thresh=speech_pann_thresh,
        _music_pann_thresh=music_pann_thresh,
    )
    logger.debug(
        "Chunk %03d → vad=%.3f speech=%.3f music=%.3f singing=%.3f vocal_music=%.3f → cands=(%s,%s)",
        chunk_index, cf.vad_speech_ratio, cf.speech_score,
        cf.music_score, cf.singing_score, cf.vocal_music_score,
        cf.is_speech_candidate, cf.is_music_candidate,
    )
    return cf


def aggregate_features(chunk_features: list[ChunkFeatures]) -> VideoFeatures:
    """Aggregate per-chunk features into a single VideoFeatures."""
    if not chunk_features:
        return VideoFeatures(
            total_chunks=0, speech_chunks=0, music_chunks=0,
            speech_ratio=0.0, music_ratio=0.0, singing_ratio=0.0,
            vocal_music_ratio=0.0, mean_vocal_music_score=0.0,
            mean_speech_score=0.0, mean_music_score=0.0,
            mean_singing_score=0.0, mean_vad_ratio=0.0,
            max_speech_score=0.0, max_music_score=0.0,
        )

    n = len(chunk_features)
    speech_scores      = np.array([cf.speech_score  for cf in chunk_features])
    music_scores       = np.array([cf.music_score   for cf in chunk_features])
    singing_scores     = np.array([cf.singing_score for cf in chunk_features])
    vocal_music_scores = np.array([cf.vocal_music_score for cf in chunk_features])
    vad_ratios         = np.array([cf.vad_speech_ratio for cf in chunk_features])

    # Implement size 3 sliding window moving average on speech_scores
    if len(speech_scores) >= 3:
        padded = np.pad(speech_scores, (1, 1), mode='edge')
        smoothed_speech_scores = np.convolve(padded, np.ones(3)/3, mode='valid')
    else:
        smoothed_speech_scores = speech_scores.copy()

    # Recalculate speech_chunks using smoothed scores
    speech_chunks = 0
    for i, cf in enumerate(chunk_features):
        is_speech = (
            cf.vad_speech_ratio >= 0.01
            and smoothed_speech_scores[i] >= cf._speech_pann_thresh
        )
        if is_speech:
            speech_chunks += 1

    music_chunks  = sum(1 for cf in chunk_features if cf.is_music_candidate)

    mean_speech_score = float(speech_scores.mean())
    speech_ratio = speech_chunks / n
    if mean_speech_score < 0.01:
        speech_ratio = 0.0

    vf = VideoFeatures(
        total_chunks=n,
        speech_chunks=speech_chunks,
        music_chunks=music_chunks,
        speech_ratio=speech_ratio,
        music_ratio=music_chunks / n,
        singing_ratio=float((singing_scores >= 0.25).sum()) / n,
        vocal_music_ratio=float((vocal_music_scores >= 0.25).sum()) / n,
        mean_vocal_music_score=float(vocal_music_scores.mean()),
        mean_speech_score=mean_speech_score,
        mean_music_score=float(music_scores.mean()),
        mean_singing_score=float(singing_scores.mean()),
        mean_vad_ratio=float(vad_ratios.mean()),
        max_speech_score=float(speech_scores.max()),
        max_music_score=float(music_scores.max()),
    )
    logger.info(
        "VideoFeatures: speech_ratio=%.3f music_ratio=%.3f mean_speech=%.3f vad=%.3f vocal_music_ratio=%.3f",
        vf.speech_ratio, vf.music_ratio, vf.mean_speech_score, vf.mean_vad_ratio, vf.vocal_music_ratio,
    )
    return vf
