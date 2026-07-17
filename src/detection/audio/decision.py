"""
decision.py
===========
Stage 8 – Decision Logic.

Converts VideoFeatures into a final label + confidence score.

Decision rules (tunable via thresholds):
-----------------------------------------
SPEAKING when ALL of:
  1. speech_ratio  >= SPEECH_RATIO_MIN      (enough speech chunks)
  2. mean_vad_ratio >= VAD_RATIO_MIN         (VAD corroborates)
  3. max_speech_score >= SPEECH_SCORE_MIN    (at least one strong speech chunk)
  4. music_ratio  <= MUSIC_RATIO_MAX         (not dominated by music)

NOT_SPEAKING otherwise.

Confidence is a sigmoid-shaped blend of the four signal strengths.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from .features import VideoFeatures

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Default thresholds (tune via PipelineConfig)
# ──────────────────────────────────────────────────────────────────────────────

SPEECH_RATIO_MIN:  float = 0.25   # ≥25 % of chunks must be speech candidates
VAD_RATIO_MIN:     float = 0.10   # mean VAD ratio across all chunks
SPEECH_SCORE_MIN:  float = 0.20   # max chunk-level PANN speech score
MUSIC_RATIO_MAX:   float = 0.60   # if >60 % of chunks are pure music → not speaking

LABEL_SPEAKING     = "speaking"
LABEL_NOT_SPEAKING = "not_speaking"


@dataclass
class DecisionResult:
    """Output of the decision stage."""
    label: str            # "speaking" | "not_speaking"
    confidence: float     # [0, 1]
    speech_ratio: float
    music_ratio: float
    # Debug details
    passed_speech_ratio:  bool
    passed_vad_ratio:     bool
    passed_speech_score:  bool
    passed_music_gate:    bool

    def to_dict(self) -> dict:
        return {
            "label":        self.label,
            "confidence":   round(self.confidence, 4),
            "speech_ratio": round(self.speech_ratio, 4),
            "music_ratio":  round(self.music_ratio, 4),
        }

    def __str__(self) -> str:
        return (
            f"[{self.label.upper()}] confidence={self.confidence:.3f} "
            f"speech_ratio={self.speech_ratio:.3f} music_ratio={self.music_ratio:.3f}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def decide(
    vf: VideoFeatures,
    speech_ratio_min:  float = SPEECH_RATIO_MIN,
    vad_ratio_min:     float = VAD_RATIO_MIN,
    speech_score_min:  float = SPEECH_SCORE_MIN,
    music_ratio_max:   float = MUSIC_RATIO_MAX,
) -> DecisionResult:
    """Apply threshold rules to VideoFeatures and return a DecisionResult.

    Parameters
    ----------
    vf:
        Aggregated video-level features from features.aggregate_features().
    speech_ratio_min, vad_ratio_min, speech_score_min, music_ratio_max:
        Tunable thresholds – see module docstring.

    Returns
    -------
    DecisionResult
    """
    # ── Gate checks ──────────────────────────────────────────────────────────
    p_speech_ratio  = vf.speech_ratio  >= speech_ratio_min
    p_vad_ratio     = vf.mean_vad_ratio >= vad_ratio_min
    p_speech_score  = vf.max_speech_score >= speech_score_min
    p_music_gate    = vf.music_ratio <= music_ratio_max

    is_speaking = all([p_speech_ratio, p_vad_ratio, p_speech_score, p_music_gate])

    # ── Confidence: geometric mean of how far above/below each threshold ─────
    confidence = _compute_confidence(
        vf=vf,
        is_speaking=is_speaking,
        speech_ratio_min=speech_ratio_min,
        vad_ratio_min=vad_ratio_min,
        speech_score_min=speech_score_min,
        music_ratio_max=music_ratio_max,
    )

    result = DecisionResult(
        label=LABEL_SPEAKING if is_speaking else LABEL_NOT_SPEAKING,
        confidence=confidence,
        speech_ratio=vf.speech_ratio,
        music_ratio=vf.music_ratio,
        passed_speech_ratio=p_speech_ratio,
        passed_vad_ratio=p_vad_ratio,
        passed_speech_score=p_speech_score,
        passed_music_gate=p_music_gate,
    )

    logger.info(
        "Decision: %s (conf=%.3f) gates=[speech=%s vad=%s score=%s music=%s]",
        result.label, result.confidence,
        p_speech_ratio, p_vad_ratio, p_speech_score, p_music_gate,
    )
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Confidence computation
# ──────────────────────────────────────────────────────────────────────────────

def _compute_confidence(
    vf: VideoFeatures,
    is_speaking: bool,
    speech_ratio_min: float,
    vad_ratio_min: float,
    speech_score_min: float,
    music_ratio_max: float,
) -> float:
    """Sigmoid-blended confidence in [0.5, 1.0] range.

    The idea: each signal is normalised relative to its threshold so that a
    value *at* the threshold maps to 0.5 and extreme values approach 1.0.
    All four signals are averaged and clamped.
    """
    def _sig(x: float, threshold: float, k: float = 8.0) -> float:
        """Sigmoid centred on threshold, returns (0, 1)."""
        return 1.0 / (1.0 + math.exp(-k * (x - threshold)))

    signals = [
        _sig(vf.speech_ratio,       speech_ratio_min),
        _sig(vf.mean_vad_ratio,     vad_ratio_min),
        _sig(vf.max_speech_score,   speech_score_min),
        _sig(music_ratio_max - vf.music_ratio, 0.0),  # inverted: low music → high sig
    ]

    raw = sum(signals) / len(signals)

    # Flip to represent confidence in the *actual decision*.
    if not is_speaking:
        raw = 1.0 - raw

    return round(max(0.0, min(1.0, raw)), 4)
