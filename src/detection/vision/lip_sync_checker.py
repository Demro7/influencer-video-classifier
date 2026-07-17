"""
lip_sync_checker.py — Determine whether lip movements are in sync with audio.

Uses **MediaPipe Face Mesh** for lip-landmark extraction (since YOLOv11-face
does not provide landmarks) and correlates a lip-movement time-series with
an audio-energy time-series to produce a synchronisation score.

Approach
--------
1. **Lip landmarks** — MediaPipe Face Mesh returns 468 facial landmarks per
   frame.  We compute the *Mouth Aspect Ratio* (MAR) from inner-lip
   landmarks and derive a **lip-movement signal** from frame-to-frame
   MAR deltas.
2. **Audio energy** — The audio track is extracted from the video and RMS
   energy is computed in short windows aligned to the same timestamps as
   the sampled frames.
3. **Correlation** — Pearson correlation between the lip-movement signal
   and the audio-energy signal yields the raw synchronisation metric.
   A high positive correlation means lips open / close *when* the voice is
   active → the person is actually speaking.
4. **Score mapping** — The raw correlation is transformed to a ``[0.0, 1.0]``
   score with heuristic adjustments for edge cases (no movement, no audio,
   very short clips).

Output contract
---------------
* ``lip_sync_score(video_path, …)`` → ``float``  (simple API, 0.0 – 1.0)
* ``lip_sync_detailed(video_path, …)`` → ``LipSyncResult``  (rich metadata)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# MediaPipe for face-mesh landmark extraction.
import mediapipe as mp

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
# Frames per second to sample for lip analysis.  Higher than face_detector's
# 1 fps because lip movements are fast (phoneme-level).
DEFAULT_ANALYSIS_FPS: float = 5.0

# RMS window size in milliseconds — centred on each frame timestamp.
DEFAULT_AUDIO_WINDOW_MS: int = 80

# Minimum number of analysed frames for a result to be considered reliable.
MIN_FRAMES_FOR_RESULT: int = 4

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh — lip landmark indices
# ---------------------------------------------------------------------------
# Inner-lip vertical reference pairs  (upper → lower).
# Using three pairs for a robust average MAR.
UPPER_LIP_IDS: List[int] = [82, 13, 312]
LOWER_LIP_IDS: List[int] = [87, 14, 317]
# Mouth corners for the horizontal reference.
LEFT_CORNER_ID: int = 78
RIGHT_CORNER_ID: int = 308


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class LipSyncResult:
    """Rich result returned by ``lip_sync_detailed``.

    Attributes
    ----------
    lip_sync_score : float
        Final synchronisation score in ``[0.0, 1.0]``.
    confidence : float
        Estimate of how trustworthy the score is (``[0.0, 1.0]``).
    frames_analysed : int
        Number of frames where MediaPipe successfully extracted lip landmarks.
    lip_movement_mean : float
        Mean absolute frame-to-frame change in MAR.
    audio_energy_mean : float
        Mean RMS audio energy across sampled windows.
    raw_correlation : float
        Pearson *r* between lip-movement and audio-energy signals before
        any mapping / clamping.
    """

    lip_sync_score: float
    confidence: float
    frames_analysed: int
    lip_movement_mean: float
    audio_energy_mean: float
    raw_correlation: float
    is_static_face: bool = False
    landmark_crop_attempted: bool = False
    landmark_crop_success_frames: int = 0
    landmark_full_frame_fallback_frames: int = 0
    landmark_failed_frames: int = 0
    landmark_frames: int = 0
    landmark_required_frames: int = 0
    mediapipe_success_source: str = "none"
    crop_landmark_frames: int = 0
    full_frame_fallback_landmark_frames: int = 0
    mediapipe_crop_too_small_count: int = 0
    mediapipe_upscaled_crop_used_count: int = 0
    mediapipe_full_frame_fallback_used_count: int = 0


# ---------------------------------------------------------------------------
# MediaPipe Face Mesh wrapper
# ---------------------------------------------------------------------------
def compute_mar_from_landmarks(results, image_shape: Tuple[int, int]) -> Optional[float]:
    if not results or not results.face_landmarks:
        return None

    landmarks = results.face_landmarks[0]
    h, w = image_shape[:2]

    def _px(idx: int) -> np.ndarray:
        lm = landmarks[idx]
        return np.array([lm.x * w, lm.y * h])

    # Vertical distances (upper → lower lip).
    vert_dists = [
        float(np.linalg.norm(_px(u) - _px(l)))
        for u, l in zip(UPPER_LIP_IDS, LOWER_LIP_IDS)
    ]

    # Horizontal distance (corner → corner).
    horiz_dist = float(np.linalg.norm(
        _px(LEFT_CORNER_ID) - _px(RIGHT_CORNER_ID)
    ))

    if horiz_dist < 1e-6:
        return None

    mar = sum(vert_dists) / (len(vert_dists) * horiz_dist)
    return mar


class _LipAnalyser:
    """Thin wrapper around MediaPipe Face Mesh for MAR computation."""

    def __init__(self) -> None:
        from .face_validation import get_mediapipe_landmarker
        self._face_mesh = get_mediapipe_landmarker()

    # ------------------------------------------------------------------
    def compute_mar(self, frame_rgb: np.ndarray) -> Optional[float]:
        """Return the Mouth Aspect Ratio for *frame_rgb*, or ``None``."""
        from .face_validation import detect_landmarks_trials
        results, shape_used = detect_landmarks_trials(frame_rgb)
        if not results:
            return None
        return compute_mar_from_landmarks(results, shape_used)

    # ------------------------------------------------------------------
    def close(self) -> None:
        """Release MediaPipe resources."""
        pass


# ---------------------------------------------------------------------------
# Audio energy extraction
# ---------------------------------------------------------------------------
def _extract_audio_array(video_path: str) -> Tuple[np.ndarray, int]:
    """Return ``(mono_samples, sample_rate)`` from the video's audio track.

    Uses moviepy for extraction.  Returns an empty array and ``sr = 0`` if
    the video has no audio track.
    """
    # moviepy 2.x changed its public import path.
    try:
        from moviepy import VideoFileClip          # moviepy >= 2.0
    except ImportError:
        from moviepy.editor import VideoFileClip   # moviepy 1.x

    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        logger.warning("Video has no audio track: %s", video_path)
        return np.array([], dtype=np.float32), 0

    sr: int = clip.audio.fps
    audio = clip.audio.to_soundarray(fps=sr).astype(np.float32)
    clip.close()

    # Convert to mono by averaging channels.
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    return audio, sr


def _rms_at_timestamps(
    audio: np.ndarray,
    sr: int,
    timestamps_sec: List[float],
    window_ms: int = DEFAULT_AUDIO_WINDOW_MS,
) -> np.ndarray:
    """Compute RMS energy in a window centred on each timestamp.

    Parameters
    ----------
    audio : np.ndarray
        Mono audio samples.
    sr : int
        Sample rate.
    timestamps_sec : list[float]
        Timestamps (in seconds) at which to measure energy.
    window_ms : int
        Window width in milliseconds.

    Returns
    -------
    np.ndarray
        Array of RMS values, same length as *timestamps_sec*.
    """
    if len(audio) == 0 or sr == 0:
        return np.zeros(len(timestamps_sec), dtype=np.float32)

    half_win = int(sr * window_ms / 2000)
    energies = np.empty(len(timestamps_sec), dtype=np.float32)

    for i, t in enumerate(timestamps_sec):
        centre = int(t * sr)
        lo = max(0, centre - half_win)
        hi = min(len(audio), centre + half_win)
        if lo >= hi:
            energies[i] = 0.0
        else:
            energies[i] = float(np.sqrt(np.mean(audio[lo:hi] ** 2)))

    return energies


# ---------------------------------------------------------------------------
# Frame sampling helpers
# ---------------------------------------------------------------------------
def _sample_indices_for_lip_analysis(
    video_fps: float,
    total_frames: int,
    analysis_fps: float,
    face_frame_indices: Optional[List[int]] = None,
) -> List[int]:
    """Decide which frames to analyse for lip sync.

    If *face_frame_indices* is provided the analysis is restricted to the
    temporal region that contains faces (± 0.5 s margin), sampled at
    *analysis_fps*.  Otherwise the entire video is sampled.
    """
    if video_fps <= 0 or total_frames <= 0:
        return []

    if face_frame_indices and len(face_frame_indices) > 0:
        # Restrict to the temporal range with detected faces ± margin.
        margin_frames = int(video_fps * 0.5)
        lo = max(0, min(face_frame_indices) - margin_frames)
        hi = min(total_frames - 1, max(face_frame_indices) + margin_frames)
    else:
        lo, hi = 0, total_frames - 1

    duration_frames = hi - lo + 1
    duration_sec = duration_frames / video_fps
    n_samples = max(1, int(math.ceil(duration_sec * analysis_fps)))
    step = duration_frames / n_samples

    indices: List[int] = []
    seen: set[int] = set()
    for i in range(n_samples):
        idx = lo + min(int(i * step), duration_frames - 1)
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


# ---------------------------------------------------------------------------
# Correlation & score mapping
# ---------------------------------------------------------------------------
def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation coefficient, returning 0.0 on degenerate input."""
    if len(x) < 3 or len(y) < 3:
        return 0.0
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _map_to_score(
    raw_r: float,
    lip_movement_mean: float,
    audio_energy_mean: float,
) -> Tuple[float, float]:
    """Map raw Pearson *r* and signal statistics to ``(score, confidence)``.

    Returns
    -------
    tuple[float, float]
        ``(lip_sync_score, confidence)`` both in ``[0.0, 1.0]``.
    """
    # ------------------------------------------------------------------
    # Edge case: no meaningful lip movement → person is NOT speaking.
    # ------------------------------------------------------------------
    if lip_movement_mean < 0.002:
        return 0.0, 0.7

    # ------------------------------------------------------------------
    # Edge case: no meaningful audio energy → silent video / muted.
    # ------------------------------------------------------------------
    if audio_energy_mean < 0.005:
        return 0.0, 0.5

    # ------------------------------------------------------------------
    # Map Pearson r → score.
    # r ∈ [-1, 1].  We want:
    #   r ≥ 0.5  → clearly in sync     → score ~0.8 – 1.0
    #   r ~ 0.2  → ambiguous            → score ~0.4 – 0.6
    #   r ≤ 0.0  → not in sync at all   → score ~0.0 – 0.2
    # Using a sigmoid-ish linear ramp with clamp.
    # ------------------------------------------------------------------
    score = (raw_r + 0.1) / 0.8   # maps r=-0.1→0, r=0.7→1.0
    score = max(0.0, min(1.0, score))

    # Confidence is higher when we have clear signals.
    variance_quality = min(1.0, lip_movement_mean / 0.02)  # saturates at 0.02
    confidence = 0.5 + 0.5 * variance_quality

    return round(score, 4), round(confidence, 4)


def _video_id_from_path(video_path: str) -> str:
    """Derive a video identifier from a file path or URL."""
    import os
    basename = os.path.basename(video_path)
    name, _ = os.path.splitext(basename)
    return name


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def lip_sync_detailed(
    video_path: str,
    face_frame_indices: Optional[List[int]] = None,
    face_bboxes: Optional[List[List[float]]] = None,
    *,
    analysis_fps: float = DEFAULT_ANALYSIS_FPS,
    audio_window_ms: int = DEFAULT_AUDIO_WINDOW_MS,
) -> LipSyncResult:
    """Analyse *video_path* and return a rich lip-sync result.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    face_frame_indices : list[int] | None
        0-based frame indices where a face was detected by the upstream
        detector.  Used to restrict analysis to the relevant temporal region.
        If ``None``, the entire video is analysed.
    face_bboxes : list[list[float]] | None
        Bounding boxes corresponding to face_frame_indices.
    analysis_fps : float
        Frames per second to sample for lip-landmark extraction.
    audio_window_ms : int
        RMS window width in milliseconds.

    Returns
    -------
    LipSyncResult
    """
    # ------------------------------------------------------------------
    # 1.  Open video and decide which frames to analyse.
    # ------------------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))

    sample_indices = _sample_indices_for_lip_analysis(
        video_fps, total_frames, analysis_fps, face_frame_indices,
    )

    landmark_crop_attempted = face_bboxes is not None and len(face_bboxes) > 0
    landmark_crop_success_frames = 0
    landmark_full_frame_fallback_frames = 0
    landmark_failed_frames = 0
    landmark_frames = 0
    landmark_required_frames = len(sample_indices)
    mediapipe_crop_too_small_count = 0
    mediapipe_upscaled_crop_used_count = 0
    mediapipe_full_frame_fallback_used_count = 0

    # ------------------------------------------------------------------
    # 2.  Extract MAR for each sampled frame via MediaPipe.
    # ------------------------------------------------------------------
    mar_values: List[float] = []
    timestamps: List[float] = []

    bbox_map = {}
    if face_frame_indices and face_bboxes:
        for f_idx, bbox in zip(face_frame_indices, face_bboxes):
            bbox_map[f_idx] = bbox

    from .face_validation import validate_face_with_mediapipe, save_debug_mediapipe_frame
    
    saved_debug_count = 0
    video_id = _video_id_from_path(video_path)

    try:
        for idx in sample_indices:
            bbox = bbox_map.get(idx)
            if bbox is None:
                landmark_failed_frames += 1
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                landmark_failed_frames += 1
                continue

            results, shape_used, source_used, crop_bgr, crop_info = validate_face_with_mediapipe(frame_bgr, bbox)

            detected_faces = len(results.face_landmarks) if results and results.face_landmarks else 0
            landmark_cnt = len(results.face_landmarks[0]) if detected_faces > 0 else 0
            crop_failed_flag = (source_used != "crop")
            full_frame_attempted_flag = bool(crop_info.get("full_frame_fallback_used"))
            full_frame_succeeded_flag = (source_used == "full_frame")
            shape_str = f"{shape_used[1]}x{shape_used[0]}" if shape_used else "None"

            logger.info(
                "MEDIAPIPE_LANDMARK_DIAGNOSTIC frame_index=%d input_type=%s shape=%s crop_failed=%s full_frame_attempted=%s full_frame_succeeded=%s landmark_count=%d",
                idx, source_used, shape_str, crop_failed_flag, full_frame_attempted_flag, full_frame_succeeded_flag, landmark_cnt
            )
            print(
                f"MEDIAPIPE_LANDMARK_DIAGNOSTIC frame_index={idx} input_type={source_used} shape={shape_str} crop_failed={crop_failed_flag} full_frame_attempted={full_frame_attempted_flag} full_frame_succeeded={full_frame_succeeded_flag} landmark_count={landmark_cnt}"
            )

            if crop_info.get("crop_too_small"):
                mediapipe_crop_too_small_count += 1
            if crop_info.get("upscaled_crop_used"):
                mediapipe_upscaled_crop_used_count += 1
            if crop_info.get("full_frame_fallback_used"):
                mediapipe_full_frame_fallback_used_count += 1

            if saved_debug_count < 5 and (source_used != "failed" or crop_bgr is not None):
                save_debug_mediapipe_frame(video_id, saved_debug_count, frame_bgr, crop_bgr)
                saved_debug_count += 1

            mar = None
            if source_used == "crop":
                landmark_crop_success_frames += 1
                mar = compute_mar_from_landmarks(results, shape_used)
            elif source_used == "full_frame":
                landmark_full_frame_fallback_frames += 1
                mar = compute_mar_from_landmarks(results, shape_used)
            else:
                landmark_failed_frames += 1

            if mar is not None:
                mar_values.append(mar)
                ts = idx / video_fps if video_fps > 0 else 0.0
                timestamps.append(round(ts, 4))
                landmark_frames += 1
    finally:
        cap.release()

    # Summarize success source
    if landmark_crop_success_frames > 0 and landmark_full_frame_fallback_frames == 0:
        mediapipe_success_source = "crop"
    elif landmark_full_frame_fallback_frames > 0 and landmark_crop_success_frames == 0:
        mediapipe_success_source = "full_frame"
    elif landmark_crop_success_frames > 0 and landmark_full_frame_fallback_frames > 0:
        mediapipe_success_source = "mixed"
    else:
        mediapipe_success_source = "none"

    frames_analysed = len(mar_values)
    if frames_analysed < 3:
        logger.warning(
            "MediaPipe returned landmarks for only %d frames. Returning -1.0 (UNCLEAR).",
            frames_analysed,
        )
        return LipSyncResult(
            lip_sync_score=-1.0, confidence=0.0,
            frames_analysed=frames_analysed,
            lip_movement_mean=0.0, audio_energy_mean=0.0, raw_correlation=0.0,
            is_static_face=False,
            landmark_crop_attempted=landmark_crop_attempted,
            landmark_crop_success_frames=landmark_crop_success_frames,
            landmark_full_frame_fallback_frames=landmark_full_frame_fallback_frames,
            landmark_failed_frames=landmark_failed_frames,
            landmark_frames=landmark_frames,
            landmark_required_frames=landmark_required_frames,
            mediapipe_success_source=mediapipe_success_source,
            crop_landmark_frames=landmark_crop_success_frames,
            full_frame_fallback_landmark_frames=landmark_full_frame_fallback_frames,
            mediapipe_crop_too_small_count=mediapipe_crop_too_small_count,
            mediapipe_upscaled_crop_used_count=mediapipe_upscaled_crop_used_count,
            mediapipe_full_frame_fallback_used_count=mediapipe_full_frame_fallback_used_count,
        )

    # ------------------------------------------------------------------
    # 3.  Compute lip-movement signal (|ΔMAR| between consecutive frames).
    # ------------------------------------------------------------------
    mar_arr = np.array(mar_values, dtype=np.float64)
    lip_movement = np.abs(np.diff(mar_arr))          # length = N-1
    movement_timestamps = timestamps[1:]             # align with diffs

    lip_movement_mean = float(np.mean(lip_movement))
    logger.debug("Lip-movement mean: %.5f  (N=%d)", lip_movement_mean, len(lip_movement))

    # ------------------------------------------------------------------
    # 4.  Extract audio energy at matching timestamps.
    # ------------------------------------------------------------------
    audio, sr = _extract_audio_array(video_path)
    audio_energy = _rms_at_timestamps(
        audio, sr, movement_timestamps, window_ms=audio_window_ms,
    )
    audio_energy_mean = float(np.mean(audio_energy))
    logger.debug("Audio-energy mean: %.5f", audio_energy_mean)

    # ------------------------------------------------------------------
    # 5.  Correlate and map to final score.
    # ------------------------------------------------------------------
    raw_r = _pearson(lip_movement, audio_energy)
    logger.info("Raw Pearson r: %.4f", raw_r)

    is_static_face = False
    if lip_movement_mean < 0.002:
        score = 0.0
        confidence = 0.7
        is_static_face = True
    else:
        score, confidence = _map_to_score(raw_r, lip_movement_mean, audio_energy_mean)
        is_static_face = False

    return LipSyncResult(
        lip_sync_score=score,
        confidence=confidence,
        frames_analysed=frames_analysed,
        lip_movement_mean=round(lip_movement_mean, 6),
        audio_energy_mean=round(audio_energy_mean, 6),
        raw_correlation=round(raw_r, 4),
        is_static_face=is_static_face,
        landmark_crop_attempted=landmark_crop_attempted,
        landmark_crop_success_frames=landmark_crop_success_frames,
        landmark_full_frame_fallback_frames=landmark_full_frame_fallback_frames,
        landmark_failed_frames=landmark_failed_frames,
        landmark_frames=landmark_frames,
        landmark_required_frames=landmark_required_frames,
        mediapipe_success_source=mediapipe_success_source,
        crop_landmark_frames=landmark_crop_success_frames,
        full_frame_fallback_landmark_frames=landmark_full_frame_fallback_frames,
        mediapipe_crop_too_small_count=mediapipe_crop_too_small_count,
        mediapipe_upscaled_crop_used_count=mediapipe_upscaled_crop_used_count,
        mediapipe_full_frame_fallback_used_count=mediapipe_full_frame_fallback_used_count,
    )


def lip_sync_score(
    video_path: str,
    face_frame_indices: Optional[List[int]] = None,
) -> float:
    """Return a lip-sync score between 0.0 and 1.0.

    This is the simple API consumed by ``face_pipeline.py``.
    """
    result = lip_sync_detailed(video_path, face_frame_indices)
    return result.lip_sync_score


# ---------------------------------------------------------------------------
# Standalone test harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python -m vision.lip_sync_checker <video_path>")
        sys.exit(1)

    test_video = sys.argv[1]
    print(f"\n{'='*60}")
    print(f"  Lip-Sync Checker — standalone test")
    print(f"  Video: {test_video}")
    print(f"{'='*60}\n")

    result = lip_sync_detailed(test_video)

    print(f"  lip_sync_score   : {result.lip_sync_score:.4f}")
    print(f"  confidence       : {result.confidence:.4f}")
    print(f"  frames_analysed  : {result.frames_analysed}")
    print(f"  lip_movement_avg : {result.lip_movement_mean:.6f}")
    print(f"  audio_energy_avg : {result.audio_energy_mean:.6f}")
    print(f"  raw_correlation  : {result.raw_correlation:.4f}")
    print()
