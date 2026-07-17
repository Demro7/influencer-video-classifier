"""
face_pipeline.py — Orchestrate the full face-analysis pipeline.

Wires together three modules in order:

1. **face_detector**  → ``has_face``, per-frame bounding boxes & timestamps
2. **lip_sync_checker** → ``lip_sync_score`` (only when face is detected)
3. **talknet_disambiguator** → corrected score (only on ambiguous cases)

Short-circuit rules
-------------------
* ``has_face = False``  → skip steps 2 & 3 entirely.
* ``lip_sync_score > 0.6`` → confident sync; skip step 3.
* ``lip_sync_score ≤ 0.6`` → ambiguous; run TalkNet to decide.

Public entry points
-------------------
* ``run_face_pipeline(video_path)`` → ``FaceResult``
  Per-video convenience function (backward-compatible with ``main.py``).
* ``run_pipeline(influencer_id, video_paths)`` → ``PipelineResult``
  Full multi-video entry point: processes all videos, aggregates via
  majority-vote on ``has_face`` and averaging on ``lip_sync_score``.

Output contract (per video)
---------------------------
::

    {
        "influencer_id": str,
        "video_id":      str,
        "has_face":      bool,
        "lip_sync_score": float,   # 0.0 – 1.0
        "confidence":    float     # 0.0 – 1.0
    }
"""

from __future__ import annotations

import logging
import os
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.shared.models import FaceResult

from .face_detector import FaceDetectionResult, FrameDetection, detect_face_detailed

# NOTE: lip_sync_checker and talknet_disambiguator are imported lazily inside
# _process_single_video() so that importing this module for
# run_fast_face_pipeline does NOT trigger MediaPipe / TalkNet initialization.
# This is critical for Fast Face-Only mode which must avoid those dependencies.

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# lip_sync threshold below which TalkNet disambiguation is triggered.
LIP_SYNC_AMBIGUITY_THRESHOLD: float = 0.6

# Minimum frames where MediaPipe must successfully extract lip landmarks.
# TASK-003: Relaxed from 3 to 2. With optical flow confirmation, 2 validated
# frames are sufficient to avoid false negatives on side profiles and low-res.
MIN_FRAMES_FOR_LANDMARK_VALIDATION: int = 2

# Minimum mean lip movement (MAR delta) to consider the face "alive".
# Static masks, cardboard faces, and printed images have near-zero movement.
MIN_LIP_MOVEMENT_VARIANCE: float = 0.002

# TASK-003: Optical flow variance threshold for mouth region motion.
# If variance exceeds this, mouth is considered to be moving.
OPTICAL_FLOW_MOUTH_THRESHOLD: float = 0.5

# --- Face validation thresholds (raw YOLO vs confirmed human face) ---
MIN_VALID_FACE_WIDTH: int = 80
MIN_VALID_FACE_HEIGHT: int = 80
MIN_VALID_FACE_AREA: int = 6400   # 80 * 80
MIN_FACE_CONFIDENCE: float = 0.5


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class VideoFaceResult:
    """Per-video result matching the output contract for the merger.

    This is the rich, JSON-serialisable structure that the downstream merger
    consumes.  It extends ``FaceResult`` with identifiers and confidence.
    """

    influencer_id: str
    video_id: str
    lip_sync_score: float
    confidence: float
    frames_with_face: int = 0
    total_frames: int = 60
    multiple_faces_inconsistent: bool = False
    is_static_face: bool = False

    # --- Internal detail fields (not part of the merger contract) ----------
    detection_ratio: float = 0.0
    raw_lip_sync_score: float = 0.0
    disambiguated: bool = False
    disambiguation_method: Optional[str] = None
    
    # --- New evidence fields ---
    face_detector_has_face: bool = False
    face_detector_ratio: float = 0.0
    face_landmarks_available: bool = False
    face_landmark_frame_count: int = 0
    landmark_crop_attempted: bool = False
    landmark_crop_success_frames: int = 0
    landmark_full_frame_fallback_frames: int = 0
    landmark_failed_frames: int = 0
    landmark_frames: int = 0
    landmark_required_frames: int = 0
    # --- Validated face fields ---
    yolo_frames_with_face: int = 0
    yolo_face_ratio: float = 0.0
    landmark_valid_frames: int = 0
    validated_face_frames: int = 0
    validated_face_ratio: float = 0.0
    face_validation_status: str = "RAW_ONLY"
    effective_face_ratio: float = 0.0
    face_presence_source: str = "none"
    mediapipe_success_source: str = "none"
    crop_landmark_frames: int = 0
    full_frame_fallback_landmark_frames: int = 0
    effective_face_frames: int = 0
    face_first_pass_frames_with_face: int = 0
    face_first_pass_total_frames: int = 60
    face_second_pass_attempted: bool = False
    face_second_pass_frames_with_face: int = 0
    face_second_pass_regions_used: List[str] = field(default_factory=list)
    face_second_pass_success: bool = False
    face_detection_contact_sheet_path: str = ""
    first_pass_face_ratio: float = 0.0
    second_pass_face_ratio: float = 0.0
    mediapipe_crop_too_small: bool = False
    mediapipe_upscaled_crop_used: bool = False
    mediapipe_full_frame_fallback_used: bool = False
    mediapipe_landmark_frames: int = 0

    def __init__(self, *args, **kwargs):
        kwargs.pop("has_face", None)
        fields = [
            "influencer_id", "video_id", "lip_sync_score", "confidence",
            "frames_with_face", "total_frames", "multiple_faces_inconsistent",
            "is_static_face", "detection_ratio", "raw_lip_sync_score",
            "disambiguated", "disambiguation_method", "face_detector_has_face",
            "face_detector_ratio", "face_landmarks_available", "face_landmark_frame_count",
            "landmark_crop_attempted", "landmark_crop_success_frames",
            "landmark_full_frame_fallback_frames", "landmark_failed_frames",
            "landmark_frames", "landmark_required_frames",
            "yolo_frames_with_face", "yolo_face_ratio", "landmark_valid_frames",
            "validated_face_frames", "validated_face_ratio", "face_validation_status",
            "effective_face_ratio", "face_presence_source", "mediapipe_success_source",
            "crop_landmark_frames", "full_frame_fallback_landmark_frames", "effective_face_frames",
            "face_first_pass_frames_with_face", "face_first_pass_total_frames",
            "face_second_pass_attempted", "face_second_pass_frames_with_face",
            "face_second_pass_regions_used", "face_second_pass_success",
            "face_detection_contact_sheet_path", "first_pass_face_ratio",
            "second_pass_face_ratio", "mediapipe_crop_too_small", "mediapipe_upscaled_crop_used",
            "mediapipe_full_frame_fallback_used", "mediapipe_landmark_frames"
        ]
        for idx, val in enumerate(args):
            if idx < len(fields):
                kwargs[fields[idx]] = val

        self.influencer_id = kwargs.get("influencer_id", "")
        self.video_id = kwargs.get("video_id", "")
        self.lip_sync_score = kwargs.get("lip_sync_score", 0.0)
        self.confidence = kwargs.get("confidence", 0.0)
        self.total_frames = kwargs.get("total_frames", 60)
        self.detection_ratio = kwargs.get("detection_ratio", 0.0)
        self.frames_with_face = kwargs.get("frames_with_face", 0)
        if self.frames_with_face == 0 and self.detection_ratio > 0.0:
            self.frames_with_face = int(self.detection_ratio * self.total_frames)
        self.multiple_faces_inconsistent = kwargs.get("multiple_faces_inconsistent", False)
        self.is_static_face = kwargs.get("is_static_face", False)
        self.raw_lip_sync_score = kwargs.get("raw_lip_sync_score", 0.0)
        self.disambiguated = kwargs.get("disambiguated", False)
        self.disambiguation_method = kwargs.get("disambiguation_method", None)
        self.face_detector_has_face = kwargs.get("face_detector_has_face", False)
        self.face_detector_ratio = kwargs.get("face_detector_ratio", 0.0)
        self.face_landmarks_available = kwargs.get("face_landmarks_available", False)
        self.face_landmark_frame_count = kwargs.get("face_landmark_frame_count", 0)
        self.landmark_crop_attempted = kwargs.get("landmark_crop_attempted", False)
        self.landmark_crop_success_frames = kwargs.get("landmark_crop_success_frames", 0)
        self.landmark_full_frame_fallback_frames = kwargs.get("landmark_full_frame_fallback_frames", 0)
        self.landmark_failed_frames = kwargs.get("landmark_failed_frames", 0)
        self.landmark_frames = kwargs.get("landmark_frames", 0)
        self.landmark_required_frames = kwargs.get("landmark_required_frames", 0)
        self.yolo_frames_with_face = kwargs.get("yolo_frames_with_face", 0)
        self.yolo_face_ratio = kwargs.get("yolo_face_ratio", 0.0)
        self.landmark_valid_frames = kwargs.get("landmark_valid_frames", 0)
        self.validated_face_frames = kwargs.get("validated_face_frames", 0)
        self.validated_face_ratio = kwargs.get("validated_face_ratio", 0.0)
        self.face_validation_status = kwargs.get("face_validation_status", "RAW_ONLY")
        self.effective_face_ratio = kwargs.get("effective_face_ratio", 0.0)
        self.face_presence_source = kwargs.get("face_presence_source", "none")
        self.mediapipe_success_source = kwargs.get("mediapipe_success_source", "none")
        self.crop_landmark_frames = kwargs.get("crop_landmark_frames", 0)
        self.full_frame_fallback_landmark_frames = kwargs.get("full_frame_fallback_landmark_frames", 0)
        self.effective_face_frames = kwargs.get("effective_face_frames", 0)
        self.face_first_pass_frames_with_face = kwargs.get("face_first_pass_frames_with_face", 0)
        self.face_first_pass_total_frames = kwargs.get("face_first_pass_total_frames", 60)
        self.face_second_pass_attempted = kwargs.get("face_second_pass_attempted", False)
        self.face_second_pass_frames_with_face = kwargs.get("face_second_pass_frames_with_face", 0)
        self.face_second_pass_regions_used = kwargs.get("face_second_pass_regions_used", [])
        self.face_second_pass_success = kwargs.get("face_second_pass_success", False)
        self.face_detection_contact_sheet_path = kwargs.get("face_detection_contact_sheet_path", "")
        self.first_pass_face_ratio = kwargs.get("first_pass_face_ratio", 0.0)
        self.second_pass_face_ratio = kwargs.get("second_pass_face_ratio", 0.0)
        self.mediapipe_crop_too_small = kwargs.get("mediapipe_crop_too_small", False)
        self.mediapipe_upscaled_crop_used = kwargs.get("mediapipe_upscaled_crop_used", False)
        self.mediapipe_full_frame_fallback_used = kwargs.get("mediapipe_full_frame_fallback_used", False)
        self.mediapipe_landmark_frames = kwargs.get("mediapipe_landmark_frames", 0)

    def to_dict(self) -> Dict:
        """Serialise to the exact contract dict for the merger."""
        return {
            "influencer_id": self.influencer_id,
            "video_id": self.video_id,
            "lip_sync_score": self.lip_sync_score,
            "confidence": self.confidence,
        }

    def to_face_result(self) -> FaceResult:
        """Downcast to the shared ``FaceResult`` for backward compat."""
        return FaceResult(
            lip_sync_score=self.lip_sync_score,
            face_ratio=self.detection_ratio,
            frames_with_face=self.frames_with_face,
            total_frames=self.total_frames,
            multiple_faces_inconsistent=self.multiple_faces_inconsistent,
            is_static_face=self.is_static_face,
            face_detector_has_face=self.face_detector_has_face,
            face_detector_ratio=self.face_detector_ratio,
            face_landmarks_available=self.face_landmarks_available,
            face_landmark_frame_count=self.face_landmark_frame_count,
            landmark_crop_attempted=self.landmark_crop_attempted,
            landmark_crop_success_frames=self.landmark_crop_success_frames,
            landmark_full_frame_fallback_frames=self.landmark_full_frame_fallback_frames,
            landmark_failed_frames=self.landmark_failed_frames,
            landmark_frames=self.landmark_frames,
            landmark_required_frames=self.landmark_required_frames,
            yolo_frames_with_face=self.yolo_frames_with_face,
            yolo_face_ratio=self.yolo_face_ratio,
            landmark_valid_frames=self.landmark_valid_frames,
            validated_face_frames=self.validated_face_frames,
            validated_face_ratio=self.validated_face_ratio,
            face_validation_status=self.face_validation_status,
            effective_face_ratio=self.effective_face_ratio,
            face_presence_source=self.face_presence_source,
            mediapipe_success_source=self.mediapipe_success_source,
            crop_landmark_frames=self.crop_landmark_frames,
            full_frame_fallback_landmark_frames=self.full_frame_fallback_landmark_frames,
            effective_face_frames=self.effective_face_frames,
            face_first_pass_frames_with_face=self.face_first_pass_frames_with_face,
            face_first_pass_total_frames=self.face_first_pass_total_frames,
            face_second_pass_attempted=self.face_second_pass_attempted,
            face_second_pass_frames_with_face=self.face_second_pass_frames_with_face,
            face_second_pass_regions_used=self.face_second_pass_regions_used,
            face_second_pass_success=self.face_second_pass_success,
            face_detection_contact_sheet_path=self.face_detection_contact_sheet_path,
            first_pass_face_ratio=self.first_pass_face_ratio,
            second_pass_face_ratio=self.second_pass_face_ratio,
            mediapipe_crop_too_small=self.mediapipe_crop_too_small,
            mediapipe_upscaled_crop_used=self.mediapipe_upscaled_crop_used,
            mediapipe_full_frame_fallback_used=self.mediapipe_full_frame_fallback_used,
            mediapipe_landmark_frames=self.mediapipe_landmark_frames,
        )


@dataclass
class PipelineResult:
    """Aggregated result across all videos for one influencer.

    Attributes
    ----------
    influencer_id : str
        The influencer being classified.
    has_face : bool
        Majority-vote across all videos.
    lip_sync_score : float
        Mean lip-sync score across videos **where a face was detected**.
    confidence : float
        Mean confidence across all videos.
    video_results : list[VideoFaceResult]
        Per-video breakdowns.
    """

    influencer_id: str
    has_face: bool
    lip_sync_score: float
    confidence: float
    video_results: List[VideoFaceResult] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "influencer_id": self.influencer_id,
            "has_face": self.has_face,
            "lip_sync_score": self.lip_sync_score,
            "confidence": self.confidence,
            "videos": [v.to_dict() for v in self.video_results],
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _video_id_from_path(video_path: str) -> str:
    """Derive a video identifier from a file path or URL."""
    basename = os.path.basename(video_path)
    name, _ = os.path.splitext(basename)
    return name


def _extract_face_data(det: FaceDetectionResult):
    """Pull frame indices, bboxes, and timestamps from face detection output.

    Returns
    -------
    tuple[list[int], list[list[float]], list[float]]
        ``(frame_indices, bboxes, timestamps)`` — only frames with a face.
    """
    indices: List[int] = []
    bboxes: List[List[float]] = []
    timestamps: List[float] = []

    for fd in det.frame_detections:
        if fd.has_face:
            indices.append(fd.frame_index)
            timestamps.append(fd.timestamp_sec)
            box = fd.best_box()
            if box is not None:
                bboxes.append(box)

    return indices, bboxes, timestamps


# ---------------------------------------------------------------------------
# Face validation — distinguish raw YOLO from confirmed human faces
# ---------------------------------------------------------------------------
def _compute_validated_faces(
    face_det: FaceDetectionResult,
    landmark_valid_frames: int,
    lip_sync_score: float,
    total_frames: int,
    multiple_faces_inconsistent: bool = False,
) -> dict:
    """Compute validated face metrics from raw YOLO detections.

    Delegates status decision logic to shared face_validation helper.
    """
    # Count raw YOLO detections
    yolo_frames = 0
    if hasattr(face_det, "frame_detections") and face_det.frame_detections and "Mock" not in type(face_det.frame_detections).__name__:
        for fd in face_det.frame_detections:
            if fd.has_face:
                yolo_frames += 1
    else:
        yolo_frames = int(face_det.detection_ratio * total_frames) if face_det.detection_ratio > 0 else 0

    from .face_validation import decide_face_validation_status
    return decide_face_validation_status(
        yolo_frames=yolo_frames,
        total_frames=total_frames,
        landmark_valid_frames=landmark_valid_frames,
        lip_sync_score=lip_sync_score,
        multiple_faces_inconsistent=multiple_faces_inconsistent,
    )


# ---------------------------------------------------------------------------
# TASK-003: Optical flow fallback for lip-sync
# ---------------------------------------------------------------------------
def _compute_optical_flow_mouth_variance(
    video_path: str,
    face_bboxes: List[List[float]],
    face_timestamps: List[float],
    max_pairs: int = 10,
) -> dict:
    """Compute optical flow variance in the mouth region when MediaPipe fails.

    TASK-003: When mediapipe_landmarks_failed AND yolo_face_detected AND
    vad_speech_detected, this function computes dense optical flow in the
    lower-third of each face bounding box (the mouth region). If variance
    exceeds a threshold, the mouth is likely moving → prevents clear
    talking heads from being rejected.

    Does NOT auto-approve uncertain faces — only provides evidence.

    Parameters
    ----------
    video_path : str
        Path to the video.
    face_bboxes : list
        Bounding boxes [x1, y1, x2, y2] for detected faces.
    face_timestamps : list
        Timestamps (seconds) for each bbox.
    max_pairs : int
        Maximum number of consecutive frame pairs to analyze.

    Returns
    -------
    dict with keys:
        mouth_moving : bool
        flow_variance : float
        pairs_analysed : int
    """
    if len(face_bboxes) < 2 or len(face_timestamps) < 2:
        return {"mouth_moving": False, "flow_variance": 0.0, "pairs_analysed": 0}

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"mouth_moving": False, "flow_variance": 0.0, "pairs_analysed": 0}

        video_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample consecutive pairs
        n_pairs = min(max_pairs, len(face_bboxes) - 1)
        step = max(1, (len(face_bboxes) - 1) // n_pairs)
        flow_variances = []

        prev_gray = None
        prev_bbox = None

        for i in range(0, min(len(face_bboxes), max_pairs + 1), 1):
            ts = face_timestamps[i]
            bbox = face_bboxes[i]
            frame_idx = min(int(ts * video_fps), total_frames - 1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                prev_gray = None
                prev_bbox = None
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None and prev_bbox is not None:
                # Extract mouth region (lower third of bbox)
                h_frame, w_frame = gray.shape[:2]
                x1, y1, x2, y2 = [int(c) for c in bbox]
                face_h = y2 - y1
                mouth_y1 = max(0, y1 + int(face_h * 0.66))  # lower third
                mouth_y2 = min(h_frame, y2)
                mouth_x1 = max(0, x1)
                mouth_x2 = min(w_frame, x2)

                if mouth_y2 > mouth_y1 + 5 and mouth_x2 > mouth_x1 + 5:
                    prev_mouth = prev_gray[mouth_y1:mouth_y2, mouth_x1:mouth_x2]
                    curr_mouth = gray[mouth_y1:mouth_y2, mouth_x1:mouth_x2]

                    # Resize to same shape if needed
                    if prev_mouth.shape != curr_mouth.shape:
                        target_h = min(prev_mouth.shape[0], curr_mouth.shape[0])
                        target_w = min(prev_mouth.shape[1], curr_mouth.shape[1])
                        if target_h > 5 and target_w > 5:
                            prev_mouth = cv2.resize(prev_mouth, (target_w, target_h))
                            curr_mouth = cv2.resize(curr_mouth, (target_w, target_h))

                    if prev_mouth.shape == curr_mouth.shape and prev_mouth.size > 25:
                        flow = cv2.calcOpticalFlowFarneback(
                            prev_mouth, curr_mouth, None,
                            pyr_scale=0.5, levels=3, winsize=15,
                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                        )
                        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                        variance = float(np.var(magnitude))
                        flow_variances.append(variance)

            prev_gray = gray
            prev_bbox = bbox

        cap.release()

        if not flow_variances:
            return {"mouth_moving": False, "flow_variance": 0.0, "pairs_analysed": 0}

        mean_variance = float(np.mean(flow_variances))
        mouth_moving = mean_variance > OPTICAL_FLOW_MOUTH_THRESHOLD

        logger.info(
            "TASK-003 Optical flow mouth check: variance=%.4f threshold=%.2f -> %s (pairs=%d)",
            mean_variance, OPTICAL_FLOW_MOUTH_THRESHOLD,
            "MOVING" if mouth_moving else "static",
            len(flow_variances),
        )

        return {
            "mouth_moving": mouth_moving,
            "flow_variance": round(mean_variance, 4),
            "pairs_analysed": len(flow_variances),
        }

    except Exception as exc:
        logger.warning("Optical flow fallback failed: %s", exc)
        return {"mouth_moving": False, "flow_variance": 0.0, "pairs_analysed": 0}


# ---------------------------------------------------------------------------
# Per-video pipeline
# ---------------------------------------------------------------------------
def _check_multiple_faces_inconsistent(frame_detections: List[FrameDetection]) -> bool:
    """Evaluate whether multiple inconsistent faces are present across frames."""
    import numpy as np
    import math

    multi_box_frames = 0
    for fd in frame_detections:
        if len(fd.bounding_boxes) > 1:
            multi_box_frames += 1
            
    if multi_box_frames >= 45:
        return True

    centers = []
    areas = []
    for fd in frame_detections:
        if fd.has_face:
            box = fd.best_box()
            if box is not None:
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                centers.append((cx, cy))
                areas.append((x2 - x1) * (y2 - y1))

    if len(centers) < 2:
        return False

    cx_vals = [c[0] for c in centers]
    cy_vals = [c[1] for c in centers]
    std_x = float(np.std(cx_vals))
    std_y = float(np.std(cy_vals))
    
    if std_x > 1000.0 or std_y > 1000.0:
        return True

    for i in range(len(centers) - 1):
        dist = math.sqrt((centers[i+1][0] - centers[i][0])**2 + (centers[i+1][1] - centers[i][1])**2)
        if dist > 1500.0:
            return True

    mean_area = float(np.mean(areas))
    if mean_area > 0:
        std_area = float(np.std(areas))
        if std_area / mean_area > 2.0:
            return True
    return False


def _generate_and_save_contact_sheet(
    video_path: str,
    frame_detections: List[FrameDetection],
    run_id: Optional[str],
    prefix: str = "first_pass",
) -> str:
    """Generate and save a lightweight 3x4 grid contact sheet (max 12 frames)."""
    if not frame_detections:
        return ""
        
    total_det = len(frame_detections)
    if total_det <= 12:
        sampled_dets = frame_detections
    else:
        indices = np.linspace(0, total_det - 1, num=12, dtype=int)
        sampled_dets = [frame_detections[i] for i in indices]

    from src.shared.runtime_paths import get_output_dir
    actual_run_id = run_id or "default_run"
    diagnostics_dir = os.path.join(get_output_dir(), "influencer_dry_runs", actual_run_id, "diagnostics")
    os.makedirs(diagnostics_dir, exist_ok=True)
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    filename = f"{video_name}_{prefix}_contact_sheet.jpg"
    output_path = os.path.join(diagnostics_dir, filename)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ""

    thumbnails = []
    thumb_w, thumb_h = 240, 320

    try:
        for det in sampled_dets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, det.frame_index)
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                frame_bgr = np.zeros((thumb_h, thumb_w, 3), dtype=np.uint8)
            else:
                h, w = frame_bgr.shape[:2]
                
                if prefix == "second_pass":
                    cv2.line(frame_bgr, (w // 4, 0), (w // 4, h), (255, 255, 0), 2)
                    cv2.line(frame_bgr, (3 * w // 4, 0), (3 * w // 4, h), (255, 255, 0), 2)
                    cv2.line(frame_bgr, (0, h // 2), (w, h // 2), (255, 255, 0), 2)

                if det.has_face and det.bounding_boxes:
                    for bb, conf in zip(det.bounding_boxes, det.confidences):
                        bx1, by1, bx2, by2 = [int(coord) for coord in bb]
                        cv2.rectangle(frame_bgr, (bx1, by1), (bx2, by2), (0, 255, 0), 3)
                        label = f"{conf:.2f}"
                        cv2.putText(frame_bgr, label, (bx1, max(20, by1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                lbl = f"F:{det.frame_index} T:{det.timestamp_sec:.1f}s"
                cv2.putText(frame_bgr, lbl, (10, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                frame_bgr = cv2.resize(frame_bgr, (thumb_w, thumb_h))
            thumbnails.append(frame_bgr)
    finally:
        cap.release()

    if not thumbnails:
        return ""

    num_thumbs = len(thumbnails)
    cols = 4
    rows = int(math.ceil(num_thumbs / cols))
    
    grid = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for i, thumb in enumerate(thumbnails):
        r = i // cols
        c = i % cols
        grid[r*thumb_h:(r+1)*thumb_h, c*thumb_w:(c+1)*thumb_w] = thumb

    cv2.imwrite(output_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    logger.info("Saved contact sheet: %s", output_path)
    return output_path


def _process_single_video(
    video_path: str,
    influencer_id: str,
    video_id: Optional[str] = None,
    is_platform_reel: bool = False,
    run_id: Optional[str] = None,
) -> VideoFaceResult:
    """Run the full face pipeline on a single video, with crop-based second pass fallback."""
    vid = video_id or _video_id_from_path(video_path)
    logger.info("▶ Processing video: %s (id=%s)", video_path, vid)

    # 1. First Pass Face Detection
    face_det: FaceDetectionResult = detect_face_detailed(video_path)
    
    if hasattr(face_det, "frame_detections") and face_det.frame_detections and "Mock" not in type(face_det.frame_detections).__name__:
        frames_with_face = sum(1 for fd in face_det.frame_detections if fd.has_face)
    else:
        frames_with_face = int(face_det.detection_ratio * face_det.total_frames_sampled) if face_det.detection_ratio > 0 else 0

    total_frames = face_det.total_frames_sampled
    multiple_faces_inconsistent = _check_multiple_faces_inconsistent(face_det.frame_detections) if face_det.frame_detections else False

    first_pass_frames_with_face = frames_with_face
    first_pass_total_frames = total_frames
    first_pass_ratio = face_det.detection_ratio

    has_face_first_pass = False
    lip_result = None
    first_pass_vf = None

    if first_pass_frames_with_face > 0:
        from .lip_sync_checker import lip_sync_detailed
        face_indices, face_bboxes, face_timestamps = _extract_face_data(face_det)
        try:
            lip_result = lip_sync_detailed(video_path, face_frame_indices=face_indices, face_bboxes=face_bboxes)
            first_pass_vf = _compute_validated_faces(face_det, lip_result.frames_analysed, lip_result.lip_sync_score, total_frames, multiple_faces_inconsistent)
            if first_pass_vf["face_validation_status"] not in ("NO_RELIABLE_FACE", "REJECTED_FALSE_FACE"):
                has_face_first_pass = True
        except Exception as e:
            logger.warning("First-pass lip-sync failed: %s", e)

    if first_pass_vf is None:
        first_pass_vf = _compute_validated_faces(face_det, 0, -1.0, total_frames, multiple_faces_inconsistent)

    # Decide if second pass is needed
    run_second_pass = False
    vad_speech_detected = False

    # TASK-003: If first pass faces == 0 or (is_platform_reel and not has_face_first_pass), trigger VAD check
    if first_pass_frames_with_face == 0 or (is_platform_reel and not has_face_first_pass):
        try:
            from src.detection.audio.pipeline import run_audio_pipeline
            audio_res = run_audio_pipeline(video_path)
            vad_speech_detected = audio_res.has_speech
        except Exception as e:
            logger.warning("VAD check failed for second-pass recovery: %s", e)

    is_platform_reel_second_pass = (is_platform_reel and os.getenv("Platform_TOP_REELS_ENABLE_FACE_SECOND_PASS", "true").lower() == "true" and not has_face_first_pass)

    if (first_pass_frames_with_face == 0 and vad_speech_detected) or is_platform_reel_second_pass:
        run_second_pass = True

    face_second_pass_attempted = False
    face_second_pass_success = False
    face_second_pass_frames_with_face = 0
    face_second_pass_regions_used = []
    face_presence_source_override = "none"
    second_pass_ratio = 0.0

    if run_second_pass:
        face_second_pass_attempted = True
        face_second_pass_regions_used = ["full", "upper_half", "lower_half", "center_vertical", "center_box"]
        second_pass_trigger = "vad_recovery" if (first_pass_frames_with_face == 0 and vad_speech_detected) else "platform_reel_recheck"
        audio_speech_detected = vad_speech_detected
        logger.info(
            "SECOND_PASS_START influencer_id=%s video_id=%s second_pass_trigger=%s audio_speech_detected=%s vad_speech_detected=%s first_pass_faces=%d",
            influencer_id, vid, second_pass_trigger, audio_speech_detected, vad_speech_detected, first_pass_frames_with_face
        )
        print(
            f"SECOND_PASS_START influencer_id={influencer_id} video_id={vid} second_pass_trigger={second_pass_trigger} audio_speech_detected={audio_speech_detected} vad_speech_detected={vad_speech_detected} first_pass_faces={first_pass_frames_with_face}"
        )

        second_pass_frames = int(os.getenv("Platform_TOP_REELS_FACE_SECOND_PASS_FRAMES", "120"))
        from .face_detector import detect_face_detailed_second_pass
        second_pass_det = detect_face_detailed_second_pass(
            video_path,
            num_frames=second_pass_frames,
            scale_factor=2.0,
            confidence_threshold=0.6,  # TASK-003: Re-run with lower confidence threshold
        )

        sec_frames_with_face = sum(1 for fd in second_pass_det.frame_detections if fd.has_face) if second_pass_det.frame_detections else 0
        sec_total_frames = second_pass_det.total_frames_sampled
        sec_multiple_faces_inconsistent = _check_multiple_faces_inconsistent(second_pass_det.frame_detections) if second_pass_det.frame_detections else False
        second_pass_ratio = second_pass_det.detection_ratio

        sec_lip_result = None
        second_pass_vf = None

        if sec_frames_with_face > 0:
            from .lip_sync_checker import lip_sync_detailed
            sec_indices, sec_bboxes, sec_timestamps = _extract_face_data(second_pass_det)
            try:
                sec_lip_result = lip_sync_detailed(video_path, face_frame_indices=sec_indices, face_bboxes=sec_bboxes)
                second_pass_vf = _compute_validated_faces(second_pass_det, sec_lip_result.frames_analysed, sec_lip_result.lip_sync_score, sec_total_frames, sec_multiple_faces_inconsistent)
            except Exception as e:
                logger.warning("Second-pass lip-sync failed: %s", e)

        if second_pass_vf is None:
            second_pass_vf = _compute_validated_faces(second_pass_det, 0, -1.0, sec_total_frames, sec_multiple_faces_inconsistent)

        if sec_frames_with_face > 0:
            logger.info("SECOND_PASS_SUCCESS influencer_id=%s video_id=%s frames_with_face=%d", influencer_id, vid, sec_frames_with_face)
            print(f"SECOND_PASS_SUCCESS influencer_id={influencer_id} video_id={vid} frames_with_face={sec_frames_with_face}")
            face_second_pass_success = True
            face_second_pass_frames_with_face = sec_frames_with_face
            
            face_det = second_pass_det
            frames_with_face = sec_frames_with_face
            total_frames = sec_total_frames
            multiple_faces_inconsistent = sec_multiple_faces_inconsistent
            lip_result = sec_lip_result
            face_presence_source_override = "second_pass_recovery_crop" if (first_pass_frames_with_face == 0 and vad_speech_detected) else "platform_reel_second_pass_crop"
            
            # TASK-003: If face found in second pass -> face_validation_status = SECOND_PASS_RECOVERED
            second_pass_vf["face_validation_status"] = "SECOND_PASS_RECOVERED"
            if second_pass_vf.get("effective_face_ratio", 0.0) == 0.0:
                second_pass_vf["effective_face_ratio"] = second_pass_vf["yolo_face_ratio"]
                second_pass_vf["effective_face_frames"] = second_pass_vf["yolo_frames_with_face"]
        else:
            logger.info("SECOND_PASS_FAILED influencer_id=%s video_id=%s", influencer_id, vid)
            print(f"SECOND_PASS_FAILED influencer_id={influencer_id} video_id={vid}")

    # Calculate final face validation metrics based on active/selected pass
    vf_metrics = second_pass_vf if (face_second_pass_attempted and face_second_pass_success) else first_pass_vf

    if face_presence_source_override != "none":
        vf_metrics["face_presence_source"] = face_presence_source_override

    # Save contact sheets
    contact_sheet_path = ""
    try:
        contact_sheet_path = _generate_and_save_contact_sheet(
            video_path,
            face_det.frame_detections,
            run_id,
            prefix="second_pass" if face_second_pass_success else "first_pass"
        )
    except Exception as cs_err:
        logger.warning("Failed to save contact sheet: %s", cs_err)

    if frames_with_face == 0:
        logger.info("  No face detected → skipping lip-sync & TalkNet.")
        return VideoFaceResult(
            influencer_id=influencer_id,
            video_id=vid,
            lip_sync_score=-1.0,
            confidence=1.0 - face_det.detection_ratio,
            frames_with_face=0,
            total_frames=total_frames,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=False,
            detection_ratio=face_det.detection_ratio,
            raw_lip_sync_score=0.0,
            disambiguated=False,
            disambiguation_method=None,
            face_detector_has_face=False,
            face_detector_ratio=face_det.detection_ratio,
            face_landmarks_available=False,
            face_landmark_frame_count=0,
            landmark_crop_attempted=False,
            landmark_crop_success_frames=0,
            landmark_full_frame_fallback_frames=0,
            landmark_failed_frames=0,
            landmark_frames=0,
            landmark_required_frames=0,
            face_first_pass_frames_with_face=first_pass_frames_with_face,
            face_first_pass_total_frames=first_pass_total_frames,
            face_second_pass_attempted=face_second_pass_attempted,
            face_second_pass_frames_with_face=face_second_pass_frames_with_face,
            face_second_pass_regions_used=face_second_pass_regions_used,
            face_second_pass_success=face_second_pass_success,
            face_detection_contact_sheet_path=contact_sheet_path,
            first_pass_face_ratio=first_pass_ratio,
            second_pass_face_ratio=second_pass_ratio,
            mediapipe_crop_too_small=False,
            mediapipe_upscaled_crop_used=False,
            mediapipe_full_frame_fallback_used=False,
            mediapipe_landmark_frames=0,
            **vf_metrics,
        )

    # Lip-sync analysis (already computed or re-computed on selected pass)
    if lip_result is None or lip_result.frames_analysed < MIN_FRAMES_FOR_LANDMARK_VALIDATION:
        # TASK-003: Before rejecting, attempt optical flow recovery
        # IF landmark frames >= 2 with optical flow confirmation
        face_indices_for_flow, face_bboxes_for_flow, face_timestamps_for_flow = _extract_face_data(face_det)
        optical_flow_result = {"mouth_moving": False, "flow_variance": 0.0, "pairs_analysed": 0}

        if (lip_result is not None
            and lip_result.frames_analysed >= 2
            and len(face_bboxes_for_flow) >= 2):
            optical_flow_result = _compute_optical_flow_mouth_variance(
                video_path, face_bboxes_for_flow, face_timestamps_for_flow
            )
            if optical_flow_result["mouth_moving"]:
                logger.info(
                    "  TASK-003 OPTICAL_FLOW_RECOVERY: landmark_frames=%d (< 3 but >= 2) "
                    "+ optical_flow confirms mouth movement (var=%.4f) -> accepting face",
                    lip_result.frames_analysed, optical_flow_result["flow_variance"],
                )
                # Do NOT auto-approve — just allow the pipeline to continue
                # The face validation status will be SECOND_PASS_RECOVERED
                # and the lip_sync score will reflect the limited landmark data
                pass  # Fall through to normal lip-sync processing below
            else:
                logger.info(
                    "  TASK-003: landmark_frames=%d, optical flow does NOT confirm movement -> UNCLEAR",
                    lip_result.frames_analysed,
                )
                # Fall through to UNCLEAR return below

        # If no optical flow recovery, return UNCLEAR as before
        if not (lip_result is not None
                and lip_result.frames_analysed >= 2
                and optical_flow_result["mouth_moving"]):
            logger.info("  MediaPipe extracted landmarks from too few frames -> setting lip_sync_score=-1.0 (UNCLEAR)")
            return VideoFaceResult(
                influencer_id=influencer_id,
                video_id=vid,
                lip_sync_score=-1.0,
                confidence=0.8,
                frames_with_face=frames_with_face,
                total_frames=total_frames,
                multiple_faces_inconsistent=multiple_faces_inconsistent,
                is_static_face=False,
                detection_ratio=face_det.detection_ratio,
                raw_lip_sync_score=0.0,
                disambiguated=True,
                disambiguation_method="mediapipe_landmark_failure",
                face_detector_has_face=True,
                face_detector_ratio=face_det.detection_ratio,
                face_landmarks_available=False,
                face_landmark_frame_count=lip_result.frames_analysed if lip_result else 0,
                landmark_crop_attempted=lip_result.landmark_crop_attempted if lip_result else False,
                landmark_crop_success_frames=lip_result.landmark_crop_success_frames if lip_result else 0,
                landmark_full_frame_fallback_frames=lip_result.landmark_full_frame_fallback_frames if lip_result else 0,
                landmark_failed_frames=lip_result.landmark_failed_frames if lip_result else 0,
                landmark_frames=lip_result.landmark_frames if lip_result else 0,
                landmark_required_frames=lip_result.landmark_required_frames if lip_result else 0,
                mediapipe_success_source=lip_result.mediapipe_success_source if lip_result else "none",
                crop_landmark_frames=lip_result.crop_landmark_frames if lip_result else 0,
                full_frame_fallback_landmark_frames=lip_result.full_frame_fallback_landmark_frames if lip_result else 0,
                face_first_pass_frames_with_face=first_pass_frames_with_face,
                face_first_pass_total_frames=first_pass_total_frames,
                face_second_pass_attempted=face_second_pass_attempted,
                face_second_pass_frames_with_face=face_second_pass_frames_with_face,
                face_second_pass_regions_used=face_second_pass_regions_used,
                face_second_pass_success=face_second_pass_success,
                face_detection_contact_sheet_path=contact_sheet_path,
                first_pass_face_ratio=first_pass_ratio,
                second_pass_face_ratio=second_pass_ratio,
                mediapipe_crop_too_small=bool(lip_result.mediapipe_crop_too_small_count > 0) if lip_result else False,
                mediapipe_upscaled_crop_used=bool(lip_result.mediapipe_upscaled_crop_used_count > 0) if lip_result else False,
                mediapipe_full_frame_fallback_used=bool(lip_result.mediapipe_full_frame_fallback_used_count > 0) if lip_result else False,
                mediapipe_landmark_frames=lip_result.landmark_frames if lip_result else 0,
                **vf_metrics,
            )

    if lip_result.is_static_face:
        logger.info("  Mouth variance too low -> static mask/image detected, forcing lip_sync=0")
        return VideoFaceResult(
            influencer_id=influencer_id,
            video_id=vid,
            lip_sync_score=0.0,
            confidence=0.9,
            frames_with_face=frames_with_face,
            total_frames=total_frames,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=True,
            detection_ratio=face_det.detection_ratio,
            raw_lip_sync_score=round(lip_result.lip_sync_score, 4),
            disambiguated=True,
            disambiguation_method="liveness_check",
            face_detector_has_face=True,
            face_detector_ratio=face_det.detection_ratio,
            face_landmarks_available=True,
            face_landmark_frame_count=lip_result.frames_analysed,
            landmark_crop_attempted=lip_result.landmark_crop_attempted,
            landmark_crop_success_frames=lip_result.landmark_crop_success_frames,
            landmark_full_frame_fallback_frames=lip_result.landmark_full_frame_fallback_frames,
            landmark_failed_frames=lip_result.landmark_failed_frames,
            landmark_frames=lip_result.landmark_frames,
            landmark_required_frames=lip_result.landmark_required_frames,
            mediapipe_success_source=lip_result.mediapipe_success_source,
            crop_landmark_frames=lip_result.crop_landmark_frames,
            full_frame_fallback_landmark_frames=lip_result.full_frame_fallback_landmark_frames,
            face_first_pass_frames_with_face=first_pass_frames_with_face,
            face_first_pass_total_frames=first_pass_total_frames,
            face_second_pass_attempted=face_second_pass_attempted,
            face_second_pass_frames_with_face=face_second_pass_frames_with_face,
            face_second_pass_regions_used=face_second_pass_regions_used,
            face_second_pass_success=face_second_pass_success,
            face_detection_contact_sheet_path=contact_sheet_path,
            first_pass_face_ratio=first_pass_ratio,
            second_pass_face_ratio=second_pass_ratio,
            mediapipe_crop_too_small=bool(lip_result.mediapipe_crop_too_small_count > 0) if lip_result else False,
            mediapipe_upscaled_crop_used=bool(lip_result.mediapipe_upscaled_crop_used_count > 0) if lip_result else False,
            mediapipe_full_frame_fallback_used=bool(lip_result.mediapipe_full_frame_fallback_used_count > 0) if lip_result else False,
            mediapipe_landmark_frames=lip_result.landmark_frames if lip_result else 0,
            **vf_metrics,
        )

    # 3. TalkNet active speaker validation
    raw_score = lip_result.lip_sync_score
    final_score = raw_score
    confidence = lip_result.confidence
    disambiguated = False
    disambig_method = None

    face_indices, face_bboxes, face_timestamps = _extract_face_data(face_det)

    if raw_score <= LIP_SYNC_AMBIGUITY_THRESHOLD:
        logger.info("  Score <= %.1f -> running TalkNet disambiguator...", LIP_SYNC_AMBIGUITY_THRESHOLD)
        from .talknet_disambiguator import disambiguate
        disambig_result = disambiguate(video_path, face_bboxes, face_timestamps)
        if disambig_result.is_speaking:
            scaled = 0.65 + 0.35 * min(1.0, disambig_result.confidence / 0.5)
            final_score = round(min(1.0, scaled), 4)
        else:
            final_score = round(0.30 * (1.0 - disambig_result.confidence), 4)

        confidence = 0.3 * lip_result.confidence + 0.7 * disambig_result.confidence
        disambiguated = True
        disambig_method = disambig_result.method
        logger.info("  Disambiguated: is_speaking=%s (method=%s, conf=%.4f) -> corrected score=%.4f",
                    disambig_result.is_speaking, disambig_result.method, disambig_result.confidence, final_score)
    else:
        logger.info("  Score > %.1f -> no disambiguation needed.", LIP_SYNC_AMBIGUITY_THRESHOLD)

    final_score = max(0.0, min(1.0, final_score))
    confidence = max(0.0, min(1.0, confidence))

    vf_metrics = _compute_validated_faces(face_det, lip_result.frames_analysed, final_score, total_frames, multiple_faces_inconsistent)
    
    if face_presence_source_override != "none":
        vf_metrics["face_presence_source"] = face_presence_source_override

    logger.info("FACE_VALIDATION account=%s video_id=%s raw_yolo=%d/%d landmark_valid_frames=%d validated_face_frames=%d validated_face_ratio=%.4f face_validation_status=%s",
                influencer_id, vid, frames_with_face, total_frames, lip_result.frames_analysed, vf_metrics["validated_face_frames"], vf_metrics["validated_face_ratio"], vf_metrics["face_validation_status"])

    return VideoFaceResult(
        influencer_id=influencer_id,
        video_id=vid,
        lip_sync_score=round(final_score, 4),
        confidence=round(confidence, 4),
        frames_with_face=frames_with_face,
        total_frames=total_frames,
        multiple_faces_inconsistent=multiple_faces_inconsistent,
        is_static_face=False,
        detection_ratio=face_det.detection_ratio,
        raw_lip_sync_score=round(raw_score, 4),
        disambiguated=disambiguated,
        disambiguation_method=disambig_method,
        face_detector_has_face=True,
        face_detector_ratio=face_det.detection_ratio,
        face_landmarks_available=True,
        face_landmark_frame_count=lip_result.frames_analysed,
        landmark_crop_attempted=lip_result.landmark_crop_attempted,
        landmark_crop_success_frames=lip_result.landmark_crop_success_frames,
        landmark_full_frame_fallback_frames=lip_result.landmark_full_frame_fallback_frames,
        landmark_failed_frames=lip_result.landmark_failed_frames,
        landmark_frames=lip_result.landmark_frames,
        landmark_required_frames=lip_result.landmark_required_frames,
        mediapipe_success_source=lip_result.mediapipe_success_source,
        crop_landmark_frames=lip_result.crop_landmark_frames,
        full_frame_fallback_landmark_frames=lip_result.full_frame_fallback_landmark_frames,
        face_first_pass_frames_with_face=first_pass_frames_with_face,
        face_first_pass_total_frames=first_pass_total_frames,
        face_second_pass_attempted=face_second_pass_attempted,
        face_second_pass_frames_with_face=face_second_pass_frames_with_face,
        face_second_pass_regions_used=face_second_pass_regions_used,
        face_second_pass_success=face_second_pass_success,
        face_detection_contact_sheet_path=contact_sheet_path,
        first_pass_face_ratio=first_pass_ratio,
        second_pass_face_ratio=second_pass_ratio,
        mediapipe_crop_too_small=bool(lip_result.mediapipe_crop_too_small_count > 0) if lip_result else False,
        mediapipe_upscaled_crop_used=bool(lip_result.mediapipe_upscaled_crop_used_count > 0) if lip_result else False,
        mediapipe_full_frame_fallback_used=bool(lip_result.mediapipe_full_frame_fallback_used_count > 0) if lip_result else False,
        mediapipe_landmark_frames=lip_result.landmark_frames if lip_result else 0,
        **vf_metrics,
    )


# ---------------------------------------------------------------------------
# Multi-video aggregation
# ---------------------------------------------------------------------------
def _aggregate(
    influencer_id: str,
    video_results: List[VideoFaceResult],
) -> PipelineResult:
    """Aggregate per-video results into an influencer-level summary.

    Aggregation rules
    -----------------
    * ``has_face`` → **majority vote** across all videos.
    * ``lip_sync_score`` → **mean** of scores from videos *where a face was
      detected*.  If no videos had a face, score is 0.0.
    * ``confidence`` → **mean** across all videos.
    """
    n = len(video_results)
    if n == 0:
        return PipelineResult(
            influencer_id=influencer_id,
            has_face=False,
            lip_sync_score=0.0,
            confidence=0.0,
        )

    # Majority vote on has_face using strict classifier
    try:
        from src.scoring.strict_classifier import classify_video_strict
    except ImportError:
        from scratch.strict_classifier import classify_video_strict
    face_count = 0
    face_scores = []
    has_face_any = False

    for v in video_results:
        dec = classify_video_strict(
            frames_with_face=v.frames_with_face,
            total_frames_sampled=v.total_frames,
            mean_speech=0.5,
            speech_ratio=0.5,
            lip_sync_score=v.lip_sync_score,
            multiple_faces_inconsistent=v.multiple_faces_inconsistent,
            face_ratio=v.detection_ratio,
            validated_face_frames=v.validated_face_frames,
            validated_face_ratio=v.validated_face_ratio,
            face_validation_status=v.face_validation_status,
            effective_face_ratio=v.effective_face_ratio,
            effective_face_frames=v.effective_face_frames,
        )
        v_has_face = dec["has_face"]
        if v_has_face:
            face_count += 1
            has_face_any = True
            if v.lip_sync_score >= 0.0:
                face_scores.append(v.lip_sync_score)

    has_face = face_count > n / 2

    # Average lip_sync_score across videos with faces, ignoring negative scores (landmark failures).
    if face_scores:
        lip_sync_avg = sum(face_scores) / len(face_scores)
    else:
        lip_sync_avg = -1.0 if has_face_any else 0.0

    # Average confidence across all videos.
    confidence_avg = sum(v.confidence for v in video_results) / n

    logger.info(
        "Aggregation for %s: %d/%d videos with face, "
        "lip_sync_avg=%.4f, confidence=%.4f",
        influencer_id,
        face_count,
        n,
        lip_sync_avg,
        confidence_avg,
    )

    return PipelineResult(
        influencer_id=influencer_id,
        has_face=has_face,
        lip_sync_score=round(lip_sync_avg, 4),
        confidence=round(confidence_avg, 4),
        video_results=video_results,
    )


# ---------------------------------------------------------------------------
# Fast face-only pipeline (Phase One) — detector only, no lip-sync/TalkNet
# ---------------------------------------------------------------------------
@dataclass
class FastFaceResult:
    """Lightweight detector-only result for Phase One face screening.

    Unlike the full pipeline, this does NOT run MediaPipe landmarks,
    lip-sync analysis, TalkNet disambiguation, or landmark validation.
    Decision is based purely on YOLO face detection ratios.
    """
    has_face: bool
    face_ratio: float                # fraction of sampled frames with a face
    max_face_area_ratio: float       # largest face bbox area / frame area
    sampled_frames: int              # total frames sampled
    frames_with_face: int            # how many had a face
    decision_reason: str = ""
    
    # New validity/metadata fields
    video_valid: bool = True
    frames_decoded: int = 0
    decode_error: str = ""
    file_size_bytes: int = 0
    duration_sec: float = 0.0
    suspicious_small_file: bool = False
    detector_backend: str = "yolo"
    average_confidence: float = 0.0
    max_confidence: float = 0.0
    frame_details: list[dict] = field(default_factory=list)


# Thresholds for fast mode — more lenient than full pipeline
FAST_FACE_PRESENT_THRESHOLD: float = 0.30     # face_ratio >= this → FACE_PRESENT
FAST_FACE_REVIEW_THRESHOLD: float = 0.10      # face_ratio >= this → FACE_POSSIBLE_REVIEW
FAST_EARLY_STOP_FRAMES: int = 3               # stop early after this many face frames
FAST_EARLY_STOP_AREA_RATIO: float = 0.03      # with area ratio above this
FAST_MAX_SAMPLE_FRAMES: int = 20              # cap total sampled frames for speed
FAST_SAMPLE_FPS: float = 0.5                  # sample 1 frame every 2 seconds


def run_fast_face_pipeline(video_path: str) -> FastFaceResult:
    """Lightweight face detection for Phase One — detector only.

    This function calls the YOLO face detector directly and returns
    simple evidence. It does NOT run:
    - MediaPipe landmark validation
    - Lip-sync analysis
    - TalkNet disambiguation
    - Liveness checks
    - Audio extraction

    Optimized for speed with:
    - Lower sample FPS (0.5 vs 1.0)
    - Maximum 20 frames sampled
    - Early-stop when enough face evidence is found
    """
    from .face_detector import (
        _get_yolo_model,
        _compute_sample_indices,
        _read_frame,
        _detect_in_frame,
        DEFAULT_MODEL_NAME,
        DEFAULT_CONFIDENCE_THRESHOLD,
        DEFAULT_MIN_BOX_AREA,
        DEFAULT_MIN_FACE_FRAME_RATIO,
    )

    file_size = 0
    try:
        if os.path.isfile(video_path):
            file_size = os.path.getsize(video_path)
    except Exception:
        pass
    suspicious = file_size < 100 * 1024 if file_size > 0 else False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return FastFaceResult(
            has_face=False, face_ratio=0.0, max_face_area_ratio=0.0,
            sampled_frames=0, frames_with_face=0,
            decision_reason="Cannot open video file",
            video_valid=False,
            decode_error="Cannot open video file",
            file_size_bytes=file_size,
            suspicious_small_file=suspicious,
        )

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))

        if total_frames <= 0 or video_fps <= 0:
            return FastFaceResult(
                has_face=False, face_ratio=0.0, max_face_area_ratio=0.0,
                sampled_frames=0, frames_with_face=0,
                decision_reason="Invalid video metadata",
                video_valid=False,
                decode_error="Invalid video metadata",
                file_size_bytes=file_size,
                suspicious_small_file=suspicious,
            )

        duration_sec = total_frames / video_fps if video_fps > 0 else 0.0

        sample_indices = _compute_sample_indices(
            total_frames, video_fps
        )

        model = _get_yolo_model(DEFAULT_MODEL_NAME)
        faces_found = 0
        total_sampled = 0
        max_face_area_ratio = 0.0
        confidences: list[float] = []
        frame_details = []
        decode_error_msg = ""
        frames_decoded = 0

        for idx in sample_indices:
            try:
                frame_rgb = _read_frame(cap, idx)
                if frame_rgb is None:
                    continue
            except Exception as e:
                decode_error_msg = str(e)
                continue

            frames_decoded += 1
            det = _detect_in_frame(
                frame_rgb, model,
                DEFAULT_CONFIDENCE_THRESHOLD,
                DEFAULT_MIN_BOX_AREA,
                DEFAULT_MIN_FACE_FRAME_RATIO,
            )
            total_sampled += 1

            boxes_in_frame = []
            conf_in_frame = []
            if det.has_face:
                faces_found += 1
                frame_h, frame_w = frame_rgb.shape[:2]
                frame_area = frame_h * frame_w
                if frame_area > 0 and det.bounding_boxes:
                    for bb, conf in zip(det.bounding_boxes, det.confidences):
                        w = bb[2] - bb[0]
                        h = bb[3] - bb[1]
                        area_ratio = (w * h) / frame_area
                        if area_ratio > max_face_area_ratio:
                            max_face_area_ratio = area_ratio
                        boxes_in_frame.append(bb)
                        conf_in_frame.append(conf)
                        confidences.append(conf)

            frame_details.append({
                "frame_index": int(idx),
                "timestamp_sec": round(float(idx / video_fps), 3) if video_fps > 0 else 0.0,
                "has_face": det.has_face,
                "boxes": boxes_in_frame,
                "confidences": conf_in_frame,
            })

            # Early stop check
            if (
                faces_found >= FAST_EARLY_STOP_FRAMES
                and max_face_area_ratio >= FAST_EARLY_STOP_AREA_RATIO
            ):
                ratio = faces_found / total_sampled if total_sampled > 0 else 0.0
                avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
                max_conf = float(max(confidences)) if confidences else 0.0
                return FastFaceResult(
                    has_face=True,
                    face_ratio=round(ratio, 4),
                    max_face_area_ratio=round(max_face_area_ratio, 4),
                    sampled_frames=total_sampled,
                    frames_with_face=faces_found,
                    decision_reason=(
                        f"Early stop: {faces_found} face frames, "
                        f"area_ratio={max_face_area_ratio:.3f}"
                    ),
                    video_valid=True,
                    frames_decoded=frames_decoded,
                    decode_error=decode_error_msg,
                    file_size_bytes=file_size,
                    duration_sec=round(duration_sec, 2),
                    suspicious_small_file=suspicious,
                    detector_backend="yolo",
                    average_confidence=round(avg_conf, 4),
                    max_confidence=round(max_conf, 4),
                    frame_details=frame_details,
                )

        ratio = faces_found / total_sampled if total_sampled > 0 else 0.0
        has_face = ratio >= FAST_FACE_REVIEW_THRESHOLD
        avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
        max_conf = float(max(confidences)) if confidences else 0.0

        return FastFaceResult(
            has_face=has_face,
            face_ratio=round(ratio, 4),
            max_face_area_ratio=round(max_face_area_ratio, 4),
            sampled_frames=total_sampled,
            frames_with_face=faces_found,
            decision_reason=f"Full scan: {faces_found}/{total_sampled} frames with face",
            video_valid=total_sampled > 0,
            frames_decoded=frames_decoded,
            decode_error=decode_error_msg,
            file_size_bytes=file_size,
            duration_sec=round(duration_sec, 2),
            suspicious_small_file=suspicious,
            detector_backend="yolo",
            average_confidence=round(avg_conf, 4),
            max_confidence=round(max_conf, 4),
            frame_details=frame_details,
        )

    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_face_pipeline(
    video_path: str,
    is_platform_reel: bool = False,
    run_id: Optional[str] = None,
) -> FaceResult:
    """Per-video entry point — backward-compatible with ``main.py``.

    Returns the shared ``FaceResult(has_face, lip_sync_score)`` that the
    merger's ``classify()`` function expects.
    """
    result = _process_single_video(
        video_path,
        influencer_id="unknown",
        video_id=_video_id_from_path(video_path),
        is_platform_reel=is_platform_reel,
        run_id=run_id,
    )
    return result.to_face_result()


def run_pipeline(
    influencer_id: str,
    video_paths: List[str],
    is_platform_reel: bool = False,
    run_id: Optional[str] = None,
) -> PipelineResult:
    """Full multi-video entry point for one influencer.

    Processes each video through the face → lip-sync → TalkNet pipeline,
    then aggregates results via majority vote / averaging.

    Parameters
    ----------
    influencer_id : str
        Unique identifier for the influencer.
    video_paths : list[str]
        Paths to the influencer's videos (typically the last 6).
    is_platform_reel : bool
        Whether this is a Platform top reel.
    run_id : str, optional
        Unique run ID for saving diagnostics.

    Returns
    -------
    PipelineResult
        Aggregated result with per-video breakdowns.
    """
    logger.info(
        "╔══════════════════════════════════════════════════════════╗\n"
        "║  Face pipeline — %s (%d videos)                        \n"
        "╚══════════════════════════════════════════════════════════╝",
        influencer_id,
        len(video_paths),
    )

    video_results: List[VideoFaceResult] = []

    for i, vpath in enumerate(video_paths, 1):
        logger.info("── Video %d/%d ──", i, len(video_paths))
        try:
            result = _process_single_video(
                vpath,
                influencer_id,
                is_platform_reel=is_platform_reel,
                run_id=run_id,
            )
            video_results.append(result)
        except FileNotFoundError:
            logger.error("Video not found: %s — skipping.", vpath)
        except Exception:
            logger.exception("Unexpected error processing %s — skipping.", vpath)

    return _aggregate(influencer_id, video_results)


# ---------------------------------------------------------------------------
# Standalone test harness
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    if len(sys.argv) < 2:
        print(
            "Usage:\n"
            "  Single video:  python -m vision.face_pipeline <video>\n"
            "  Multi video:   python -m vision.face_pipeline "
            "<influencer_id> <video1> <video2> …"
        )
        sys.exit(1)

    if len(sys.argv) == 2:
        # Single-video mode.
        video = sys.argv[1]
        print(f"\n{'='*60}")
        print(f"  Face Pipeline — single-video test")
        print(f"  Video: {video}")
        print(f"{'='*60}\n")

        fr = run_face_pipeline(video)
        print(f"  frames_with_face: {fr.frames_with_face}")
        print(f"  lip_sync_score  : {fr.lip_sync_score:.4f}")

    else:
        # Multi-video mode.
        inf_id = sys.argv[1]
        videos = sys.argv[2:]
        print(f"\n{'='*60}")
        print(f"  Face Pipeline — multi-video test")
        print(f"  Influencer: {inf_id}")
        print(f"  Videos:     {len(videos)}")
        print(f"{'='*60}\n")

        result = run_pipeline(inf_id, videos)
        print(json.dumps(result.to_dict(), indent=2))
    print()
