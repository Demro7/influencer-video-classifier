"""
face_detector.py — Detect whether a human face appears in a video.

Uses YOLOv11-face (via the ``ultralytics`` library) to run face detection on
sampled frames.  A multi-frame voting strategy prevents false positives from
single-frame artefacts and false negatives from brief occlusions.

Design decisions
----------------
* **Frame sampling**: Processing every frame of a 30 fps × 60 s video is
  1 800 forward passes — far too expensive.  We sample at a configurable stride
  (default: 1 fps) and only need a *fraction* of sampled frames to contain a
  face to declare the video "has_face".
* **YOLOv11-face**: Chosen for its superior speed/accuracy trade-off compared
  to MTCNN.  The ``ultralytics`` package provides a clean API and automatic
  weight downloading.  If the model file is not present locally it will be
  fetched on the first run.
* **GPU auto-detection**: Runs on CUDA when available, falls back to CPU.

Output contract
---------------
The public function ``detect_face`` returns ``bool``.
The richer ``detect_face_detailed`` returns a ``FaceDetectionResult`` dataclass
that downstream modules (lip_sync_checker, talknet_disambiguator) can consume
directly — avoiding redundant re-detection.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from src.shared.runtime_paths import get_yolo_model_path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
# YOLOv11 model variant.  "yolo11n.pt" is the nano (fastest) variant.
# Swap with "yolo11s.pt" or "yolo11m.pt" for higher accuracy.
DEFAULT_MODEL_NAME: str = get_yolo_model_path()

# Minimum YOLO confidence to consider a detection valid.
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.75

# How many frames per second of video to sample.  1 fps is a good balance
# between accuracy and throughput on a single GPU.
DEFAULT_SAMPLE_FPS: float = 1.0

# Fraction of sampled frames that must contain a face for the video-level
# verdict to be ``has_face = True``.
DEFAULT_VOTE_THRESHOLD: float = 0.40

# Minimum bounding-box area (width × height in pixels) — filters out tiny
# spurious detections.
DEFAULT_MIN_BOX_AREA: int = 1600  # e.g. 40×40

# Minimum face bbox area as a fraction of the total frame area.
# Faces smaller than this are likely background bystanders, not the influencer.
# 0.015 = 1.5% of frame area ≈ 130×130 in a 1080p frame.
DEFAULT_MIN_FACE_FRAME_RATIO: float = 0.015


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class FrameDetection:
    """Detection result for a single video frame."""

    frame_index: int
    timestamp_sec: float
    has_face: bool
    bounding_boxes: List[List[float]] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)

    def best_box(self) -> Optional[List[float]]:
        """Return the bounding box with the highest confidence, or None."""
        if not self.confidences:
            return None
        idx = int(np.argmax(self.confidences))
        return self.bounding_boxes[idx]

    def best_confidence(self) -> float:
        """Return the highest detection confidence, or 0.0."""
        return float(max(self.confidences)) if self.confidences else 0.0


@dataclass
class FaceDetectionResult:
    """Aggregated face-detection result for an entire video.

    Attributes
    ----------
    detection_ratio : float
        Fraction of sampled frames that contain at least one detected face
        (0.0 – 1.0).
    total_frames_sampled : int
        How many frames were actually sampled from the video.
    frame_detections : list[FrameDetection]
        Per-frame results (useful for lip-sync and TalkNet downstream).
    video_fps : float
        The native frame rate of the video file.
    """

    detection_ratio: float
    total_frames_sampled: int
    frame_detections: List[FrameDetection] = field(default_factory=list)
    video_fps: float = 0.0


# ---------------------------------------------------------------------------
# YOLO model singleton (lazy-loaded)
# ---------------------------------------------------------------------------
_yolo_model: Optional[YOLO] = None
_device: Optional[torch.device] = None


def _get_device() -> torch.device:
    """Resolve the best available device (CUDA → CPU)."""
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Face detector using device: %s", _device)
    return _device


def _get_yolo_model(model_name: str = DEFAULT_MODEL_NAME) -> YOLO:
    """Return a lazily-initialised YOLOv11-face model.

    On the first call the model weights are downloaded automatically by the
    ``ultralytics`` library if they are not already cached locally.
    We keep a module-level singleton so we don't reload weights on every call.
    """
    global _yolo_model
    if _yolo_model is None:
        device = _get_device()
        logger.info("Loading YOLO model '%s' on %s …", model_name, device)
        _yolo_model = YOLO(model_name)
        # Move model to the resolved device.
        _yolo_model.to(device)
        logger.info("YOLO model ready.")
    return _yolo_model


# ---------------------------------------------------------------------------
# Frame sampling helpers
# ---------------------------------------------------------------------------
def _compute_sample_indices(
    total_frames: int,
    video_fps: float,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    num_frames: int = 60,
) -> List[int]:
    """Return a sorted list of 0-based frame indices to sample.

    Parameters
    ----------
    total_frames : int
        Total frame count reported by the video.
    video_fps : float
        Native frame rate of the video.
    sample_fps : float
        Desired number of frames to sample per second of video.
    num_frames : int
        The exact number of frames to sample.

    Returns
    -------
    list[int]
        Deterministic, sorted frame indices.
    """
    if total_frames <= 0:
        return [0] * num_frames

    return np.linspace(0, total_frames - 1, num=num_frames, dtype=int).tolist()


def _read_frame(cap: cv2.VideoCapture, frame_index: int) -> Optional[np.ndarray]:
    """Seek to *frame_index* and return the frame as an RGB numpy array."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame_bgr = cap.read()
    if not ret or frame_bgr is None:
        return None
    # YOLO expects BGR by default, but we convert to RGB for consistency
    # across the pipeline.  ``model.predict`` handles the conversion internally.
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Core detection logic
# ---------------------------------------------------------------------------
def _detect_in_frame(
    frame_rgb: np.ndarray,
    model: YOLO,
    confidence_threshold: float,
    min_box_area: int,
    min_face_frame_ratio: float = DEFAULT_MIN_FACE_FRAME_RATIO,
) -> FrameDetection:
    """Run YOLOv11-face on a single RGB frame and return a ``FrameDetection``.

    The ``frame_index`` and ``timestamp_sec`` fields are set to 0 by default;
    callers should overwrite them with the correct values.
    """
    results = model.predict(
        source=frame_rgb,
        conf=confidence_threshold,
        verbose=False,
    )

    detection = FrameDetection(frame_index=0, timestamp_sec=0.0, has_face=False)

    if not results or len(results) == 0:
        return detection

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return detection

    frame_h, frame_w = frame_rgb.shape[:2]
    frame_area = frame_h * frame_w

    for box_data in result.boxes:
        xyxy = box_data.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
        conf = float(box_data.conf[0].cpu().numpy())

        w = xyxy[2] - xyxy[0]
        h = xyxy[3] - xyxy[1]
        box_area = w * h

        if box_area < min_box_area:
            continue

        # Skip faces that are too small relative to the frame — likely
        # background bystanders, not the influencer.
        if frame_area > 0 and (box_area / frame_area) < min_face_frame_ratio:
            continue

        detection.bounding_boxes.append(xyxy.tolist())
        detection.confidences.append(conf)

    detection.has_face = len(detection.confidences) > 0
    return detection


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def detect_face_detailed(
    video_path: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    min_box_area: int = DEFAULT_MIN_BOX_AREA,
    num_frames: int = 60,
) -> FaceDetectionResult:
    """Analyse *video_path* and return a rich face-detection result.

    Parameters
    ----------
    video_path : str
        Path (or URL) to the video file.
    model_name : str
        YOLO model variant to use (e.g. ``"yolo11n-face.pt"``).
    sample_fps : float
        Frames to sample per second of video.
    confidence_threshold : float
        Minimum YOLO confidence to accept a face detection.
    vote_threshold : float
        Fraction of sampled frames that must contain a face for the
        video-level ``has_face`` to be True.
    min_box_area : int
        Minimum bounding-box area in pixels to accept a detection.
    num_frames : int
        The exact number of frames to sample.

    Returns
    -------
    FaceDetectionResult
        Video-level verdict plus per-frame detection details.

    Raises
    ------
    FileNotFoundError
        If the video cannot be opened by OpenCV.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
        logger.info(
            "Opened video: %s | %d frames @ %.1f fps",
            video_path,
            total_frames,
            video_fps,
        )

        sample_indices = _compute_sample_indices(total_frames, video_fps, sample_fps, num_frames=num_frames)
        if not sample_indices:
            logger.warning("No frames to sample in %s", video_path)
            return FaceDetectionResult(
                detection_ratio=0.0,
                total_frames_sampled=0,
                video_fps=video_fps,
            )

        model = _get_yolo_model(model_name)
        frame_detections: List[FrameDetection] = []
        faces_found = 0

        for idx in sample_indices:
            frame_rgb = _read_frame(cap, idx)
            if frame_rgb is None:
                logger.debug("Could not read frame %d, appending dummy failed detection.", idx)
                det = FrameDetection(
                    frame_index=idx,
                    timestamp_sec=round(idx / video_fps, 3) if video_fps > 0 else 0.0,
                    has_face=False
                )
                frame_detections.append(det)
                continue

            det = _detect_in_frame(frame_rgb, model, confidence_threshold, min_box_area)
            det.frame_index = idx
            det.timestamp_sec = round(idx / video_fps, 3) if video_fps > 0 else 0.0
            frame_detections.append(det)

            if det.has_face:
                faces_found += 1

        total_sampled = len(frame_detections)
        ratio = faces_found / total_sampled if total_sampled > 0 else 0.0

        logger.info(
            "Face detection complete: %d/%d frames with face (%.1f%%)",
            faces_found,
            total_sampled,
            ratio * 100,
        )

        return FaceDetectionResult(
            detection_ratio=round(ratio, 4),
            total_frames_sampled=total_sampled,
            frame_detections=frame_detections,
            video_fps=video_fps,
        )

    finally:
        cap.release()


def detect_face_detailed_second_pass(
    video_path: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    num_frames: int = 120,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    vote_threshold: float = DEFAULT_VOTE_THRESHOLD,
    min_box_area: int = DEFAULT_MIN_BOX_AREA,
    min_face_frame_ratio: float = DEFAULT_MIN_FACE_FRAME_RATIO,
    scale_factor: float = 2.0,
) -> FaceDetectionResult:
    """Analyse video_path using a second-pass crop & upscale strategy.
    Runs YOLO on:
      - Full Frame (upscaled)
      - Upper Half (upscaled)
      - Lower Half (upscaled)
      - Center Vertical Crop (upscaled)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
        logger.info(
            "Opened video for second pass: %s | %d frames @ %.1f fps",
            video_path,
            total_frames,
            video_fps,
        )

        sample_indices = _compute_sample_indices(total_frames, video_fps, num_frames=num_frames)
        if not sample_indices:
            logger.warning("No frames to sample in second pass of %s", video_path)
            return FaceDetectionResult(
                detection_ratio=0.0,
                total_frames_sampled=0,
                video_fps=video_fps,
            )

        model = _get_yolo_model(model_name)
        frame_detections: List[FrameDetection] = []
        faces_found = 0

        for idx in sample_indices:
            frame_rgb = _read_frame(cap, idx)
            if frame_rgb is None:
                det = FrameDetection(
                    frame_index=idx,
                    timestamp_sec=round(idx / video_fps, 3) if video_fps > 0 else 0.0,
                    has_face=False
                )
                frame_detections.append(det)
                continue

            h, w = frame_rgb.shape[:2]
            full_frame_area = h * w

            # Define regions: [y_start, y_end, x_start, x_end, name]
            regions = [
                (0, h, 0, w, "full"),
                (0, h // 2, 0, w, "upper_half"),
                (h // 2, h, 0, w, "lower_half"),
                (0, h, w // 4, 3 * w // 4, "center_vertical"),
                (h // 4, 3 * h // 4, w // 4, 3 * w // 4, "center_box"),
            ]

            best_det_for_frame = None

            for y1, y2, x1, x2, r_name in regions:
                crop = frame_rgb[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                ch, cw = crop.shape[:2]
                crop_resized = cv2.resize(
                    crop, 
                    (int(cw * scale_factor), int(ch * scale_factor)), 
                    interpolation=cv2.INTER_LINEAR
                )

                # Use a slightly more lenient area threshold on crops if needed, but defaults are fine
                det = _detect_in_frame(
                    crop_resized, model, confidence_threshold, min_box_area, min_face_frame_ratio
                )
                if det.has_face:
                    # Map bounding boxes back to original frame coordinates
                    mapped_boxes = []
                    mapped_confs = []
                    for bb, conf in zip(det.bounding_boxes, det.confidences):
                        bx1 = bb[0] / scale_factor + x1
                        by1 = bb[1] / scale_factor + y1
                        bx2 = bb[2] / scale_factor + x1
                        by2 = bb[3] / scale_factor + y1
                        mapped_boxes.append([bx1, by1, bx2, by2])
                        mapped_confs.append(conf)

                    det.bounding_boxes = mapped_boxes
                    det.confidences = mapped_confs

                    if best_det_for_frame is None or det.best_confidence() > best_det_for_frame.best_confidence():
                        best_det_for_frame = det

            if best_det_for_frame is not None and best_det_for_frame.has_face:
                best_det_for_frame.frame_index = idx
                best_det_for_frame.timestamp_sec = round(idx / video_fps, 3) if video_fps > 0 else 0.0
                frame_detections.append(best_det_for_frame)
                faces_found += 1
            else:
                det = FrameDetection(
                    frame_index=idx,
                    timestamp_sec=round(idx / video_fps, 3) if video_fps > 0 else 0.0,
                    has_face=False
                )
                frame_detections.append(det)

        total_sampled = len(frame_detections)
        ratio = faces_found / total_sampled if total_sampled > 0 else 0.0

        logger.info(
            "Second-pass face detection complete: %d/%d frames with face (%.1f%%)",
            faces_found,
            total_sampled,
            ratio * 100,
        )

        return FaceDetectionResult(
            detection_ratio=round(ratio, 4),
            total_frames_sampled=total_sampled,
            frame_detections=frame_detections,
            video_fps=video_fps,
        )

    finally:
        cap.release()


def detect_face(video_path: str) -> bool:
    """Return True if any face is detected in the video.

    This is the simple API consumed by ``face_pipeline.py``.
    Internally delegates to ``detect_face_detailed`` with default parameters.
    """
    result = detect_face_detailed(video_path)
    return result.detection_ratio > 0.0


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
        print("Usage: python -m vision.face_detector <video_path>")
        sys.exit(1)

    test_video = sys.argv[1]
    print(f"\n{'='*60}")
    print(f"  Face Detector — standalone test  (YOLOv11-face)")
    print(f"  Video: {test_video}")
    print(f"{'='*60}\n")

    result = detect_face_detailed(test_video)

    print(f"  detection_ratio : {result.detection_ratio:.2%}")
    print(f"  frames_sampled  : {result.total_frames_sampled}")
    print(f"  video_fps       : {result.video_fps:.1f}")
    print()

    # Print per-frame summary table.
    print(f"  {'Frame':>6}  {'Time (s)':>9}  {'Face?':>6}  {'#Boxes':>6}  {'Best Conf':>10}")
    print(f"  {'-'*6}  {'-'*9}  {'-'*6}  {'-'*6}  {'-'*10}")
    for fd in result.frame_detections:
        best_conf = fd.best_confidence()
        print(
            f"  {fd.frame_index:>6}  {fd.timestamp_sec:>9.2f}  "
            f"{'  YES' if fd.has_face else '   NO':>6}  "
            f"{len(fd.bounding_boxes):>6}  {best_conf:>10.4f}"
        )
    print()
