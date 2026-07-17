from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


from src.shared.runtime_paths import get_yunet_model_path

YUNET_MODEL_PATH = get_yunet_model_path()

FAST_MAX_SAMPLE_FRAMES: int = 20
FAST_SAMPLE_FPS: float = 0.5
FAST_EARLY_STOP_FRAMES: int = 3
FAST_EARLY_STOP_AREA_RATIO: float = 0.03
YUNET_SCORE_THRESHOLD: float = float(os.getenv("YUNET_SCORE_THRESHOLD", "0.60"))
YUNET_NMS_THRESHOLD: float = float(os.getenv("YUNET_NMS_THRESHOLD", "0.30"))
YUNET_TOP_K: int = int(os.getenv("YUNET_TOP_K", "5000"))


@dataclass
class YuNetFastFaceResult:
    has_face: bool
    face_ratio: float
    max_face_area_ratio: float
    sampled_frames: int
    frames_with_face: int
    decision_reason: str = ""
    video_valid: bool = True
    frames_decoded: int = 0
    decode_error: str = ""
    file_size_bytes: int = 0
    duration_sec: float = 0.0
    suspicious_small_file: bool = False
    detector_backend: str = "yunet"
    average_confidence: float = 0.0
    max_confidence: float = 0.0
    frame_details: list[dict] = field(default_factory=list)


def yunet_model_exists(model_path: Optional[str] = None) -> bool:
    return os.path.isfile(model_path or YUNET_MODEL_PATH)


def _sample_indices(total_frames: int, fps: float) -> list[int]:
    stride = max(int(round(fps / FAST_SAMPLE_FPS)), 1)
    indices = list(range(0, total_frames, stride))
    if len(indices) > FAST_MAX_SAMPLE_FRAMES:
        step = len(indices) / FAST_MAX_SAMPLE_FRAMES
        indices = [indices[int(i * step)] for i in range(FAST_MAX_SAMPLE_FRAMES)]
    return indices


class YuNetFastDetector:
    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = model_path or YUNET_MODEL_PATH
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"YuNet model not found: {self.model_path}. "
                "Set YUNET_MODEL_PATH or place face_detection_yunet_2023mar.onnx under models/."
            )
        self.detector = cv2.FaceDetectorYN.create(
            self.model_path,
            "",
            (320, 320),
            YUNET_SCORE_THRESHOLD,
            YUNET_NMS_THRESHOLD,
            YUNET_TOP_K,
        )

    def detect_video(self, video_path: str) -> YuNetFastFaceResult:
        file_size = 0
        try:
            if os.path.isfile(video_path):
                file_size = os.path.getsize(video_path)
        except Exception:
            pass
        suspicious = file_size < 100 * 1024 if file_size > 0 else False

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return YuNetFastFaceResult(
                has_face=False,
                face_ratio=0.0,
                max_face_area_ratio=0.0,
                sampled_frames=0,
                frames_with_face=0,
                decision_reason="Cannot open video file",
                video_valid=False,
                decode_error="Cannot open video file",
                file_size_bytes=file_size,
                suspicious_small_file=suspicious,
            )

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if total_frames <= 0 or fps <= 0:
                return YuNetFastFaceResult(
                    has_face=False,
                    face_ratio=0.0,
                    max_face_area_ratio=0.0,
                    sampled_frames=0,
                    frames_with_face=0,
                    decision_reason="Invalid video metadata",
                    video_valid=False,
                    decode_error="Invalid video metadata",
                    file_size_bytes=file_size,
                    suspicious_small_file=suspicious,
                )

            duration_sec = total_frames / fps if fps > 0 else 0.0

            faces_found = 0
            sampled = 0
            max_area_ratio = 0.0
            confidences: list[float] = []
            frame_details = []
            decode_error_msg = ""
            frames_decoded = 0

            for frame_index in _sample_indices(total_frames, fps):
                try:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                except Exception as e:
                    decode_error_msg = str(e)
                    continue

                frames_decoded += 1
                h, w = frame.shape[:2]
                if h <= 0 or w <= 0:
                    continue

                self.detector.setInputSize((w, h))
                _, faces = self.detector.detect(frame)
                sampled += 1

                has_face_in_frame = False
                boxes_in_frame = []
                conf_in_frame = []

                if faces is not None and len(faces) > 0:
                    faces_found += 1
                    has_face_in_frame = True
                    frame_area = float(w * h)
                    for face in np.asarray(faces):
                        x, y, bw, bh = [float(v) for v in face[:4]]
                        score = float(face[-1])
                        confidences.append(score)
                        
                        x1 = max(0.0, x)
                        y1 = max(0.0, y)
                        x2 = min(float(w), x + bw)
                        y2 = min(float(h), y + bh)
                        
                        area_ratio = max(0.0, bw) * max(0.0, bh) / frame_area
                        max_area_ratio = max(max_area_ratio, area_ratio)
                        
                        boxes_in_frame.append([x1, y1, x2, y2])
                        conf_in_frame.append(score)

                frame_details.append({
                    "frame_index": int(frame_index),
                    "timestamp_sec": round(float(frame_index / fps), 3) if fps > 0 else 0.0,
                    "has_face": has_face_in_frame,
                    "boxes": boxes_in_frame,
                    "confidences": conf_in_frame,
                })

                if faces_found >= FAST_EARLY_STOP_FRAMES and max_area_ratio >= FAST_EARLY_STOP_AREA_RATIO:
                    ratio = faces_found / sampled if sampled > 0 else 0.0
                    avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
                    max_conf = float(max(confidences)) if confidences else 0.0
                    return YuNetFastFaceResult(
                        has_face=ratio >= 0.10 or max_area_ratio >= FAST_EARLY_STOP_AREA_RATIO,
                        face_ratio=round(ratio, 4),
                        max_face_area_ratio=round(max_area_ratio, 4),
                        sampled_frames=sampled,
                        frames_with_face=faces_found,
                        decision_reason=(
                            f"YuNet early stop: {faces_found} face frames, "
                            f"area_ratio={max_area_ratio:.3f}"
                        ),
                        video_valid=True,
                        frames_decoded=frames_decoded,
                        decode_error=decode_error_msg,
                        file_size_bytes=file_size,
                        duration_sec=round(duration_sec, 2),
                        suspicious_small_file=suspicious,
                        detector_backend="yunet",
                        average_confidence=round(avg_conf, 4),
                        max_confidence=round(max_conf, 4),
                        frame_details=frame_details,
                    )

            face_ratio = faces_found / sampled if sampled else 0.0
            avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
            max_conf = float(max(confidences)) if confidences else 0.0
            has_face = face_ratio >= 0.10 or max_area_ratio >= FAST_EARLY_STOP_AREA_RATIO

            return YuNetFastFaceResult(
                has_face=has_face,
                face_ratio=round(face_ratio, 4),
                max_face_area_ratio=round(max_area_ratio, 4),
                sampled_frames=sampled,
                frames_with_face=faces_found,
                decision_reason=(
                    f"YuNet scan: {faces_found}/{sampled} frames with face, "
                    f"avg_conf={avg_conf:.3f}, max_conf={max_conf:.3f}, area={max_area_ratio:.3f}"
                ),
                video_valid=sampled > 0,
                frames_decoded=frames_decoded,
                decode_error=decode_error_msg,
                file_size_bytes=file_size,
                duration_sec=round(duration_sec, 2),
                suspicious_small_file=suspicious,
                detector_backend="yunet",
                average_confidence=round(avg_conf, 4),
                max_confidence=round(max_conf, 4),
                frame_details=frame_details,
            )
        finally:
            cap.release()
