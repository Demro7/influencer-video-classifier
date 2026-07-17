import os
import cv2
import numpy as np
import logging
import urllib.request
import mediapipe as mp
from typing import Tuple, Optional, Any

logger = logging.getLogger(__name__)

DEBUG_MEDIAPIPE = os.getenv("DEBUG_MEDIAPIPE", "0") == "1"
DEBUG_DIR = "debug_mediapipe_frames"

_LANDMARKER_INSTANCE = None

def get_mediapipe_landmarker():
    """
    Lazy singleton initialization of the MediaPipe FaceLandmarker in IMAGE mode
    with low thresholds for maximum tolerance.
    """
    global _LANDMARKER_INSTANCE
    if _LANDMARKER_INSTANCE is None:
        from mediapipe.tasks.python import vision

        # Ensure the model is available locally.
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "face_landmarker.task")

        if not os.path.exists(model_path):
            logger.info("Downloading MediaPipe face landmarker model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            urllib.request.urlretrieve(url, model_path)

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        logger.info(
            "MEDIAPIPE_CONFIG num_faces=1 min_face_detection_confidence=0.3 "
            "min_face_presence_confidence=0.3 min_tracking_confidence=0.3 model_path=%s",
            model_path
        )
        print(
            f"MEDIAPIPE_CONFIG num_faces=1 min_face_detection_confidence=0.3 "
            f"min_face_presence_confidence=0.3 min_tracking_confidence=0.3 model_path={model_path}"
        )
        _LANDMARKER_INSTANCE = vision.FaceLandmarker.create_from_options(options)
    return _LANDMARKER_INSTANCE

def expand_box(x1, y1, x2, y2, img_w, img_h, pad_ratio=0.45):
    """
    Pads the bounding box by the specified ratio on each side,
    clamped to image boundaries.
    """
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)

    pad_x = int(box_w * pad_ratio)
    pad_y = int(box_h * pad_ratio)

    nx1 = max(0, int(x1) - pad_x)
    ny1 = max(0, int(y1) - pad_y)
    nx2 = min(img_w, int(x2) + pad_x)
    ny2 = min(img_h, int(y2) + pad_y)

    return nx1, ny1, nx2, ny2

def bgr_to_mediapipe_rgb(frame_bgr):
    """
    Standard conversion of BGR frames to RGB contiguous uint8 arrays.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    return rgb

def save_debug_mediapipe_frame(video_id, frame_index, frame_bgr, crop_bgr=None):
    """
    Saves debug frames for visual inspection if DEBUG_MEDIAPIPE is enabled.
    Saves only the first 5 frames per video to prevent disk space issues.
    """
    if not DEBUG_MEDIAPIPE:
        return

    if frame_index >= 5:
        return

    os.makedirs(DEBUG_DIR, exist_ok=True)

    safe_video_id = str(video_id).replace("\\", "_").replace("/", "_").replace(":", "_")

    if frame_bgr is not None and frame_bgr.size > 0:
        cv2.imwrite(
            os.path.join(DEBUG_DIR, f"{safe_video_id}_frame_{frame_index}_full.jpg"),
            frame_bgr,
        )

    if crop_bgr is not None and crop_bgr.size > 0:
        cv2.imwrite(
            os.path.join(DEBUG_DIR, f"{safe_video_id}_frame_{frame_index}_crop.jpg"),
            crop_bgr,
        )

def detect_landmarks_trials(image_rgb: np.ndarray, input_type: str = "unknown") -> Tuple[Optional[Any], Optional[Tuple[int, int]]]:
    """
    Tries to detect landmarks on image_rgb:
    1. Original size
    2. Upscaled (1.5x)
    Returns (results, shape_used)
    """
    if image_rgb is None or image_rgb.size == 0:
        return None, None

    landmarker = get_mediapipe_landmarker()
    h, w = image_rgb.shape[:2]
    dtype = str(image_rgb.dtype)
    contiguous = image_rgb.flags['C_CONTIGUOUS']
    min_px = int(np.min(image_rgb)) if image_rgb.size > 0 else 0
    max_px = int(np.max(image_rgb)) if image_rgb.size > 0 else 0
    
    # Trial 1: Original size
    try:
        logger.info(
            "MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type=%s_trial1 shape=%dx%d dtype=%s min_pixel=%d max_pixel=%d contiguous=%s color_format=RGB",
            input_type, w, h, dtype, min_px, max_px, contiguous
        )
        print(
            f"MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type={input_type}_trial1 shape={w}x{h} dtype={dtype} min_pixel={min_px} max_pixel={max_px} contiguous={contiguous} color_format=RGB"
        )
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb, dtype=np.uint8))
        results = landmarker.detect(mp_image)
        
        detected_faces_count = len(results.face_landmarks) if results and results.face_landmarks else 0
        landmark_count = len(results.face_landmarks[0]) if detected_faces_count > 0 else 0
        
        logger.info(
            "MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type=%s_trial1 result_detected_faces=%d landmark_count=%d",
            input_type, detected_faces_count, landmark_count
        )
        print(
            f"MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type={input_type}_trial1 result_detected_faces={detected_faces_count} landmark_count={landmark_count}"
        )
        
        if results and results.face_landmarks:
            return results, (h, w)
    except Exception as e:
        logger.warning(f"MediaPipe failed on original size: {e}")
        logger.info(
            "MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type=%s_trial1 exception=%s",
            input_type, str(e)
        )
        print(f"MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type={input_type}_trial1 exception={e}")

    # Trial 2: Upscaled (1.5x)
    try:
        resized = cv2.resize(image_rgb, (int(w * 1.5), int(h * 1.5)))
        rh, rw = resized.shape[:2]
        rdtype = str(resized.dtype)
        rcontiguous = resized.flags['C_CONTIGUOUS']
        rmin_px = int(np.min(resized)) if resized.size > 0 else 0
        rmax_px = int(np.max(resized)) if resized.size > 0 else 0
        
        logger.info(
            "MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type=%s_trial2 shape=%dx%d dtype=%s min_pixel=%d max_pixel=%d contiguous=%s color_format=RGB",
            input_type, rw, rh, rdtype, rmin_px, rmax_px, rcontiguous
        )
        print(
            f"MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type={input_type}_trial2 shape={rw}x{rh} dtype={rdtype} min_pixel={rmin_px} max_pixel={rmax_px} contiguous={rcontiguous} color_format=RGB"
        )
        
        mp_image_resized = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(resized, dtype=np.uint8))
        results = landmarker.detect(mp_image_resized)
        
        detected_faces_count = len(results.face_landmarks) if results and results.face_landmarks else 0
        landmark_count = len(results.face_landmarks[0]) if detected_faces_count > 0 else 0
        
        logger.info(
            "MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type=%s_trial2 result_detected_faces=%d landmark_count=%d",
            input_type, detected_faces_count, landmark_count
        )
        print(
            f"MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type={input_type}_trial2 result_detected_faces={detected_faces_count} landmark_count={landmark_count}"
        )
        
        if results and results.face_landmarks:
            return results, (rh, rw)
    except Exception as e:
        logger.warning(f"MediaPipe failed on upscaled size: {e}")
        logger.info(
            "MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type=%s_trial2 exception=%s",
            input_type, str(e)
        )
        print(f"MEDIAPIPE_LANDMARK_DIAGNOSTIC input_type={input_type}_trial2 exception={e}")

    return None, None

def validate_face_with_mediapipe(
    frame_bgr: np.ndarray, 
    bbox: Tuple[float, float, float, float]
) -> Tuple[Optional[Any], Optional[Tuple[int, int]], str, Optional[np.ndarray], dict]:
    """
    Orchestrates face landmark detection in the required order:
    1. Padded crop original size (upscaled to >=128x128 if <64 min dim)
    2. Padded crop upscaled (1.5x trial within detect_landmarks_trials)
    3. Full frame original size
    4. Full frame upscaled (1.5x trial within detect_landmarks_trials)
    Returns (results, shape_used, source_used, crop_bgr, crop_info)
    """
    crop_info = {
        "crop_w": 0,
        "crop_h": 0,
        "crop_too_small": False,
        "upscaled_crop_used": False,
        "full_frame_fallback_used": False,
    }

    if frame_bgr is None or frame_bgr.size == 0:
        return None, None, "failed", None, crop_info

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox

    # Expand box with pad_ratio 0.45
    nx1, ny1, nx2, ny2 = expand_box(x1, y1, x2, y2, w, h, pad_ratio=0.45)
    
    crop_bgr = None
    if nx2 > nx1 and ny2 > ny1:
        crop_bgr = frame_bgr[ny1:ny2, nx1:nx2]

    crop_w = 0
    crop_h = 0
    crop_too_small = False
    upscaled_crop_used = False
    full_frame_fallback_used = False

    if crop_bgr is not None and crop_bgr.size > 0:
        crop_h, crop_w = crop_bgr.shape[:2]
        crop_info["crop_w"] = crop_w
        crop_info["crop_h"] = crop_h
        min_dim = min(crop_w, crop_h)
        if min_dim > 0 and min_dim < 64:
            crop_too_small = True
            crop_info["crop_too_small"] = True
            # upscale crop to at least 128x128 preserving aspect ratio
            scale = 128.0 / min_dim
            new_w = int(round(crop_w * scale))
            new_h = int(round(crop_h * scale))
            crop_bgr_to_use = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            upscaled_crop_used = True
            crop_info["upscaled_crop_used"] = True
        else:
            crop_bgr_to_use = crop_bgr

        # Log crop diagnostics before MediaPipe
        logger.info(
            "MEDIAPIPE_CROP_INFO original_frame=%dx%d bbox=(%.1f,%.1f,%.1f,%.1f) "
            "crop=%dx%d crop_too_small=%s upscaled_crop_used=%s full_frame_fallback_used=False",
            w, h, x1, y1, x2, y2, crop_w, crop_h, crop_too_small, upscaled_crop_used
        )

        crop_rgb = bgr_to_mediapipe_rgb(crop_bgr_to_use)
        results, shape_used = detect_landmarks_trials(crop_rgb, input_type="upscaled_crop" if upscaled_crop_used else "crop")
        
        if results is not None:
            # If shape_used is larger than crop_rgb shape, then the 1.5x trial was used
            if shape_used is not None and shape_used[0] > crop_rgb.shape[0]:
                upscaled_crop_used = True
                crop_info["upscaled_crop_used"] = True
            return results, shape_used, "crop", crop_bgr, crop_info

    # Fallback to original full-resolution frame
    full_frame_fallback_used = True
    crop_info["full_frame_fallback_used"] = True

    # Log crop diagnostics for full-frame fallback
    logger.info(
        "MEDIAPIPE_CROP_INFO original_frame=%dx%d bbox=(%.1f,%.1f,%.1f,%.1f) "
        "crop=%dx%d crop_too_small=%s upscaled_crop_used=%s full_frame_fallback_used=True",
        w, h, x1, y1, x2, y2, crop_w, crop_h, crop_too_small, upscaled_crop_used
    )

    frame_rgb = bgr_to_mediapipe_rgb(frame_bgr)
    results, shape_used = detect_landmarks_trials(frame_rgb, input_type="full_frame")
    if results is not None:
        return results, shape_used, "full_frame", crop_bgr, crop_info

    return None, None, "failed", crop_bgr, crop_info

def decide_face_validation_status(
    yolo_frames: int,
    total_frames: int,
    landmark_valid_frames: int,
    lip_sync_score: float,
    multiple_faces_inconsistent: bool = False,
) -> dict:
    """
    Decide the final face validation details and status based on evidence.
    """
    yolo_face_ratio = (yolo_frames / total_frames) if total_frames > 0 else 0.0

    # validated_face_frames and validated_face_ratio represent MediaPipe validation only.
    # Do not overwrite validated_face_frames with YOLO frames.
    validated = landmark_valid_frames
    validated_ratio = (validated / total_frames) if total_frames > 0 else 0.0

    # 1. Check for VALIDATED_BY_MEDIAPIPE
    if landmark_valid_frames >= 3:
        status = "VALIDATED_BY_MEDIAPIPE"
        effective_face_ratio = yolo_face_ratio
        effective_face_frames = yolo_frames
        face_presence_source = "mediapipe_supported_yolo"
    # 2. Check for YOLO_STRONG_MEDIAPIPE_UNCLEAR
    elif yolo_face_ratio >= 0.70 and landmark_valid_frames == 0:
        status = "YOLO_STRONG_MEDIAPIPE_UNCLEAR"
        effective_face_ratio = yolo_face_ratio
        effective_face_frames = yolo_frames
        face_presence_source = "yolo_fallback"
    # 3. Check for YOLO_PARTIAL_MEDIAPIPE_UNCLEAR
    elif yolo_face_ratio >= 0.30 and landmark_valid_frames == 0:
        status = "YOLO_PARTIAL_MEDIAPIPE_UNCLEAR"
        effective_face_ratio = yolo_face_ratio
        effective_face_frames = yolo_frames
        face_presence_source = "yolo_fallback"
    # 4. Check for YOLO_PARTIAL_MEDIAPIPE_PARTIAL
    elif yolo_face_ratio >= 0.30 and landmark_valid_frames > 0:
        status = "YOLO_PARTIAL_MEDIAPIPE_PARTIAL"
        effective_face_ratio = yolo_face_ratio
        effective_face_frames = yolo_frames
        face_presence_source = "yolo_fallback"
    # 5. Check for face not present / rejection cases
    else:
        if yolo_frames > 0:
            if yolo_face_ratio < 0.30 or multiple_faces_inconsistent:
                status = "REJECTED_FALSE_FACE"
            else:
                status = "NO_RELIABLE_FACE"
        else:
            status = "NO_RELIABLE_FACE"
        effective_face_ratio = 0.0
        effective_face_frames = 0
        face_presence_source = "none"

    return {
        "yolo_frames_with_face": yolo_frames,
        "yolo_face_ratio": round(yolo_face_ratio, 4),
        "landmark_valid_frames": landmark_valid_frames,
        "validated_face_frames": validated,
        "validated_face_ratio": round(validated_ratio, 4),
        "effective_face_ratio": round(effective_face_ratio, 4),
        "effective_face_frames": effective_face_frames,
        "face_presence_source": face_presence_source,
        "face_validation_status": status,
    }
