"""
talknet_disambiguator.py — Resolve ambiguous lip-sync via active speaker detection.

Called **only** when a conflict arises: face detected + audio says speech +
lip_sync_score ≤ 0.6.  Purpose: decide if the visible face is the actual
speaker (→ Category 1) or just on-screen during a voice-over (→ Category 3).

Strategy
--------
1. **Primary — TalkNet model**: Crops the face region, extracts MFCC audio
   features, and runs an audio-visual active-speaker-detection network.
   Requires a pretrained checkpoint (see ``DEFAULT_MODEL_PATH``).
2. **Fallback — lagged cross-correlation heuristic**: If no TalkNet weights
   are available, re-analyses conflicted segments with MediaPipe lip landmarks
   at higher temporal resolution and checks cross-correlation at multiple
   time lags (catches A/V desync that fooled the initial lip-sync check).

Design
------
* Lazy-loaded singleton for the heavy TalkNet model.
* Only the conflicted temporal segment is processed — never the full video.
* GPU when available, CPU otherwise.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchaudio

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH: Path = Path(__file__).parent / "weights" / "talknet_asd.pth"
FACE_CROP_SIZE: Tuple[int, int] = (112, 112)
MFCC_N_COEFFS: int = 13
MFCC_SAMPLE_RATE: int = 16000
ANALYSIS_FPS: float = 10.0
SPEAKING_THRESHOLD: float = 0.5
CROP_PADDING_RATIO: float = 0.15          # extra padding around face bbox

# --- TASK-001 anti-false-positive thresholds ---
MFCC_WINDOW_SEC: float = 0.5              # window size for MFCC alignment check
MFCC_ALIGNMENT_THRESHOLD: float = 0.55    # min per-window alignment score
MFCC_MISALIGN_RATIO: float = 0.60         # if >60% windows misaligned → force Cat 2
SINGING_RATIO_THRESHOLD: float = 0.3      # PANNs singing ratio to block Cat 1
SPECTRAL_FLATNESS_THRESHOLD: float = 0.15 # music indicator
SPECTRAL_FLATNESS_SYNC_GATE: float = 0.75 # lip_sync must exceed this when flatness high
HEURISTIC_LAG_STEPS: List[int] = [-4, -2, -1, 0, 1, 2, 4]  # lag offsets in frames
HEURISTIC_CORRELATION_THRESHOLD: float = 0.05


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class DisambiguationResult:
    """Output of the TalkNet disambiguator.

    Attributes
    ----------
    is_speaking : bool
        Whether the visible face is the actual speaker.
    confidence : float
        How confident the prediction is (0.0 – 1.0).
    method : str
        ``"talknet"`` or ``"heuristic"`` — which path was used.
    frames_analysed : int
        Number of frames processed in the conflicted segment.
    """

    is_speaking: bool
    confidence: float
    method: str
    frames_analysed: int


# ---------------------------------------------------------------------------
# Official TalkNet-ASD model (SE-ResNet34 + Transformer cross-attention)
# ---------------------------------------------------------------------------
from .talknet_official import TalkNetOfficialModel, lossAV, lossA, lossV


class _OfficialTalkNetWrapper(nn.Module):
    """Wraps the official TalkNet-ASD model + lossAV head for inference."""

    def __init__(self):
        super().__init__()
        self.model = TalkNetOfficialModel()
        self.lossAV = lossAV()
        self.lossA = lossA()
        self.lossV = lossV()

    @torch.no_grad()
    def predict(self, audio_feature: torch.Tensor, visual_feature: torch.Tensor) -> float:
        """Run audio-visual inference and return speaking probability.

        Parameters
        ----------
        audio_feature : torch.Tensor
            MFCC features, shape (B, T, n_mfcc).
        visual_feature : torch.Tensor
            Face crops, shape (B, T, H, W) grayscale.

        Returns
        -------
        float
            Mean speaking score across all frames.
        """
        # Audio path
        audioEmbed = self.model.forward_audio_frontend(audio_feature)  # (B, T', 128)
        # Visual path
        visualEmbed = self.model.forward_visual_frontend(visual_feature)  # (T', B, 128) -> needs reshape

        # Match temporal dims
        min_t = min(audioEmbed.shape[1], visualEmbed.shape[1])
        audioEmbed = audioEmbed[:, :min_t, :]
        visualEmbed = visualEmbed[:, :min_t, :]

        # Cross attention
        audioEmbed, visualEmbed = self.model.forward_cross_attention(audioEmbed, visualEmbed)
        # Self attention fusion
        outsAV = self.model.forward_audio_visual_backend(audioEmbed, visualEmbed)  # (B*T, 256)
        # Classify
        scores = self.lossAV.forward(outsAV)  # numpy array of per-frame scores
        return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------
_device: Optional[torch.device] = None


def _get_device() -> torch.device:
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("TalkNet disambiguator using device: %s", _device)
    return _device


# ---------------------------------------------------------------------------
# TalkNet singleton
# ---------------------------------------------------------------------------
_model_instance: Optional[_OfficialTalkNetWrapper] = None
_model_available: Optional[bool] = None  # tri-state: None = not checked yet


def _get_model(model_path: Path = DEFAULT_MODEL_PATH) -> Optional[_OfficialTalkNetWrapper]:
    """Lazy-load the official TalkNet-ASD checkpoint. Returns None if unavailable."""
    global _model_instance, _model_available

    if _model_available is False:
        return None
    if _model_instance is not None:
        return _model_instance

    if not model_path.exists():
        logger.warning(
            "TalkNet weights not found at %s -- will use heuristic fallback.",
            model_path,
        )
        _model_available = False
        return None

    try:
        device = _get_device()
        _model_instance = _OfficialTalkNetWrapper()
        state = torch.load(model_path, map_location=device, weights_only=False)

        # Load with strict=False to skip optimizer state etc.
        result = _model_instance.load_state_dict(state, strict=False)

        missing_critical = [k for k in result.missing_keys
                           if not k.startswith("lossA.") and not k.startswith("lossV.")]
        if missing_critical:
            print(f"[TalkNet] WARNING: {len(missing_critical)} critical keys missing after load")
            for k in missing_critical[:5]:
                print(f"  - {k}")

        _model_instance.to(device).eval()
        _model_available = True
        print(f"[TalkNet] Official model loaded successfully from {model_path.name} "
              f"({len(result.unexpected_keys)} unused keys, "
              f"{len(result.missing_keys)} missing keys)")
        return _model_instance

    except Exception as exc:
        print(f"[TalkNet] Failed to load model: {exc} -- using heuristic fallback.")
        logger.warning("Failed to load TalkNet model: %s -- using heuristic.", exc)
        _model_available = False
        _model_instance = None
        return None


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------
def _crop_face(
    frame_bgr: np.ndarray,
    bbox: List[float],
    padding: float = CROP_PADDING_RATIO,
) -> np.ndarray:
    """Crop + pad + resize a face region to ``FACE_CROP_SIZE``."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * padding, bh * padding
    x1 = max(0, int(x1 - px))
    y1 = max(0, int(y1 - py))
    x2 = min(w, int(x2 + px))
    y2 = min(h, int(y2 + py))
    crop = frame_bgr[y1:y2, x1:x2]
    return cv2.resize(crop, FACE_CROP_SIZE)


def _extract_audio_mono(video_path: str) -> Tuple[np.ndarray, int]:
    """Return ``(mono_float32, sample_rate)`` from the video's audio track."""
    try:
        from moviepy import VideoFileClip
    except ImportError:
        from moviepy.editor import VideoFileClip

    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        return np.array([], dtype=np.float32), 0
    sr = clip.audio.fps
    arr = clip.audio.to_soundarray(fps=sr).astype(np.float32)
    clip.close()
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr, sr


def _audio_segment_mfcc(
    audio: np.ndarray, sr: int, start_sec: float, end_sec: float,
) -> torch.Tensor:
    """Return MFCC tensor ``(1, n_mfcc, T)`` for the given time span."""
    lo = max(0, int(start_sec * sr))
    hi = min(len(audio), int(end_sec * sr))
    segment = audio[lo:hi]
    if len(segment) < 400:
        segment = np.pad(segment, (0, 400 - len(segment)))
    waveform = torch.from_numpy(segment).unsqueeze(0)  # (1, samples)
    if sr != MFCC_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, MFCC_SAMPLE_RATE)
    transform = torchaudio.transforms.MFCC(
        sample_rate=MFCC_SAMPLE_RATE, n_mfcc=MFCC_N_COEFFS,
    )
    return transform(waveform)  # (1, n_mfcc, T)


# ---------------------------------------------------------------------------
# TASK-001: Anti-false-positive guards
# ---------------------------------------------------------------------------
def _check_mfcc_temporal_alignment(
    audio: np.ndarray,
    sr: int,
    mar_values: List[float],
    valid_times: List[float],
) -> dict:
    """MFCC temporal alignment check (TASK-001, guard 1).

    Splits the audio into 500ms windows and compares per-window speech
    energy against lip movement activity. If alignment is poor in >60%
    of windows, the face is likely lip-syncing to music, not speaking.

    Returns
    -------
    dict with keys:
        aligned : bool — True if alignment is acceptable
        misaligned_ratio : float — fraction of windows that are misaligned
        window_count : int — total number of windows evaluated
    """
    if len(mar_values) < 4 or len(audio) == 0 or sr == 0:
        return {"aligned": True, "misaligned_ratio": 0.0, "window_count": 0}

    # Compute lip movement signal (|ΔMAR|)
    mar = np.array(mar_values)
    lip_mov = np.abs(np.diff(mar))
    mov_times = valid_times[1:]

    if len(mov_times) < 2:
        return {"aligned": True, "misaligned_ratio": 0.0, "window_count": 0}

    t_start = mov_times[0]
    t_end = mov_times[-1]
    duration = t_end - t_start

    if duration < MFCC_WINDOW_SEC:
        return {"aligned": True, "misaligned_ratio": 0.0, "window_count": 0}

    # Split into 500ms windows
    n_windows = max(1, int(duration / MFCC_WINDOW_SEC))
    misaligned_count = 0

    for w in range(n_windows):
        w_start = t_start + w * MFCC_WINDOW_SEC
        w_end = w_start + MFCC_WINDOW_SEC

        # Lip movement activity in this window
        lip_in_window = [
            lm for lm, t in zip(lip_mov, mov_times)
            if w_start <= t < w_end
        ]
        if len(lip_in_window) < 1:
            continue

        lip_activity = float(np.mean(lip_in_window))

        # Speech energy in this window (RMS, not global envelope)
        lo = max(0, int(w_start * sr))
        hi = min(len(audio), int(w_end * sr))
        if lo >= hi:
            continue
        speech_energy = float(np.sqrt(np.mean(audio[lo:hi] ** 2)))

        # Per-window alignment: both should be active or both inactive
        lip_active = lip_activity > 0.003
        speech_active = speech_energy > 0.01

        if lip_active == speech_active:
            # Both active or both inactive → aligned
            alignment = 1.0
        elif lip_active and not speech_active:
            # Lips moving but no speech → lip-sync to music
            alignment = 0.2
        elif speech_active and not lip_active:
            # Speech but no lip movement → voice-over
            alignment = 0.3
        else:
            alignment = 0.5

        if alignment < MFCC_ALIGNMENT_THRESHOLD:
            misaligned_count += 1

    misaligned_ratio = misaligned_count / n_windows if n_windows > 0 else 0.0
    aligned = misaligned_ratio < MFCC_MISALIGN_RATIO

    logger.info(
        "MFCC alignment check: %d/%d windows misaligned (%.2f) → %s",
        misaligned_count, n_windows, misaligned_ratio,
        "ALIGNED" if aligned else "MISALIGNED",
    )

    return {
        "aligned": aligned,
        "misaligned_ratio": round(misaligned_ratio, 4),
        "window_count": n_windows,
    }


def _check_singing_detector(audio: np.ndarray, sr: int) -> dict:
    """PANNs singing detector check (TASK-001, guard 2).

    Uses PANNs CNN14 to detect singing in the audio. If singing_ratio > 0.3,
    lip-sync with a song is not evidence of own voice → block Category 1.

    Safe fallback: if PANNs/panns_inference is not installed, returns
    singing_ratio=0.0 and available=False.

    Returns
    -------
    dict with keys:
        singing_detected : bool
        singing_ratio : float
        available : bool — whether PANNs was available
    """
    if len(audio) == 0 or sr == 0:
        return {"singing_detected": False, "singing_ratio": 0.0, "available": False}

    try:
        import panns_inference
        from panns_inference import AudioTagging

        # Resample to 32kHz if needed (PANNs expects 32000)
        if sr != 32000:
            import torchaudio as ta
            waveform = torch.from_numpy(audio).unsqueeze(0)
            resampled = ta.functional.resample(waveform, sr, 32000)
            audio_32k = resampled.squeeze(0).numpy()
        else:
            audio_32k = audio

        at = AudioTagging(checkpoint_path=None, device='cpu')
        clipwise_output, _ = at.inference(audio_32k[np.newaxis, :])

        # AudioSet ontology: 'Singing' is typically index 458
        # Look for singing-related labels
        singing_indices = []
        try:
            labels = at.labels if hasattr(at, 'labels') else []
            for i, label in enumerate(labels):
                if 'singing' in label.lower() or 'vocal' in label.lower():
                    singing_indices.append(i)
        except Exception:
            # Fallback to known AudioSet indices for singing
            singing_indices = [458, 459]  # Singing, Choir

        if singing_indices and clipwise_output is not None:
            singing_scores = [float(clipwise_output[0, i]) for i in singing_indices if i < clipwise_output.shape[1]]
            singing_ratio = max(singing_scores) if singing_scores else 0.0
        else:
            singing_ratio = 0.0

        singing_detected = singing_ratio > SINGING_RATIO_THRESHOLD

        logger.info(
            "PANNs singing detector: singing_ratio=%.4f → %s",
            singing_ratio, "SINGING_DETECTED" if singing_detected else "no_singing",
        )

        return {
            "singing_detected": singing_detected,
            "singing_ratio": round(singing_ratio, 4),
            "available": True,
        }

    except ImportError:
        logger.warning(
            "PANNs/panns_inference not installed — singing detection skipped. "
            "Install with: pip install panns-inference (optional dependency)."
        )
        return {"singing_detected": False, "singing_ratio": 0.0, "available": False}

    except Exception as exc:
        logger.warning("PANNs singing detector failed: %s — skipping.", exc)
        return {"singing_detected": False, "singing_ratio": 0.0, "available": False}


def _check_spectral_flatness(audio: np.ndarray, sr: int) -> dict:
    """Spectral flatness guard (TASK-001, guard 3).

    Computes spectral flatness for the audio track. High flatness (>0.15)
    indicates music/noise rather than speech. When combined with a weak
    lip_sync_score, this is strong evidence of a false positive.

    Uses scipy.signal for spectral analysis with a safe fallback if
    scipy is unavailable.

    Returns
    -------
    dict with keys:
        flatness : float — mean spectral flatness
        is_music_like : bool — True if flatness exceeds threshold
        available : bool
    """
    if len(audio) == 0 or sr == 0:
        return {"flatness": 0.0, "is_music_like": False, "available": False}

    try:
        # Try librosa first (most accurate)
        import librosa
        flatness = librosa.feature.spectral_flatness(y=audio, n_fft=2048, hop_length=512)
        mean_flatness = float(np.mean(flatness))

    except ImportError:
        try:
            # Fallback: manual computation using numpy FFT
            # Spectral flatness = geometric mean / arithmetic mean of power spectrum
            frame_length = min(2048, len(audio))
            hop_length = frame_length // 4
            flatness_values = []

            for start in range(0, len(audio) - frame_length, hop_length):
                frame = audio[start:start + frame_length]
                # Apply Hann window
                window = np.hanning(frame_length)
                windowed = frame * window
                # Power spectrum
                spectrum = np.abs(np.fft.rfft(windowed)) ** 2
                spectrum = spectrum + 1e-10  # avoid log(0)
                # Geometric mean via log
                geo_mean = np.exp(np.mean(np.log(spectrum)))
                arith_mean = np.mean(spectrum)
                if arith_mean > 0:
                    flatness_values.append(geo_mean / arith_mean)

            mean_flatness = float(np.mean(flatness_values)) if flatness_values else 0.0

        except Exception as exc:
            logger.warning("Spectral flatness computation failed: %s", exc)
            return {"flatness": 0.0, "is_music_like": False, "available": False}

    is_music_like = mean_flatness > SPECTRAL_FLATNESS_THRESHOLD

    logger.info(
        "Spectral flatness: %.4f → %s",
        mean_flatness, "MUSIC_LIKE" if is_music_like else "speech_like",
    )

    return {
        "flatness": round(mean_flatness, 4),
        "is_music_like": is_music_like,
        "available": True,
    }


# ---------------------------------------------------------------------------
# TalkNet inference path (official model)
# ---------------------------------------------------------------------------
def _talknet_disambiguate(
    video_path: str,
    face_bboxes: List[List[float]],
    face_timestamps: List[float],
    model: _OfficialTalkNetWrapper,
) -> DisambiguationResult:
    """Run official TalkNet-ASD on cropped faces + corresponding audio."""
    device = _get_device()
    audio, sr = _extract_audio_mono(video_path)

    if len(audio) == 0 or sr == 0:
        return DisambiguationResult(
            is_speaking=False, confidence=0.0,
            method="talknet", frames_analysed=0,
        )

    cap = cv2.VideoCapture(video_path)
    video_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    # Collect face crops (grayscale, 112x112) and MFCC features
    crops: List[np.ndarray] = []
    mfcc_segments: List[torch.Tensor] = []
    window_sec = 0.5

    for bbox, ts in zip(face_bboxes, face_timestamps):
        frame_idx = int(ts * video_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Face crop -> grayscale for visual frontend
        crop = _crop_face(frame, bbox)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        crops.append(gray)

        # Corresponding audio MFCC
        t_mfcc = _audio_segment_mfcc(
            audio, sr, max(0.0, ts - window_sec / 2), ts + window_sec / 2,
        )
        mfcc_segments.append(t_mfcc.squeeze(0))  # (n_mfcc, T)

    cap.release()

    if len(crops) < 2:
        return DisambiguationResult(
            is_speaking=False, confidence=0.0,
            method="talknet", frames_analysed=len(crops),
        )

    try:
        # Build visual input: (1, T, H, W)
        visual_tensor = torch.from_numpy(np.stack(crops)).unsqueeze(0).to(device)  # (1, T, 112, 112)

        # Build audio input: (1, T, n_mfcc) — pad MFCCs to same temporal length
        max_t = max(m.shape[-1] for m in mfcc_segments)
        padded = [nn.functional.pad(m, (0, max_t - m.shape[-1])) for m in mfcc_segments]
        audio_tensor = torch.stack(padded).transpose(0, 1).unsqueeze(0).to(device)  # (1, T, n_mfcc, mfcc_T)
        # Reshape for audio encoder: needs (B, T, n_mfcc)
        # Average over MFCC time dimension to get per-frame features
        audio_tensor = audio_tensor.squeeze(0).mean(dim=-1).unsqueeze(0)  # (1, T, n_mfcc)

        mean_score = model.predict(audio_tensor, visual_tensor)

        is_speaking = mean_score >= SPEAKING_THRESHOLD
        confidence = min(1.0, max(0.0, abs(mean_score - 0.5) * 2))

        print(f"[TalkNet] score={mean_score:.4f} -> is_speaking={is_speaking} (frames={len(crops)})")

        return DisambiguationResult(
            is_speaking=is_speaking,
            confidence=round(confidence, 4),
            method="talknet",
            frames_analysed=len(crops),
        )
    except Exception as exc:
        print(f"[TalkNet] Inference error: {exc} -- falling back to heuristic")
        logger.warning("TalkNet inference failed: %s -- falling back to heuristic", exc)
        return _heuristic_disambiguate(video_path, face_bboxes, face_timestamps)


# ---------------------------------------------------------------------------
# Heuristic fallback path
# ---------------------------------------------------------------------------
def _heuristic_disambiguate(
    video_path: str,
    face_bboxes: Optional[List[List[float]]] = None,
    face_timestamps: Optional[List[float]] = None,
) -> DisambiguationResult:
    """Lagged cross-correlation heuristic when TalkNet weights are absent.

    Re-analyses the conflicted region at higher temporal resolution with
    MediaPipe lip landmarks and checks correlation at multiple time lags.
    This catches audio-video desync that may have deflated the initial
    lip_sync_score.

    TASK-001 additions:
    After computing the raw correlation, three anti-false-positive guards
    are applied:
      1. MFCC temporal alignment — per-window speech vs lip activity
      2. PANNs singing detector — blocks lip-sync-to-song
      3. Spectral flatness guard — detects music-dominated audio
    """
    import mediapipe as mp_lib

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    # Determine temporal region to analyse.
    if face_timestamps and len(face_timestamps) >= 2:
        t_lo = max(0.0, min(face_timestamps) - 0.5)
        t_hi = min(total_frames / video_fps, max(face_timestamps) + 0.5)
    else:
        t_lo, t_hi = 0.0, total_frames / video_fps

    # Dense sampling at ANALYSIS_FPS.
    duration = t_hi - t_lo
    n_samples = max(4, int(math.ceil(duration * ANALYSIS_FPS)))
    sample_times = [t_lo + i * duration / n_samples for i in range(n_samples)]

    from mediapipe.tasks.python import vision

    model_path = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")
    if not os.path.exists(model_path):
        import urllib.request
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, model_path)

    base_options = mp_lib.tasks.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        min_face_detection_confidence=0.5,
    )
    face_mesh = vision.FaceLandmarker.create_from_options(options)

    UPPER = [82, 13, 312]
    LOWER = [87, 14, 317]
    L_CORNER, R_CORNER = 78, 308

    mar_values: List[float] = []
    valid_times: List[float] = []

    bbox_map = {}
    if face_timestamps and face_bboxes:
        for f_ts, bbox in zip(face_timestamps, face_bboxes):
            bbox_map[f_ts] = bbox

    def get_nearest_bbox(target_ts: float) -> Optional[List[float]]:
        if not bbox_map:
            return None
        if target_ts in bbox_map:
            return bbox_map[target_ts]
        nearest_ts = min(bbox_map.keys(), key=lambda k: abs(k - target_ts))
        return bbox_map[nearest_ts]

    for ts in sample_times:
        idx = min(int(ts * video_fps), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
            
        mar = None
        bbox = get_nearest_bbox(ts)
        if bbox is not None:
            # Crop with 25% padding
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            bw, bh = x2 - x1, y2 - y1
            padding = 0.25
            px, py = bw * padding, bh * padding
            x1_pad = max(0, int(x1 - px))
            y1_pad = max(0, int(y1 - py))
            x2_pad = min(w, int(x2 + px))
            y2_pad = min(h, int(y2 + py))
            if x2_pad > x1_pad and y2_pad > y1_pad:
                cropped_frame = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                cropped_rgb = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=cropped_rgb)
                res = face_mesh.detect(mp_image)
                if res.face_landmarks:
                    lms = res.face_landmarks[0]
                    ch, cw = cropped_rgb.shape[:2]
                    
                    def _px_cropped(i: int) -> np.ndarray:
                        return np.array([lms[i].x * cw, lms[i].y * ch])
                        
                    verts = [float(np.linalg.norm(_px_cropped(u) - _px_cropped(l))) for u, l in zip(UPPER, LOWER)]
                    horiz = float(np.linalg.norm(_px_cropped(L_CORNER) - _px_cropped(R_CORNER)))
                    if horiz >= 1e-6:
                        mar = sum(verts) / (len(verts) * horiz)

        if mar is None:
            # Fallback to full frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=rgb)
            res = face_mesh.detect(mp_image)
            if res.face_landmarks:
                lms = res.face_landmarks[0]
                fh, fw = rgb.shape[:2]
                
                def _px_full(i: int) -> np.ndarray:
                    return np.array([lms[i].x * fw, lms[i].y * fh])
                    
                verts = [float(np.linalg.norm(_px_full(u) - _px_full(l))) for u, l in zip(UPPER, LOWER)]
                horiz = float(np.linalg.norm(_px_full(L_CORNER) - _px_full(R_CORNER)))
                if horiz >= 1e-6:
                    mar = sum(verts) / (len(verts) * horiz)

        if mar is not None:
            mar_values.append(mar)
            valid_times.append(ts)

    face_mesh.close()
    cap.release()

    if len(mar_values) < 4:
        return DisambiguationResult(
            is_speaking=False, confidence=0.0,
            method="heuristic", frames_analysed=len(mar_values),
        )

    # --- Lip movement signal ---
    mar = np.array(mar_values)
    lip_mov = np.abs(np.diff(mar))
    mov_times = valid_times[1:]

    # --- Audio energy ---
    audio, sr = _extract_audio_mono(video_path)
    win_samples = int(sr * 0.08) if sr > 0 else 0
    audio_energy = np.zeros(len(mov_times), dtype=np.float32)
    for i, t in enumerate(mov_times):
        c = int(t * sr)
        lo = max(0, c - win_samples // 2)
        hi = min(len(audio), c + win_samples // 2)
        if lo < hi:
            audio_energy[i] = float(np.sqrt(np.mean(audio[lo:hi] ** 2)))

    # --- Lagged cross-correlation ---
    best_r = -1.0
    n = len(lip_mov)
    for lag in HEURISTIC_LAG_STEPS:
        if lag >= 0:
            lm = lip_mov[lag:]
            ae = audio_energy[:n - lag] if lag else audio_energy
        else:
            lm = lip_mov[:n + lag]
            ae = audio_energy[-lag:]
        if len(lm) < 3:
            continue
        sx, sy = float(np.std(lm)), float(np.std(ae))
        if sx < 1e-8 or sy < 1e-8:
            continue
        r = float(np.corrcoef(lm, ae)[0, 1])
        # Guard against NaN from corrcoef
        if np.isnan(r):
            continue
        if r > best_r:
            best_r = r

    # If no valid correlation was found, default to not speaking
    if best_r < -0.99:
        best_r = 0.0

    # Normalize confidence to [0, 1] — best_r is a Pearson r in [-1, 1]
    # Map r from [0, 1] range to confidence (negative correlations = 0 confidence)
    confidence = max(0.0, min(1.0, best_r))
    is_speaking = best_r >= HEURISTIC_CORRELATION_THRESHOLD

    # ---------------------------------------------------------------
    # TASK-001: Apply anti-false-positive guards BEFORE final decision
    # ---------------------------------------------------------------
    guard_override_reason = None

    # Guard 1: MFCC temporal alignment check
    mfcc_result = _check_mfcc_temporal_alignment(audio, sr, mar_values, valid_times)
    if not mfcc_result["aligned"]:
        logger.info(
            "TASK-001 Guard 1 TRIGGERED: MFCC misalignment ratio=%.2f → forcing is_speaking=False",
            mfcc_result["misaligned_ratio"],
        )
        is_speaking = False
        confidence = max(0.0, confidence * 0.5)  # halve confidence
        guard_override_reason = f"mfcc_misaligned({mfcc_result['misaligned_ratio']:.2f})"

    # Guard 2: PANNs singing detector
    singing_result = _check_singing_detector(audio, sr)
    if singing_result["singing_detected"]:
        logger.info(
            "TASK-001 Guard 2 TRIGGERED: singing_ratio=%.4f → forcing is_speaking=False",
            singing_result["singing_ratio"],
        )
        is_speaking = False
        confidence = max(0.0, confidence * 0.3)  # strong penalty
        guard_override_reason = (
            guard_override_reason or ""
        ) + f"+singing({singing_result['singing_ratio']:.2f})"

    # Guard 3: Spectral flatness guard
    flatness_result = _check_spectral_flatness(audio, sr)
    if flatness_result["is_music_like"] and best_r < SPECTRAL_FLATNESS_SYNC_GATE:
        logger.info(
            "TASK-001 Guard 3 TRIGGERED: spectral_flatness=%.4f AND best_r=%.4f < %.2f → forcing is_speaking=False",
            flatness_result["flatness"], best_r, SPECTRAL_FLATNESS_SYNC_GATE,
        )
        is_speaking = False
        confidence = max(0.0, confidence * 0.4)
        guard_override_reason = (
            guard_override_reason or ""
        ) + f"+spectral_flat({flatness_result['flatness']:.2f})"

    method_label = "heuristic"
    if guard_override_reason:
        method_label = f"heuristic+guards({guard_override_reason})"

    print(f"[Heuristic] best_r={best_r:.4f} threshold={HEURISTIC_CORRELATION_THRESHOLD} "
          f"-> is_speaking={is_speaking} (frames={len(mar_values)})"
          f"{' GUARD_OVERRIDE=' + guard_override_reason if guard_override_reason else ''}")
    logger.info(
        "Heuristic disambiguator: best_r=%.4f -> is_speaking=%s (method=%s)",
        best_r, is_speaking, method_label,
    )

    return DisambiguationResult(
        is_speaking=is_speaking,
        confidence=round(confidence, 4),
        method=method_label,
        frames_analysed=len(mar_values),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def disambiguate(
    video_path: str,
    face_bboxes: Optional[List[List[float]]] = None,
    face_timestamps: Optional[List[float]] = None,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> DisambiguationResult:
    """Determine whether the visible face is the actual speaker.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    face_bboxes : list[list[float]] | None
        Per-frame bounding boxes ``[x1, y1, x2, y2]`` from the face detector.
    face_timestamps : list[float] | None
        Timestamps (seconds) corresponding to each bbox.
    model_path : Path
        Path to the TalkNet checkpoint file.

    Returns
    -------
    DisambiguationResult
    """
    # ── FORCE HEURISTIC MODE ──
    # The DL model is bypassed because official TalkNet input preprocessing
    # doesn't match our pipeline's crop format, producing garbage scores.
    # The heuristic (lagged cross-correlation) is used exclusively.
    print(f"[Heuristic Only] Bypassing TalkNet DL model — using lag cross-correlation")
    return _heuristic_disambiguate(video_path, face_bboxes, face_timestamps)


def disambiguate_lip_sync(
    video_path: str,
    face_bboxes: Optional[List[List[float]]] = None,
    face_timestamps: Optional[List[float]] = None,
) -> float:
    """Return a corrected lip-sync score after disambiguation.

    This is the simple API consumed by ``face_pipeline.py``.
    If the person **is** speaking → returns a high score (> 0.6).
    If **not** speaking → returns a low score (< 0.4).
    """
    result = disambiguate(video_path, face_bboxes, face_timestamps)

    if result.is_speaking:
        # Scale: map best_r from [0.05, 1.0] -> lip_sync_score [0.65, 1.0]
        # Even the weakest positive detection (r=0.05) must produce >= 0.65
        scaled = 0.65 + 0.35 * min(1.0, result.confidence / 0.5)
        score = round(min(1.0, scaled), 4)
    else:
        score = round(0.30 * (1.0 - result.confidence), 4)  # 0.00 - 0.30

    print(f"[Heuristic Only] is_speaking={result.is_speaking} confidence={result.confidence:.4f} -> lip_sync_score={score:.4f}")
    return score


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
        print("Usage: python -m vision.talknet_disambiguator <video_path>")
        sys.exit(1)

    test_video = sys.argv[1]
    print(f"\n{'='*60}")
    print(f"  TalkNet Disambiguator — standalone test")
    print(f"  Video: {test_video}")
    print(f"{'='*60}\n")

    res = disambiguate(test_video)
    score = disambiguate_lip_sync(test_video)

    print(f"  is_speaking      : {res.is_speaking}")
    print(f"  confidence       : {res.confidence:.4f}")
    print(f"  method           : {res.method}")
    print(f"  frames_analysed  : {res.frames_analysed}")
    print(f"  corrected score  : {score:.4f}")
    print()
