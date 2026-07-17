"""
pipeline.py
===========
Orchestrator – ties all stages together.

Public entry point::

    result = run_audio_pipeline(video_path, config=PipelineConfig())

This module is the ONLY file the rest of the project needs to import.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field

from src.shared.models import AudioResult
from src.shared.runtime_paths import get_pann_model_path, get_temp_dir

from .chunking import chunk_waveform
from .decision import DecisionResult, decide
from .extract import extract_audio
from .features import aggregate_features, build_chunk_features
from .pann_classifier import PANNClassifier
from .preprocess import load_and_normalise
from .vad import SileroVAD

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Configuration dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """All tunable parameters for the audio pipeline in one place."""

    # PANNs checkpoint path
    pann_checkpoint: str = get_pann_model_path()

    # Chunking
    chunk_sec: float = 2.0
    hop_sec: float = 1.0       # 50 % overlap

    # VAD
    vad_speech_threshold: float = 0.35
    vad_min_speech_ratio: float = 0.01

    # Decision thresholds
    speech_ratio_min:  float = 0.01
    vad_ratio_min:     float = 0.01
    speech_score_min:  float = 0.02
    music_ratio_max:   float = 0.60

    # Feature thresholds
    speech_pann_thresh: float = 0.02
    music_pann_thresh:  float = 0.25

    # Compute
    device: str | None = None          # None → auto (cuda if available)
    batch_size: int = 16

    # Preprocessing
    trim_silence: bool = False


# ──────────────────────────────────────────────────────────────────────────────
# Singleton model cache (one VAD + one PANN per process)
# ──────────────────────────────────────────────────────────────────────────────

_vad_instance:  SileroVAD | None = None
_pann_instance: PANNClassifier | None = None


def _get_vad(cfg: PipelineConfig) -> SileroVAD:
    global _vad_instance
    if _vad_instance is None:
        _vad_instance = SileroVAD(
            speech_threshold=cfg.vad_speech_threshold,
            min_speech_ratio=cfg.vad_min_speech_ratio,
            device=cfg.device,
        )
    return _vad_instance


def _get_pann(cfg: PipelineConfig) -> PANNClassifier:
    global _pann_instance
    if _pann_instance is None:
        _pann_instance = PANNClassifier(
            checkpoint_path=cfg.pann_checkpoint,
            device=cfg.device,
            batch_size=cfg.batch_size,
        )
    return _pann_instance


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

SPEECH_RATIO_GUARD: float = 0.4


def run_audio_pipeline(
    video_path: str,
    config: PipelineConfig | None = None,
) -> AudioResult:
    """Run the full audio pipeline and return an AudioResult.

    This is the function imported by main.py and used as the public API.

    Parameters
    ----------
    video_path:
        Path to the video file (mp4, mov, mkv, …).
    config:
        Optional PipelineConfig.  Defaults are used if None.

    Returns
    -------
    AudioResult
        Compatible with shared.models.AudioResult:
        ``has_speech`` and ``has_music`` booleans.
    """
    cfg = config or PipelineConfig()

    # ── Input diagnostics ────────────────────────────────────────────────
    basename = os.path.basename(video_path)
    probe = None
    try:
        from src.shared.media_probe import probe_media
        probe = probe_media(video_path, quiet=True)
        print(
            f"[AUDIO INPUT] file={basename} has_audio={probe.has_audio} "
            f"duration={probe.duration_sec:.1f}s audio_codec={probe.audio_codec} "
            f"quality={probe.media_quality}",
            flush=True,
        )
    except Exception as e:
        print(f"[AUDIO INPUT] file={basename} (probe unavailable: {e})", flush=True)

    if probe is not None and not probe.has_audio:
        print(
            f"[Audio Guard] No audio stream in {basename} — treating as silent (NO_AUDIO_TRACK early exit).",
            flush=True,
        )
        return AudioResult(
            has_music=False,
            speech_ratio=0.0,
            music_ratio=0.0,
            audio_status="NO_AUDIO_TRACK",
            evidence="No audio stream found in media file.",
            mean_speech=0.0,
            has_audio=False,
            video_duration_sec=probe.duration_sec if (probe is not None and probe.duration_sec is not None) else 0.0
        )

    try:
        decision = _run_full_pipeline(video_path, cfg)
    except RuntimeError as exc:
        if "ffmpeg failed" in str(exc) and "does not contain any stream" in str(exc):
            print(
                f"[Audio Guard] No audio stream in {basename} — treating as silent.",
                flush=True,
            )
            return AudioResult(
                has_music=False,
                speech_ratio=0.0,
                music_ratio=0.0,
                audio_status="NO_AUDIO_TRACK",
                evidence="ffmpeg failed: Output file does not contain any stream (no audio track).",
                mean_speech=0.0,
                has_audio=False,
                video_duration_sec=probe.duration_sec if (probe is not None and probe.duration_sec is not None) else 0.0
            )
        raise

    has_music = decision.music_ratio >= cfg.music_ratio_max * 0.5

    mean_speech_val = decision.video_features.mean_speech_score if hasattr(decision, 'video_features') else 0.0
    duration_val = decision.duration_sec if hasattr(decision, 'duration_sec') else 0.0

    print(f"[VAD Features] speech_ratio={decision.speech_ratio:.3f} music_ratio={decision.music_ratio:.3f} "
          f"mean_speech={mean_speech_val:.3f} duration={duration_val:.1f}s", flush=True)

    return AudioResult(
        has_music=has_music,
        speech_ratio=decision.speech_ratio,
        music_ratio=decision.music_ratio,
        audio_status="AUDIO_OK",
        evidence=f"speech_ratio={decision.speech_ratio:.3f}, music_ratio={decision.music_ratio:.3f}",
        mean_speech=mean_speech_val,
        has_audio=True,
        video_duration_sec=duration_val
    )


def run_audio_pipeline_detailed(
    video_path: str,
    config: PipelineConfig | None = None,
) -> DecisionResult:
    """Like run_audio_pipeline but returns the rich DecisionResult.

    Use this from main.py --video mode or for debugging.
    """
    cfg = config or PipelineConfig()
    return _run_full_pipeline(video_path, cfg)


# ──────────────────────────────────────────────────────────────────────────────
# Internal orchestration
# ──────────────────────────────────────────────────────────────────────────────

def _run_full_pipeline(video_path: str, cfg: PipelineConfig) -> DecisionResult:
    """Execute all stages and return a DecisionResult."""

    # Resolve to absolute path to avoid issues with relative paths in background tasks
    video_path = os.path.abspath(video_path)
    logger.info("=== Audio Pipeline START: %s ===", video_path)

    # ── Stage 1: Extract ────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory(dir=get_temp_dir()) as tmp:
        wav_path = os.path.join(tmp, "audio.wav")
        extract_audio(video_path, wav_path)

        # ── Stage 2: Preprocess ──────────────────────────────────────────────
        waveform, sr = load_and_normalise(
            wav_path, trim_silence=cfg.trim_silence
        )

    duration_sec = waveform.shape[-1] / sr if sr > 0 else 0
    peak_amp = float(waveform.abs().max())
    print(f"[Audio Debug] path={video_path} | shape={tuple(waveform.shape)} | duration={duration_sec:.2f}s | sr={sr} | peak={peak_amp:.4f}", flush=True)
    if waveform.shape[-1] == 0 or peak_amp < 1e-6:
        print(f"[Audio Debug] WARNING: Waveform is EMPTY or SILENT — speech/music will default to False!", flush=True)

    # ── Stage 3: Chunking ────────────────────────────────────────────────────
    chunks = chunk_waveform(
        waveform, sr=sr, chunk_sec=cfg.chunk_sec, hop_sec=cfg.hop_sec
    )
    logger.info("Total chunks: %d", len(chunks))

    # ── Stage 4: VAD ─────────────────────────────────────────────────────────
    vad = _get_vad(cfg)
    vad_results = vad.filter_chunks(chunks, sr=sr)
    # vad_results: list of (original_index, chunk, vad_ratio)

    # Build a lookup: chunk_index → vad_ratio (0 for non-speech chunks)
    vad_ratio_map: dict[int, float] = {
        idx: ratio for idx, _chunk, ratio in vad_results
    }

    # ── Stage 5: PANN classification ─────────────────────────────────────────
    pann = _get_pann(cfg)

    # Classify ALL chunks (including non-speech) so music detection is complete
    pann_scores = pann.predict_batch(chunks)

    # ── Stage 6 & 7: Feature engineering + aggregation ───────────────────────
    chunk_features = [
        build_chunk_features(
            chunk_index=i,
            vad_speech_ratio=vad_ratio_map.get(i, 0.0),
            pann_scores=pann_scores[i],
            speech_pann_thresh=cfg.speech_pann_thresh,
            music_pann_thresh=cfg.music_pann_thresh,
        )
        for i in range(len(chunks))
    ]
    video_features = aggregate_features(chunk_features)

    # ── Stage 8: Decision ────────────────────────────────────────────────────
    result = decide(
        vf=video_features,
        speech_ratio_min=cfg.speech_ratio_min,
        vad_ratio_min=cfg.vad_ratio_min,
        speech_score_min=cfg.speech_score_min,
        music_ratio_max=cfg.music_ratio_max,
    )

    result.video_features = video_features
    result.duration_sec = duration_sec

    logger.info("=== Audio Pipeline END: %s ===", result)
    return result
