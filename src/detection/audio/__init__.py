"""
your_pipeline/audio
===================
Production-ready audio pipeline for speech vs. music classification.

Public API
----------
run_audio_pipeline(video_path) -> AudioResult
"""

from .pipeline import run_audio_pipeline

__all__ = ["run_audio_pipeline"]
