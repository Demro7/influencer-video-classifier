import os
import logging
from typing import Dict, Any

from src.detection.vision.face_pipeline import run_face_pipeline
from src.ingestion.classification_task import run_audio_pipeline_custom, classify_video_voice_and_face
from src.detection.merger.classify import classify
from src.shared.models import AudioResult, Category

logger = logging.getLogger(__name__)

class LocalClassifier:
    """
    Classifier backend that executes the local CPU/GPU pipeline
    consisting of YOLO (vision), MediaPipe (facial landmarks), and PANNs (audio).
    """
    
    def classify_video(self, video_path: str) -> Dict[str, Any]:
        logger.info("Executing local classification pipeline for: %s", video_path)
        
        # 1. Run local pipelines
        face_res = run_face_pipeline(video_path)
        audio_vf = run_audio_pipeline_custom(video_path)
        
        # 2. Run rule-based categorizations
        video_classification = classify_video_voice_and_face(audio_vf, face_res)
        
        # 3. Construct AudioResult for the unified classify decision tree
        if audio_vf:
            audio_result = AudioResult(
                speech_ratio=audio_vf.speech_ratio,
                music_ratio=audio_vf.music_ratio,
                audio_status=audio_vf.audio_status,
                evidence=audio_vf.evidence,
                mean_speech=audio_vf.mean_speech_score,
                has_audio=(audio_vf.audio_status != "NO_AUDIO_TRACK"),
                video_duration_sec=float(audio_vf.total_chunks)
            )
        else:
            audio_result = AudioResult(has_audio=False)
            
        category_enum = classify(face_res, audio_result)
        
        # 4. Return standard classification dictionary
        return {
            "category": category_enum.value,
            "has_face": video_classification.get("face_status") == "FACE_PRESENT",
            "speaking": video_classification.get("voice_status") in ("OWN_VOICE", "LIKELY_OWN_VOICE"),
            "face_status": video_classification.get("face_status", "UNCLEAR"),
            "voice_status": video_classification.get("voice_status", "UNCLEAR"),
            "audio_classification": video_classification.get("audio_classification", "unclear"),
            "reason": video_classification.get("voice_notes", "Classification completed successfully."),
            "face_confidence": face_res.face_ratio if face_res else 0.0,
            "voice_confidence": video_classification.get("voice_confidence", 0.5),
            "raw_results": {
                "source": "local_pipeline",
                "face": face_res.__dict__ if face_res else {},
                "audio": audio_vf.__dict__ if audio_vf else {}
            }
        }
