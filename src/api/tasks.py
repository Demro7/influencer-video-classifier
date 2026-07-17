import os
import shutil
import uuid
import tempfile
from typing import List, Dict, Any, Optional
from src.shared.safe_logger import get_safe_logger
from src.shared.runtime_paths import get_temp_dir
from src.shared.models import ClassificationResult
from src.detection.vision.face_pipeline import run_face_pipeline
from src.detection.audio.pipeline import run_audio_pipeline
from src.detection.merger.classify import classify
from src.api.state import RUN_RESULTS, RUN_PROGRESS

logger = get_safe_logger("api_tasks")

def serialize_result(result: ClassificationResult) -> dict:
    face = result.face_result
    audio = result.audio_result
    
    from src.ingestion.classification_task import _compute_audio_validation_status
    v_dict = {
        "has_audio": bool(audio.has_audio),
        "speech_ratio": float(audio.speech_ratio),
        "mean_speech": float(audio.mean_speech),
        "music_ratio": getattr(audio, "music_ratio", 0.0),
        "singing_ratio": getattr(audio, "singing_ratio", 0.0),
        "vocal_music_ratio": getattr(audio, "vocal_music_ratio", 0.0),
        "audio_classification": getattr(audio, "audio_classification", "unclear")
    }
    has_face_val = getattr(face, "has_face", False)
    face_status = "FACE_PRESENT" if has_face_val else "FACE_NOT_PRESENT"
    audio_val_status = _compute_audio_validation_status(v_dict, face_status)
    
    return {
        "frames_with_face": int(face.frames_with_face),
        "total_frames": int(face.total_frames),
        "face_ratio": float(face.face_ratio),
        "lip_sync_score": float(face.lip_sync_score),
        "mean_speech": float(audio.mean_speech),
        "speech_ratio": float(audio.speech_ratio),
        "multiple_faces_inconsistent": bool(face.multiple_faces_inconsistent),
        "video_duration_sec": float(audio.video_duration_sec),
        "has_audio": bool(audio.has_audio),
        "is_static_face": bool(face.is_static_face),
        
        # Validated face fields
        "yolo_frames_with_face": int(getattr(face, "yolo_frames_with_face", 0)),
        "yolo_face_ratio": float(getattr(face, "yolo_face_ratio", 0.0)),
        "landmark_valid_frames": int(getattr(face, "landmark_valid_frames", 0)),
        "validated_face_frames": int(getattr(face, "validated_face_frames", 0)),
        "validated_face_ratio": float(getattr(face, "validated_face_ratio", 0.0)),
        "face_validation_status": str(getattr(face, "face_validation_status", "RAW_ONLY")),
        "effective_face_ratio": float(getattr(face, "effective_face_ratio", 0.0)),
        "effective_face_frames": int(getattr(face, "effective_face_frames", 0)),
        "face_presence_source": str(getattr(face, "face_presence_source", "none")),
        "mediapipe_success_source": str(getattr(face, "mediapipe_success_source", "none")),
        "crop_landmark_frames": int(getattr(face, "crop_landmark_frames", 0)),
        "full_frame_fallback_landmark_frames": int(getattr(face, "full_frame_fallback_landmark_frames", 0)),
        
        # Audio validation status
        "audio_validation_status": audio_val_status
    }

def aggregate_influencer_results(results: list, campaign_decision_focus: str = "BALANCED") -> list:
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[r["influencer"]].append(r)

    aggregated = []
    for influencer, videos in grouped.items():
        from src.ingestion.classification_task import complete_video_result_schema
        videos = [complete_video_result_schema(v) for v in videos]
        input_vids_compact = []
        for v in videos:
            input_vids_compact.append({
                "video_url": v.get("video_url") or v.get("video_id") or "",
                "local_path": v.get("local_path") or "",
                "frames_with_face": v.get("frames_with_face", 0),
                "total_frames": v.get("total_frames", 60),
                "face_ratio": v.get("face_ratio", 0.0),
                "lip_sync_score": v.get("lip_sync_score", -1.0),
                "mean_speech": v.get("mean_speech", 0.0),
                "speech_ratio": v.get("speech_ratio", 0.0),
                "multiple_faces_inconsistent": v.get("multiple_faces_inconsistent", False),
                "video_duration_sec": v.get("video_duration_sec", 0.0),
                "has_audio": v.get("has_audio", True),
                "is_static_face": v.get("is_static_face", False),
                "error": v.get("error", ""),
                "yolo_frames_with_face": v.get("yolo_frames_with_face", 0),
                "yolo_face_ratio": v.get("yolo_face_ratio", 0.0),
                "landmark_valid_frames": v.get("landmark_valid_frames", 0),
                "validated_face_frames": v.get("validated_face_frames", 0),
                "validated_face_ratio": v.get("validated_face_ratio", 0.0),
                "face_validation_status": v.get("face_validation_status", "RAW_ONLY"),
                "effective_face_ratio": v.get("effective_face_ratio", 0.0),
            })
        
        # Select best category among videos or average results
        best_video = min(videos, key=lambda x: x.get("category", 5))
        best_cat = best_video.get("category", 5)
        
        from src.detection.merger.classify import CATEGORY_LABELS
        label = CATEGORY_LABELS.get(best_cat, "unknown")
        
        aggregated.append({
            "influencer": influencer,
            "platform": videos[0].get("platform", "unknown"),
            "category": best_cat,
            "category_label": label,
            "video_count": len(videos),
            "input_videos": input_vids_compact
        })
    return aggregated

def process_local_videos_task(run_id: str, saved_files: List[str], path_list: List[str]):
    from collections import defaultdict
    influencer_videos = defaultdict(list)
    for local_path, rel_path in zip(saved_files, path_list):
        parts = rel_path.replace("\\", "/").split("/")
        influencer = parts[1] if len(parts) > 1 else "unknown"
        influencer_videos[influencer].append((local_path, rel_path))
    
    try:
        for influencer, inf_videos in influencer_videos.items():
            if RUN_PROGRESS[run_id].get("stop"):
                break
                
            inf_results = []
            for local_path, rel_path in inf_videos:
                if RUN_PROGRESS[run_id].get("stop"):
                    break
                
                parts = rel_path.replace("\\", "/").split("/")
                platform = parts[-2] if len(parts) > 2 else "unknown"
                
                try:
                    face_result = run_face_pipeline(local_path)
                    audio_result = run_audio_pipeline(local_path)
                    category = classify(face_result, audio_result)
                    
                    video_id = os.path.basename(local_path).split('_', 1)[-1].split('.')[0]
                    classification = ClassificationResult(
                        video_id=video_id,
                        category=category,
                        face_result=face_result,
                        audio_result=audio_result,
                    )
                    result = serialize_result(classification)
                    result["video_id"] = video_id
                    result["category"] = category.value
                    result["influencer"] = influencer
                    result["platform"] = platform
                    result["source"] = "local"
                    inf_results.append(result)
                except Exception as e:
                    logger.error("Error processing video %s: %s", local_path, e)
                    result = {
                        "video_id": os.path.basename(local_path).split('_', 1)[-1].split('.')[0],
                        "influencer": influencer,
                        "platform": platform,
                        "source": "local",
                        "category": 0,
                        "category_label": "error",
                        "error": str(e),
                        "frames_with_face": 0,
                        "total_frames": 60,
                        "face_ratio": 0.0,
                        "lip_sync_score": -1.0,
                        "mean_speech": 0.0,
                        "speech_ratio": 0.0,
                        "multiple_faces_inconsistent": False,
                        "video_duration_sec": 0.0,
                        "has_audio": False,
                        "is_static_face": False
                    }
                    inf_results.append(result)
                finally:
                    if os.path.exists(local_path):
                        try:
                            os.remove(local_path)
                        except:
                            pass
                    RUN_PROGRESS[run_id]["processed"] += 1
            
            aggregated = aggregate_influencer_results(inf_results)
            if aggregated:
                RUN_RESULTS[run_id].extend(aggregated)
                RUN_PROGRESS[run_id]["latest_result"] = aggregated[0]
    finally:
        RUN_PROGRESS[run_id]["done"] = True

def process_local_path_task(run_id: str, videos: List[str], influencer: Optional[str], platform: Optional[str]):
    try:
        inf_results = []
        for video_path in videos:
            if RUN_PROGRESS[run_id].get("stop"):
                break
            try:
                face_result = run_face_pipeline(video_path)
                audio_result = run_audio_pipeline(video_path)
                category = classify(face_result, audio_result)
                
                video_id = os.path.splitext(os.path.basename(video_path))[0]
                classification = ClassificationResult(
                    video_id=video_id,
                    category=category,
                    face_result=face_result,
                    audio_result=audio_result,
                )
                result = serialize_result(classification)
                result["video_id"] = video_id
                result["category"] = category.value
                result["influencer"] = influencer or "unknown"
                result["platform"] = platform or "unknown"
                result["source"] = "local"
                inf_results.append(result)
            except Exception as e:
                logger.error("Error processing local video %s: %s", video_path, e)
            finally:
                RUN_PROGRESS[run_id]["processed"] += 1
                
        aggregated = aggregate_influencer_results(inf_results)
        if aggregated:
            RUN_RESULTS[run_id].extend(aggregated)
            RUN_PROGRESS[run_id]["latest_result"] = aggregated[0]
    finally:
        RUN_PROGRESS[run_id]["done"] = True

def process_campaign_task(run_id: str, campaign_path: str):
    # Campaign task runner mock or local directory scanning integration
    try:
        from src.shared.local_scanner import find_videos_recursively
        videos = find_videos_recursively(campaign_path)
        RUN_PROGRESS[run_id]["total"] = len(videos)
        
        process_local_path_task(run_id, videos, None, None)
    except Exception as e:
        logger.error("Failed campaign task: %s", e)
        RUN_PROGRESS[run_id]["done"] = True

def _process_batch_async(run_id: str, input_path: str):
    # Batch processor placeholder
    try:
        RUN_PROGRESS[run_id]["status"] = "processing"
        # Delegate to classification_task runs
        from src.ingestion.classification_task import process_classification_task_async
        process_classification_task_async(run_id, input_path)
    except Exception as e:
        logger.error("Batch processing error: %s", e)
        RUN_PROGRESS[run_id]["done"] = True
