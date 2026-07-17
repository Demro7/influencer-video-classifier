import os
import json
import base64
import logging
from typing import Dict, Any, List
from openai import OpenAI

logger = logging.getLogger(__name__)

def extract_frames_base64(video_path: str, max_frames: int = 8) -> List[str]:
    """Extract max_frames base64-encoded JPEG strings from a video file."""
    import cv2
    
    if not os.path.exists(video_path):
        logger.error("Video file not found: %s", video_path)
        return []
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Failed to open video file: %s", video_path)
        return []
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []
        
    # Space frames evenly
    indices = [int(i * total_frames / max_frames) for i in range(max_frames)]
    frames_b64 = []
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
            
        # Resize to standard size (max 512px width/height) to save bandwidth
        h, w = frame.shape[:2]
        max_size = 512
        if w > max_size or h > max_size:
            scale = max_size / max(w, h)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            
        ret, jpeg = cv2.imencode('.jpg', frame)
        if ret:
            b64_str = base64.b64encode(jpeg.tobytes()).decode('utf-8')
            frames_b64.append(b64_str)
            
    cap.release()
    return frames_b64

class QwenClassifier:
    """
    Classifier backend that leverages Alibaba Cloud DashScope Qwen VL (Vision Language) API.
    Sends extracted video frames with a detailed instruction prompt to classify the video.
    """
    
    def __init__(self):
        self.api_key = os.getenv("DASHSCOPE_API_KEY", "")
        self.base_url = os.getenv("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
        self.model_name = os.getenv("QWEN_MODEL", "qwen-vl-max-latest")
        
    def classify_video(self, video_path: str) -> Dict[str, Any]:
        logger.info("Executing Qwen Vision classification for: %s using model=%s", video_path, self.model_name)
        
        if not self.api_key:
            logger.error("DASHSCOPE_API_KEY env var is missing! Cannot run Qwen Vision Classifier.")
            return {
                "category": 5,
                "has_face": False,
                "speaking": False,
                "face_status": "UNCLEAR",
                "voice_status": "UNCLEAR",
                "audio_classification": "unclear",
                "reason": "Qwen API key missing.",
                "face_confidence": 0.0,
                "voice_confidence": 0.0
            }
            
        # 1. Extract frames
        frames = extract_frames_base64(video_path, max_frames=8)
        if not frames:
            logger.warning("No frames could be extracted from video %s. Returning Category 5.", video_path)
            return {
                "category": 5,
                "has_face": False,
                "speaking": False,
                "face_status": "NO_RELIABLE_FACE",
                "voice_status": "NO_SPEECH",
                "audio_classification": "unclear",
                "reason": "Failed to extract frames from video file.",
                "face_confidence": 0.0,
                "voice_confidence": 0.0
            }
            
        # 2. Construct messages payload
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are an expert video analysis model. Analyze these sequential frames extracted from a video.\n"
                            "Determine whether the video contains:\n"
                            "1. A human face (is a human face clearly present?).\n"
                            "2. Speaking (is the person in the video actively speaking/talking?).\n"
                            "3. Assign a Category (1 to 5) based on these rules:\n"
                            "   - Category 1: Voice + Face matched (person is visible and actively speaking/moving lips).\n"
                            "   - Category 2: Face present but person is NOT speaking (e.g., mute, voice-over by someone else, or lips not moving).\n"
                            "   - Category 3: Face visible but no audio or music/singing only.\n"
                            "   - Category 4: No face visible but person is speaking (e.g., voice-over showing a product/screen/scenery).\n"
                            "   - Category 5: No face visible, no speech (e.g., music only, quiet scenery, or silence).\n\n"
                            "Return a JSON object matching this schema:\n"
                            "{\n"
                            '    "has_face": true/false,\n'
                            '    "speaking": true/false,\n'
                            '    "face_status": "FACE_PRESENT"/"NO_RELIABLE_FACE",\n'
                            '    "voice_status": "OWN_VOICE"/"NO_SPEECH",\n'
                            '    "category": 1/2/3/4/5,\n'
                            '    "reason": "Short explanation of your classification decision based on visual content."\n'
                            "}\n"
                            "Return JSON only. Do not wrap in markdown or backticks."
                        )
                    }
                ]
            }
        ]
        
        # Append images to user message
        for frame in frames:
            messages[0]["content"].append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{frame}"
                }
            })
            
        # 3. Call DashScope compatible endpoint
        try:
            client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=500
            )
            
            raw_result = response.choices[0].message.content.strip()
            logger.info("Qwen API raw response: %s", raw_result)
            
            # Sanitize response to pull out JSON if the model wrapped it in markdown codeblocks anyway
            if "```json" in raw_result:
                raw_result = raw_result.split("```json")[1].split("```")[0].strip()
            elif "```" in raw_result:
                raw_result = raw_result.split("```")[1].split("```")[0].strip()
                
            parsed = json.loads(raw_result)
            has_face_val = bool(parsed.get("has_face", False))
            speaking_val = bool(parsed.get("speaking", False))
            category_val = int(parsed.get("category", 5))
            
            from src.shared.models import FaceResult
            from src.detection.audio.features import VideoFeatures
            
            face_res = FaceResult(
                face_ratio=0.8 if has_face_val else 0.0,
                frames_with_face=48 if has_face_val else 0,
                lip_sync_score=0.8 if category_val == 1 else 0.0,
                face_detector_has_face=has_face_val,
                face_landmarks_available=has_face_val,
                face_landmark_frame_count=48 if has_face_val else 0
            )
            
            audio_vf = VideoFeatures(
                total_chunks=10,
                speech_chunks=8 if speaking_val else 0,
                speech_ratio=0.8 if speaking_val else 0.0,
                mean_speech_score=0.8 if speaking_val else 0.0,
                audio_status="AUDIO_OK" if speaking_val else "NO_AUDIO_TRACK",
                evidence="Qwen Vision Analysis"
            )
            
            return {
                "category": category_val,
                "has_face": has_face_val,
                "speaking": speaking_val,
                "face_status": parsed.get("face_status", "UNCLEAR"),
                "voice_status": parsed.get("voice_status", "UNCLEAR"),
                "audio_classification": "speech" if speaking_val else "unclear",
                "reason": parsed.get("reason", "Qwen Vision classification completed successfully."),
                "face_confidence": 0.8 if has_face_val else 0.0,
                "voice_confidence": 0.8 if speaking_val else 0.0,
                "raw_results": {
                    "source": "qwen_api",
                    "face": face_res,
                    "audio": audio_vf
                }
            }
            
        except Exception as e:
            logger.error("Qwen API call or parsing failed: %s", e)
            from src.shared.models import FaceResult
            from src.detection.audio.features import VideoFeatures
            return {
                "category": 5,
                "has_face": False,
                "speaking": False,
                "face_status": "NO_RELIABLE_FACE",
                "voice_status": "NO_SPEECH",
                "audio_classification": "unclear",
                "reason": f"Qwen API error: {e}",
                "face_confidence": 0.0,
                "voice_confidence": 0.0,
                "raw_results": {
                    "source": "qwen_api",
                    "face": FaceResult(face_ratio=0.0, frames_with_face=0, lip_sync_score=0.0),
                    "audio": VideoFeatures(total_chunks=0, speech_chunks=0, speech_ratio=0.0, audio_status="NO_AUDIO_TRACK", evidence=f"Qwen API error: {e}")
                }
            }
