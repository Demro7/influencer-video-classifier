import logging
from typing import Dict, Any
from src.classifier.local import LocalClassifier
from src.classifier.qwen import QwenClassifier

logger = logging.getLogger(__name__)

class HybridClassifier:
    """
    Classifier backend that runs the local ML pipeline first.
    If the result is clearly Category 1 (Influencer speaking face matched) or Category 5 (No face, no speech),
    it accepts the local result to save API tokens.
    Otherwise (Category 2, 3, or 4), it invokes the Qwen VL model as a validator to resolve ambiguity.
    """
    
    def __init__(self):
        self.local = LocalClassifier()
        self.qwen = QwenClassifier()
        
    def classify_video(self, video_path: str) -> Dict[str, Any]:
        local_res = self.local.classify_video(video_path)
        cat = local_res.get("category", 5)
        
        if cat in (1, 5):
            logger.info("HybridClassifier: Category %d accepted from local pipeline.", cat)
            return local_res
            
        logger.info("HybridClassifier: Category %d is ambiguous. Invoking Qwen Vision validation...", cat)
        qwen_res = self.qwen.classify_video(video_path)
        
        # Merge results, noting the double-check in the reason
        qwen_res["reason"] = (
            f"[Hybrid Check] Local pipeline predicted Category {cat} ({local_res.get('reason')}). "
            f"Qwen verified: {qwen_res.get('reason')}"
        )
        return qwen_res
