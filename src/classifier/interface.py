import os
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

def get_classifier():
    """Resolve and return the configured Classifier backend class instance."""
    backend = os.getenv("CLASSIFIER_BACKEND", "local").lower().strip()
    logger.info("Classifier Interface: Resolving backend=%s", backend)
    
    if backend == "qwen":
        from src.classifier.qwen import QwenClassifier
        return QwenClassifier()
    elif backend == "hybrid":
        from src.classifier.hybrid import HybridClassifier
        return HybridClassifier()
    else:
        from src.classifier.local import LocalClassifier
        return LocalClassifier()

def classify_video(video_path: str) -> Dict[str, Any]:
    """Unified classification interface. Resolves backend dynamically and processes video."""
    classifier = get_classifier()
    return classifier.classify_video(video_path)
