import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Mock ML dependencies
sys.modules['torch'] = MagicMock()
sys.modules['ultralytics'] = MagicMock()
sys.modules['torchaudio'] = MagicMock()

from src.evaluation.evaluate import run_evaluation, scan_sample_videos

class TestEvaluation(unittest.TestCase):
    
    @patch("src.evaluation.evaluate.scan_sample_videos")
    @patch("src.evaluation.evaluate.classify_video")
    def test_run_evaluation_success(self, mock_classify, mock_scan):
        # 1. Setup mock paths and results
        mock_scan.return_value = [
            "data/sample/generic/sample_video.mp4",
            "data/sample/alice/post_1001.mp4",
            "data/sample/bob/post_1002.mp4"
        ]
        
        # mock returns Category 1, Face Present, speaking
        mock_classify.return_value = {
            "category": 1,
            "has_face": True,
            "speaking": True,
            "face_status": "FACE_PRESENT",
            "voice_status": "OWN_VOICE",
            "audio_classification": "speech",
            "reason": "Test reason",
            "face_confidence": 0.9,
            "voice_confidence": 0.85,
            "raw_results": {
                "source": "local_pipeline"
            }
        }
        
        # 2. Execute evaluation
        summary = run_evaluation()
        
        # 3. Assert results
        self.assertIsNotNone(summary)
        self.assertEqual(summary["total_videos"], 3)
        self.assertEqual(summary["processed_successfully"], 3)
        self.assertEqual(summary["failed_count"], 0)
        self.assertEqual(summary["metrics"]["category_accuracy_pct"], 100.0)
        self.assertEqual(summary["metrics"]["face_detection_accuracy_pct"], 100.0)
        self.assertEqual(summary["metrics"]["speaking_detection_accuracy_pct"], 100.0)
        self.assertEqual(summary["metrics"]["avg_face_confidence"], 0.9)
        self.assertEqual(summary["metrics"]["avg_voice_confidence"], 0.85)
        self.assertIn("local_pipeline", summary["sources_seen"])
