import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Mock heavy ML packages to allow importing pipeline modules during unit test discovery
class MockTracerWarning(Warning):
    pass

mock_torch = MagicMock()
mock_torch.__version__ = "2.0.0"
mock_torch.__path__ = []  # Tells Python it is a package
mock_torch.jit.TracerWarning = MockTracerWarning

mock_nn = MagicMock()
mock_nn.__path__ = []

sys.modules['torch'] = mock_torch
sys.modules['torch.nn'] = mock_nn
sys.modules['torch.nn.functional'] = MagicMock()
sys.modules['torch.jit'] = MagicMock()
sys.modules['torch.distributed'] = MagicMock()
sys.modules['torchvision'] = MagicMock()
sys.modules['torchaudio'] = MagicMock()
sys.modules['ultralytics'] = MagicMock()

from src.classifier.interface import get_classifier, classify_video
from src.classifier.local import LocalClassifier
from src.classifier.qwen import QwenClassifier
from src.classifier.hybrid import HybridClassifier

class TestClassifierInterface(unittest.TestCase):
    def setUp(self):
        self.orig_backend = os.environ.get("CLASSIFIER_BACKEND")

    def tearDown(self):
        if self.orig_backend is not None:
            os.environ["CLASSIFIER_BACKEND"] = self.orig_backend
        else:
            os.environ.pop("CLASSIFIER_BACKEND", None)

    def test_resolve_local_backend(self):
        os.environ["CLASSIFIER_BACKEND"] = "local"
        classifier = get_classifier()
        self.assertIsInstance(classifier, LocalClassifier)

    def test_resolve_qwen_backend(self):
        os.environ["CLASSIFIER_BACKEND"] = "qwen"
        classifier = get_classifier()
        self.assertIsInstance(classifier, QwenClassifier)

    def test_resolve_hybrid_backend(self):
        os.environ["CLASSIFIER_BACKEND"] = "hybrid"
        classifier = get_classifier()
        self.assertIsInstance(classifier, HybridClassifier)

    @patch("src.classifier.local.LocalClassifier.classify_video")
    def test_classify_video_delegates_to_backend(self, mock_classify):
        os.environ["CLASSIFIER_BACKEND"] = "local"
        mock_classify.return_value = {"category": 1, "has_face": True, "speaking": True}
        
        res = classify_video("dummy_path.mp4")
        mock_classify.assert_called_once_with("dummy_path.mp4")
        self.assertEqual(res["category"], 1)
