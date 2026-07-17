import unittest
import numpy as np
from src.detection.vision.face_validation import decide_face_validation_status, validate_face_with_mediapipe, expand_box
from src.shared.models import FaceResult
from src.scoring.strict_classifier import classify_video_strict

class TestFaceValidation(unittest.TestCase):
    def test_strong_yolo_unclear_mediapipe(self):
        """
        YOLO 60/60 and MediaPipe 0/60 should return YOLO_STRONG_MEDIAPIPE_UNCLEAR,
        has_face=True, effective_face_ratio=1.0.
        """
        metrics = decide_face_validation_status(
            yolo_frames=60,
            total_frames=60,
            landmark_valid_frames=0,
            lip_sync_score=-1.0,
            multiple_faces_inconsistent=False
        )
        self.assertEqual(metrics["face_validation_status"], "YOLO_STRONG_MEDIAPIPE_UNCLEAR")
        self.assertEqual(metrics["effective_face_ratio"], 1.0)
        self.assertEqual(metrics["validated_face_frames"], 0)
        self.assertEqual(metrics["effective_face_frames"], 60)
        self.assertEqual(metrics["face_presence_source"], "yolo_fallback")

        # Check FaceResult model integrates it correctly
        face_res = FaceResult(**metrics)
        self.assertTrue(face_res.has_face)
        self.assertEqual(face_res.effective_face_ratio, 1.0)
        self.assertEqual(face_res.effective_face_frames, 60)

        # Check strict classifier integrates it correctly
        decision = classify_video_strict(
            frames_with_face=60,
            total_frames_sampled=60,
            mean_speech=0.5,
            speech_ratio=0.5,
            lip_sync_score=-1.0,
            face_ratio=1.0,
            validated_face_frames=metrics["validated_face_frames"],
            validated_face_ratio=metrics["validated_face_ratio"],
            face_validation_status=metrics["face_validation_status"],
            effective_face_ratio=metrics["effective_face_ratio"],
            effective_face_frames=metrics["effective_face_frames"]
        )
        self.assertTrue(decision["has_face"])

    def test_low_yolo_unclear_mediapipe(self):
        """
        Low YOLO ratio and MediaPipe 0 should return NO_RELIABLE_FACE or REJECTED_FALSE_FACE.
        Both should result in has_face=False in model and classifier.
        """
        metrics = decide_face_validation_status(
            yolo_frames=10,
            total_frames=60,
            landmark_valid_frames=0,
            lip_sync_score=-1.0,
            multiple_faces_inconsistent=False
        )
        self.assertIn(metrics["face_validation_status"], ("NO_RELIABLE_FACE", "REJECTED_FALSE_FACE"))
        self.assertEqual(metrics["effective_face_ratio"], 0.0)
        self.assertEqual(metrics["effective_face_frames"], 0)

        face_res = FaceResult(**metrics)
        self.assertFalse(face_res.has_face)

        decision = classify_video_strict(
            frames_with_face=10,
            total_frames_sampled=60,
            mean_speech=0.5,
            speech_ratio=0.5,
            lip_sync_score=-1.0,
            face_ratio=10/60,
            validated_face_frames=metrics["validated_face_frames"],
            validated_face_ratio=metrics["validated_face_ratio"],
            face_validation_status=metrics["face_validation_status"],
            effective_face_ratio=metrics["effective_face_ratio"],
            effective_face_frames=metrics["effective_face_frames"]
        )
        self.assertFalse(decision["has_face"])

    def test_validated_by_mediapipe(self):
        """
        MediaPipe valid frames above threshold should return VALIDATED_BY_MEDIAPIPE.
        """
        metrics = decide_face_validation_status(
            yolo_frames=40,
            total_frames=60,
            landmark_valid_frames=5,
            lip_sync_score=-1.0,
            multiple_faces_inconsistent=False
        )
        self.assertEqual(metrics["face_validation_status"], "VALIDATED_BY_MEDIAPIPE")
        self.assertEqual(metrics["effective_face_ratio"], round(40/60, 4))
        self.assertEqual(metrics["validated_face_frames"], 5)
        self.assertEqual(metrics["effective_face_frames"], 40)
        self.assertEqual(metrics["face_presence_source"], "mediapipe_supported_yolo")

        face_res = FaceResult(**metrics)
        self.assertTrue(face_res.has_face)

    def test_empty_crop_should_not_crash(self):
        """
        Empty/invalid crops should be handled safely and not crash validate_face_with_mediapipe.
        """
        # Empty frame
        empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
        results, shape, source, crop, crop_info = validate_face_with_mediapipe(empty_frame, (0, 0, 0, 0))
        self.assertEqual(source, "failed")
        self.assertIsNone(crop)

        # Invalid/empty crop bbox on normal frame
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        results, shape, source, crop, crop_info = validate_face_with_mediapipe(frame, (50, 50, 40, 40)) # x2 < x1, y2 < y1
        # Should fall back to full frame, and if full frame fails, return failed
        self.assertEqual(source, "failed")

    def test_expand_box_padding(self):
        """
        Test box expansion padding logic.
        """
        nx1, ny1, nx2, ny2 = expand_box(10, 10, 20, 20, 100, 100, pad_ratio=0.45)
        # bw=10, pad = 4
        # nx1 = max(0, 10-4) = 6
        # ny1 = max(0, 10-4) = 6
        # nx2 = min(100, 20+4) = 24
        # ny2 = min(100, 20+4) = 24
        self.assertEqual((nx1, ny1, nx2, ny2), (6, 6, 24, 24))

if __name__ == "__main__":
    unittest.main()
