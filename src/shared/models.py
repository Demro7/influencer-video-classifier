from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List


class Category(Enum):
    CATEGORY_1 = 1
    CATEGORY_2 = 2
    CATEGORY_3 = 3
    CATEGORY_4 = 4
    CATEGORY_5 = 5


@dataclass
class VideoItem:
    id: str
    url: str
    title: Optional[str] = None


@dataclass
class FaceResult:
    lip_sync_score: float = 0.0
    face_ratio: float = 0.0
    frames_with_face: int = 0
    total_frames: int = 60
    multiple_faces_inconsistent: bool = False
    is_static_face: bool = False
    face_detector_has_face: bool = False
    face_detector_ratio: float = 0.0
    face_landmarks_available: bool = False
    face_landmark_frame_count: int = 0
    landmark_crop_attempted: bool = False
    landmark_crop_success_frames: int = 0
    landmark_full_frame_fallback_frames: int = 0
    landmark_failed_frames: int = 0
    landmark_frames: int = 0
    landmark_required_frames: int = 0
    # --- Validated face fields (raw YOLO vs confirmed human face) ---
    yolo_frames_with_face: int = 0
    yolo_face_ratio: float = 0.0
    landmark_valid_frames: int = 0
    validated_face_frames: int = 0
    validated_face_ratio: float = 0.0
    face_validation_status: str = "RAW_ONLY"
    # --- New validation/pipeline fields ---
    effective_face_ratio: float = 0.0
    face_presence_source: str = "none"
    mediapipe_success_source: str = "none"
    crop_landmark_frames: int = 0
    full_frame_fallback_landmark_frames: int = 0
    effective_face_frames: int = 0
    # --- Phase 2 diagnostic and second-pass fields ---
    face_first_pass_frames_with_face: int = 0
    face_first_pass_total_frames: int = 60
    face_second_pass_attempted: bool = False
    face_second_pass_frames_with_face: int = 0
    face_second_pass_regions_used: List[str] = field(default_factory=list)
    face_second_pass_success: bool = False
    face_detection_contact_sheet_path: str = ""
    first_pass_face_ratio: float = 0.0
    second_pass_face_ratio: float = 0.0
    mediapipe_crop_too_small: bool = False
    mediapipe_upscaled_crop_used: bool = False
    mediapipe_full_frame_fallback_used: bool = False
    mediapipe_landmark_frames: int = 0

    def __init__(self, *args, **kwargs):
        self._has_face_override = kwargs.pop("has_face", None)
        if len(args) > 0:
            if isinstance(args[0], bool) or args[0] is None:
                self._has_face_override = args[0]
                remaining_args = args[1:]
            else:
                remaining_args = args
        else:
            remaining_args = []

        fields = [
            "lip_sync_score", "face_ratio", "frames_with_face", "total_frames",
            "multiple_faces_inconsistent", "is_static_face", "face_detector_has_face",
            "face_detector_ratio", "face_landmarks_available", "face_landmark_frame_count",
            "landmark_crop_attempted", "landmark_crop_success_frames",
            "landmark_full_frame_fallback_frames", "landmark_failed_frames",
            "landmark_frames", "landmark_required_frames",
            "yolo_frames_with_face", "yolo_face_ratio", "landmark_valid_frames",
            "validated_face_frames", "validated_face_ratio", "face_validation_status",
            "effective_face_ratio", "face_presence_source", "mediapipe_success_source",
            "crop_landmark_frames", "full_frame_fallback_landmark_frames", "effective_face_frames",
            "face_first_pass_frames_with_face", "face_first_pass_total_frames",
            "face_second_pass_attempted", "face_second_pass_frames_with_face",
            "face_second_pass_regions_used", "face_second_pass_success",
            "face_detection_contact_sheet_path", "first_pass_face_ratio",
            "second_pass_face_ratio", "mediapipe_crop_too_small", "mediapipe_upscaled_crop_used",
            "mediapipe_full_frame_fallback_used", "mediapipe_landmark_frames"
        ]
        for i, val in enumerate(remaining_args):
            if i < len(fields):
                kwargs[fields[i]] = val

        self.lip_sync_score = kwargs.get("lip_sync_score", 0.0)
        self.face_ratio = kwargs.get("face_ratio", 0.0)
        self.frames_with_face = kwargs.get("frames_with_face", 0)
        self.total_frames = kwargs.get("total_frames", 60)
        self.multiple_faces_inconsistent = kwargs.get("multiple_faces_inconsistent", False)
        self.is_static_face = kwargs.get("is_static_face", False)
        self.face_detector_has_face = kwargs.get("face_detector_has_face", False)
        self.face_detector_ratio = kwargs.get("face_detector_ratio", 0.0)
        self.face_landmarks_available = kwargs.get("face_landmarks_available", False)
        self.face_landmark_frame_count = kwargs.get("face_landmark_frame_count", 0)
        self.landmark_crop_attempted = kwargs.get("landmark_crop_attempted", False)
        self.landmark_crop_success_frames = kwargs.get("landmark_crop_success_frames", 0)
        self.landmark_full_frame_fallback_frames = kwargs.get("landmark_full_frame_fallback_frames", 0)
        self.landmark_failed_frames = kwargs.get("landmark_failed_frames", 0)
        self.landmark_frames = kwargs.get("landmark_frames", 0)
        self.landmark_required_frames = kwargs.get("landmark_required_frames", 0)
        self.yolo_frames_with_face = kwargs.get("yolo_frames_with_face", 0)
        self.yolo_face_ratio = kwargs.get("yolo_face_ratio", 0.0)
        self.landmark_valid_frames = kwargs.get("landmark_valid_frames", 0)
        self.validated_face_frames = kwargs.get("validated_face_frames", 0)
        self.validated_face_ratio = kwargs.get("validated_face_ratio", 0.0)
        self.face_validation_status = kwargs.get("face_validation_status", "RAW_ONLY")
        self.effective_face_ratio = kwargs.get("effective_face_ratio", 0.0)
        self.face_presence_source = kwargs.get("face_presence_source", "none")
        self.mediapipe_success_source = kwargs.get("mediapipe_success_source", "none")
        self.crop_landmark_frames = kwargs.get("crop_landmark_frames", 0)
        self.full_frame_fallback_landmark_frames = kwargs.get("full_frame_fallback_landmark_frames", 0)
        self.effective_face_frames = kwargs.get("effective_face_frames", 0)
        self.face_first_pass_frames_with_face = kwargs.get("face_first_pass_frames_with_face", 0)
        self.face_first_pass_total_frames = kwargs.get("face_first_pass_total_frames", 60)
        self.face_second_pass_attempted = kwargs.get("face_second_pass_attempted", False)
        self.face_second_pass_frames_with_face = kwargs.get("face_second_pass_frames_with_face", 0)
        self.face_second_pass_regions_used = kwargs.get("face_second_pass_regions_used", [])
        self.face_second_pass_success = kwargs.get("face_second_pass_success", False)
        self.face_detection_contact_sheet_path = kwargs.get("face_detection_contact_sheet_path", "")
        self.first_pass_face_ratio = kwargs.get("first_pass_face_ratio", 0.0)
        self.second_pass_face_ratio = kwargs.get("second_pass_face_ratio", 0.0)
        self.mediapipe_crop_too_small = kwargs.get("mediapipe_crop_too_small", False)
        self.mediapipe_upscaled_crop_used = kwargs.get("mediapipe_upscaled_crop_used", False)
        self.mediapipe_full_frame_fallback_used = kwargs.get("mediapipe_full_frame_fallback_used", False)
        self.mediapipe_landmark_frames = kwargs.get("mediapipe_landmark_frames", 0)

    @property
    def has_face(self) -> bool:
        if self._has_face_override is not None:
            return self._has_face_override
        
        status = self.face_validation_status
        if status in ("REJECTED_FALSE_FACE", "NO_RELIABLE_FACE"):
            return False

        ratio = self.effective_face_ratio
        if ratio <= 0.0:
            ratio = self.face_ratio

        fwf = self.effective_face_frames
        if fwf == 0:
            fwf = self.frames_with_face
        if fwf == 0 and ratio > 0.0:
            fwf = int(ratio * self.total_frames)

        if fwf < 5:
            return False
        if ratio < 0.25:
            return False
        if self.multiple_faces_inconsistent:
            return False
        return True


@dataclass
class AudioResult:
    has_music: bool = False
    speech_ratio: float = 0.0
    music_ratio: float = 0.0
    audio_status: str = ""
    evidence: str = ""
    mean_speech: float = 0.0
    has_audio: bool = True
    video_duration_sec: float = 0.0

    def __init__(self, *args, **kwargs):
        self._has_speech_override = kwargs.pop("has_speech", None)
        kwargs.pop("speaking", None)
        if len(args) > 0:
            if isinstance(args[0], bool) or args[0] is None:
                self._has_speech_override = args[0]
                remaining_args = args[1:]
            else:
                remaining_args = args
        else:
            remaining_args = []

        fields = [
            "has_music", "speech_ratio", "music_ratio", "audio_status",
            "evidence", "mean_speech", "has_audio", "video_duration_sec"
        ]
        for i, val in enumerate(remaining_args):
            if i < len(fields):
                kwargs[fields[i]] = val

        self.has_music = kwargs.get("has_music", False)
        self.speech_ratio = kwargs.get("speech_ratio", 0.0)
        self.music_ratio = kwargs.get("music_ratio", 0.0)
        self.audio_status = kwargs.get("audio_status", "")
        self.evidence = kwargs.get("evidence", "")
        self.mean_speech = kwargs.get("mean_speech", 0.0)
        self.has_audio = kwargs.get("has_audio", True)
        self.video_duration_sec = kwargs.get("video_duration_sec", 0.0)

    @property
    def has_speech(self) -> bool:
        if self._has_speech_override is not None:
            return self._has_speech_override
        if self.speech_ratio >= 0.5:
            return True
        return self.speech_ratio >= 0.2 and self.mean_speech >= 0.05


@dataclass
class ClassificationResult:
    video_id: str
    category: Category
    face_result: FaceResult
    audio_result: AudioResult
