from src.shared.models import AudioResult, Category, FaceResult

# Lip-sync threshold — must match face_pipeline.LIP_SYNC_AMBIGUITY_THRESHOLD
LIP_SYNC_THRESHOLD: float = 0.6

# Minimum face_ratio to trust has_face for classification
FACE_RATIO_GUARD: float = 0.2

# ---------------------------------------------------------------------------
# TASK-002: Evidence scoring weights and boundaries
# ---------------------------------------------------------------------------
EVIDENCE_WEIGHTS = {
    'face': 0.30,    # face_ratio + effective_frames
    'voice': 0.35,   # speech_ratio + mean_speech
    'sync': 0.35,    # lip_sync_score
}

# Classification boundaries for manager-facing decisions
EVIDENCE_APPROVED_THRESHOLD: float = 0.75
EVIDENCE_REVIEW_THRESHOLD: float = 0.55


def compute_evidence_score(
    face_ratio: float,
    speech_ratio: float,
    lip_sync_score: float,
    effective_face_ratio: float = 0.0,
    mean_speech: float = 0.0,
) -> dict:
    """Compute a continuous evidence score for manager-facing decisions.

    TASK-002: Replaces hard cliff-effect thresholds with a smooth scoring
    formula. This does NOT replace Categories 1-5 — those remain as internal
    raw classifier output. The evidence score is an *additional layer* that
    controls APPROVED / MANUAL_REVIEW / REJECTED decisions.

    Parameters
    ----------
    face_ratio : float
        Fraction of frames with a face detected.
    speech_ratio : float
        Fraction of audio containing speech.
    lip_sync_score : float
        Lip-sync correlation score (-1.0 to 1.0).
    effective_face_ratio : float
        Validated face ratio (YOLO + MediaPipe confirmed).
    mean_speech : float
        Mean speech energy.

    Returns
    -------
    dict with keys:
        evidence_score : float (0.0 - 1.0)
        manager_decision : str (APPROVED / MANUAL_REVIEW / REJECTED)
        s_face : float
        s_voice : float
        s_sync : float
        has_critical_zero : bool
    """
    # Use effective_face_ratio if available, otherwise fall back to face_ratio
    eff_face = effective_face_ratio if effective_face_ratio > 0 else face_ratio

    # Sub-scores (each normalized to [0, 1])
    s_face = min(1.0, (face_ratio / 0.5) * 0.6 + (eff_face / 0.8) * 0.4)
    s_voice = min(1.0, (speech_ratio / 0.4) * 0.5 + (mean_speech / 0.15) * 0.5)
    s_sync = lip_sync_score if lip_sync_score >= 0 else 0.4  # -1.0 → neutral

    # Weighted combination
    score = (
        EVIDENCE_WEIGHTS['face'] * s_face
        + EVIDENCE_WEIGHTS['voice'] * s_voice
        + EVIDENCE_WEIGHTS['sync'] * s_sync
    )
    score = round(max(0.0, min(1.0, score)), 4)

    # Critical zero check: face or voice completely absent
    has_critical_zero = (face_ratio < 0.05 and eff_face < 0.05) or (
        speech_ratio < 0.05 and mean_speech < 0.02
    )

    # Manager decision
    if score >= EVIDENCE_APPROVED_THRESHOLD and not has_critical_zero:
        manager_decision = "APPROVED"
    elif score >= EVIDENCE_REVIEW_THRESHOLD:
        manager_decision = "MANUAL_REVIEW"
    else:
        manager_decision = "REJECTED"

    return {
        "evidence_score": score,
        "manager_decision": manager_decision,
        "s_face": round(s_face, 4),
        "s_voice": round(s_voice, 4),
        "s_sync": round(s_sync, 4),
        "has_critical_zero": has_critical_zero,
    }


def classify(face_result: FaceResult, audio_result: AudioResult) -> Category:
    """Map face + audio results to one of five influencer categories.

    Decision table
    --------------
    Cat 1: Talking head (face + speech + lip sync confirmed)
    Cat 2: Face + voice-over (face + speech + lip sync NOT confirmed)
    Cat 3: Face + music (face + no speech + music)
    Cat 4: Voice-over no face (no face + speech)
    Cat 5: Music only (no face + no speech)
    """
    try:
        from src.scoring.strict_classifier import classify_video_strict
    except ImportError:
        from scratch.strict_classifier import classify_video_strict
    decision = classify_video_strict(
        frames_with_face=face_result.frames_with_face,
        total_frames_sampled=face_result.total_frames,
        mean_speech=audio_result.mean_speech,
        speech_ratio=audio_result.speech_ratio,
        lip_sync_score=face_result.lip_sync_score,
        video_duration_sec=audio_result.video_duration_sec,
        multiple_faces_inconsistent=face_result.multiple_faces_inconsistent,
        face_ratio=face_result.face_ratio,
        validated_face_frames=getattr(face_result, "validated_face_frames", 0),
        validated_face_ratio=getattr(face_result, "validated_face_ratio", 0.0),
        face_validation_status=getattr(face_result, "face_validation_status", "RAW_ONLY"),
        effective_face_ratio=getattr(face_result, "effective_face_ratio", None),
        effective_face_frames=getattr(face_result, "effective_face_frames", None),
    )
    has_face = decision["has_face"]
    speaking = decision["speaking"]

    # Detect whether audio was missing from the source file
    no_audio_source = (
        not audio_result.has_audio
        and audio_result.speech_ratio == 0.0
    )

    if has_face:
        if speaking:
            cat = Category.CATEGORY_1
            reason = decision.get("reason", "Face present and lip sync confirms speaking")
        else:
            has_speech_audio = (audio_result.mean_speech >= 0.05 and audio_result.speech_ratio >= 0.2)
            if has_speech_audio:
                cat = Category.CATEGORY_2
                reason = "Face visible and speech detected, but lip sync does not confirm speaking"
            elif audio_result.has_music:
                cat = Category.CATEGORY_3
                reason = "Face visible + music, no speech"
            else:
                cat = Category.CATEGORY_3
                if no_audio_source:
                    reason = "Face visible — no audio stream in downloaded file"
                else:
                    reason = "Face visible, fallback to Cat 3"
    else:
        has_speech_audio = (audio_result.mean_speech >= 0.05 and audio_result.speech_ratio >= 0.2)
        if has_speech_audio:
            cat = Category.CATEGORY_4
            reason = "No face, speech detected"
        else:
            cat = Category.CATEGORY_5
            reason = "No face, no speech"

    print(f"[Classify] face_ratio={face_result.face_ratio:.3f} "
          f"lip={face_result.lip_sync_score:.3f} speech_ratio={audio_result.speech_ratio:.3f} "
          f"mean_speech={audio_result.mean_speech:.3f} "
          f"-> Cat {cat.value} | {reason}", flush=True)

    # TASK-002: Compute evidence score as additional layer (logged for observability)
    eff_face_ratio = getattr(face_result, "effective_face_ratio", face_result.face_ratio)
    evidence = compute_evidence_score(
        face_ratio=face_result.face_ratio,
        speech_ratio=audio_result.speech_ratio,
        lip_sync_score=face_result.lip_sync_score,
        effective_face_ratio=eff_face_ratio,
        mean_speech=audio_result.mean_speech,
    )

    print(f"[Evidence] score={evidence['evidence_score']:.4f} "
          f"decision={evidence['manager_decision']} "
          f"(face={evidence['s_face']:.3f} voice={evidence['s_voice']:.3f} "
          f"sync={evidence['s_sync']:.3f})", flush=True)

    # Return Category only for backward compatibility with api.py, main.py, batch_run.py
    return cat


def classify_with_evidence(face_result: FaceResult, audio_result: AudioResult):
    """Classify and return both the raw category and evidence score.

    TASK-002: This is the extended API that returns both the internal
    Category (1-5) and the evidence scoring dict for manager-facing decisions.

    Returns
    -------
    tuple[Category, dict]
        (category, evidence_dict)
    """
    cat = classify(face_result, audio_result)
    eff_face_ratio = getattr(face_result, "effective_face_ratio", face_result.face_ratio)
    evidence = compute_evidence_score(
        face_ratio=face_result.face_ratio,
        speech_ratio=audio_result.speech_ratio,
        lip_sync_score=face_result.lip_sync_score,
        effective_face_ratio=eff_face_ratio,
        mean_speech=audio_result.mean_speech,
    )
    return cat, evidence


def classify_face_only(face_result) -> dict:
    """Fast face-only classification — 3-tier Phase One decision.

    Accepts either FaceResult (legacy) or FastFaceResult (new lightweight).
    Does NOT rely on MediaPipe landmarks or lip-sync.

    Decision logic (in order):
      1. NO_VALID_FRAMES — sampled_frames == 0
      2. FACE_PRESENT — strong evidence:
           (frames_with_face >= 3 AND max_face_area_ratio >= 0.02)
           OR (face_ratio >= 0.50 AND max_face_area_ratio >= 0.015)
      3. FACE_POSSIBLE_REVIEW — any weak evidence:
           frames_with_face >= 1 OR face_ratio >= 0.10 OR max_face_area_ratio >= 0.005
      4. NO_FACE — no evidence

    Returns a result dict with:
      - phase_one_label: "FACE_PRESENT" / "FACE_POSSIBLE_REVIEW" / "NO_FACE" / "NO_VALID_FRAMES"
      - category: 3 (face present/review), 5 (no face), or 0 (no valid frames)
      - All detector evidence fields
    """
    face_ratio = getattr(face_result, "face_ratio", 0.0)
    max_face_area_ratio = getattr(face_result, "max_face_area_ratio", 0.0)
    sampled_frames = getattr(face_result, "sampled_frames", 0)
    frames_with_face = getattr(face_result, "frames_with_face", 0)
    detector_reason = getattr(face_result, "decision_reason", "")
    average_confidence = getattr(face_result, "average_confidence", 0.0)
    max_confidence = getattr(face_result, "max_confidence", 0.0)
    detector_backend = getattr(face_result, "detector_backend", "yolo")

    # Validity fields
    video_valid = getattr(face_result, "video_valid", True)
    frames_decoded = getattr(face_result, "frames_decoded", 0)
    decode_error = getattr(face_result, "decode_error", "")
    file_size_bytes = getattr(face_result, "file_size_bytes", 0)
    duration_sec = getattr(face_result, "duration_sec", 0.0)
    suspicious_small_file = getattr(face_result, "suspicious_small_file", False)
    frame_details = getattr(face_result, "frame_details", [])

    # ── Strong thresholds ──────────────────────────────────────────────
    STRONG_FRAMES_MIN = 3
    STRONG_AREA_MIN = 0.02
    STRONG_RATIO_MIN = 0.50
    STRONG_AREA_RATIO_MIN = 0.015
    # ── Weak/review thresholds ─────────────────────────────────────────
    REVIEW_FRAMES_MIN = 1
    REVIEW_RATIO_MIN = 0.10
    REVIEW_AREA_MIN = 0.005

    if sampled_frames == 0:
        label = "NO_VALID_FRAMES"
        category = 0
        category_label = "No Valid Frames"
        face = False
        reason = "no valid decoded frames"
        if decode_error:
            reason += f": {decode_error}"
    elif (
        (frames_with_face >= STRONG_FRAMES_MIN and max_face_area_ratio >= STRONG_AREA_MIN)
        or (face_ratio >= STRONG_RATIO_MIN and max_face_area_ratio >= STRONG_AREA_RATIO_MIN)
    ):
        label = "FACE_PRESENT"
        category = 3
        category_label = "Face Present"
        face = True
        if frames_with_face >= STRONG_FRAMES_MIN and max_face_area_ratio >= STRONG_AREA_MIN:
            reason = (
                f"strong face evidence (frames={frames_with_face}>={STRONG_FRAMES_MIN}, "
                f"area={max_face_area_ratio:.3f}>={STRONG_AREA_MIN})"
            )
        else:
            reason = (
                f"strong face evidence (ratio={face_ratio:.3f}>={STRONG_RATIO_MIN}, "
                f"area={max_face_area_ratio:.3f}>={STRONG_AREA_RATIO_MIN})"
            )
    elif (
        frames_with_face >= REVIEW_FRAMES_MIN
        or face_ratio >= REVIEW_RATIO_MIN
        or max_face_area_ratio >= REVIEW_AREA_MIN
    ):
        label = "FACE_POSSIBLE_REVIEW"
        category = 3
        category_label = "Face Possible - Review"
        face = True
        reason = (
            f"weak face evidence — review "
            f"(ratio={face_ratio:.3f}, area={max_face_area_ratio:.3f}, "
            f"frames={frames_with_face}/{sampled_frames})"
        )
    else:
        label = "NO_FACE"
        category = 5
        category_label = "No Face"
        face = False
        reason = (
            f"valid frames but no face detected "
            f"(ratio={face_ratio:.3f}, area={max_face_area_ratio:.3f}, "
            f"frames={frames_with_face}/{sampled_frames})"
        )

    print(
        f"[FAST FACE RESULT] face_ratio={face_ratio:.3f} "
        f"area={max_face_area_ratio:.3f} "
        f"frames={frames_with_face}/{sampled_frames} "
        f"-> {label} (Cat {category})",
        flush=True,
    )

    return {
        "category": category,
        "category_label": category_label,
        "phase_one_label": label,
        "has_face": face,
        "face_ratio": round(face_ratio, 4),
        "max_face_area_ratio": round(max_face_area_ratio, 4),
        "sampled_frames": sampled_frames,
        "frames_with_face": frames_with_face,
        "decision_reason": reason,
        "detector_reason": detector_reason,
        "average_confidence": round(average_confidence, 4),
        "max_confidence": round(max_confidence, 4),
        "detector_backend": detector_backend,
        "mode": "fast_face_only",
        "audio_skipped": True,
        "lip_sync_skipped": True,
        "landmark_validation_skipped": True,
        "video_valid": video_valid,
        "frames_decoded": frames_decoded,
        "decode_error": decode_error,
        "file_size_bytes": file_size_bytes,
        "duration_sec": duration_sec,
        "suspicious_small_file": suspicious_small_file,
        "frame_details": frame_details,
    }
