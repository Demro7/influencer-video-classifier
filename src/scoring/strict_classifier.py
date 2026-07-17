"""
strict_classifier.py
===================
Strict video content classifier based on:
1. Face detection consistency and duration.
2. Speech audio energy and ratio.
3. Lip-sync confirmation thresholds.
"""

from typing import Any, Dict, Optional
import os

SYNC_UNAVAILABLE_APPROVAL_MODE = os.getenv("SYNC_UNAVAILABLE_APPROVAL_MODE", "disabled")
ALLOW_APPROVAL_WITH_SYNC_UNAVAILABLE = (SYNC_UNAVAILABLE_APPROVAL_MODE == "guarded")

def run_strict_classifier_with_logging(account: str, video_id: str, payload: dict) -> dict:
    """
    Standardized wrapper around classify_video_strict that logs:
    STRICT_INPUT account=<username> video_id=<video_id> payload=<json>
    STRICT_OUTPUT account=<username> video_id=<video_id> result=<json>
    """
    import json
    import logging
    logger = logging.getLogger("strict_classifier")

    # 1. Map total_frames to total_frames_sampled
    total_frames_sampled = payload.get("total_frames_sampled")
    if total_frames_sampled is None:
        total_frames_sampled = payload.get("total_frames", 60)

    frames_with_face = payload.get("frames_with_face", 0)
    
    # 2. Map face_ratio
    face_ratio = payload.get("face_ratio")
    if face_ratio is None:
        face_ratio = (frames_with_face / total_frames_sampled) if total_frames_sampled > 0 else 0.0

    # Lip sync score
    lip_sync_score = payload.get("lip_sync_score", -1.0)
    if lip_sync_score is None:
        lip_sync_score = -1.0

    # Map/extract effective_face_ratio with fallback for backward compatibility
    eff_ratio = payload.get("effective_face_ratio")
    status = str(payload.get("face_validation_status", "RAW_ONLY"))
    if eff_ratio is None:
        if status in ('REJECTED_FALSE_FACE', 'NO_RELIABLE_FACE'):
            eff_ratio = 0.0
        elif status in ('VALIDATED', 'VALIDATED_BY_MEDIAPIPE'):
            eff_ratio = face_ratio
        else:
            eff_ratio = face_ratio

    eff_frames = payload.get("effective_face_frames")
    if eff_frames is None:
        if status in ('REJECTED_FALSE_FACE', 'NO_RELIABLE_FACE'):
            eff_frames = 0
        elif status in ('VALIDATED', 'VALIDATED_BY_MEDIAPIPE'):
            eff_frames = frames_with_face
        else:
            eff_frames = frames_with_face

    # Extra parameters for no-sync approval checks
    is_static_face = bool(payload.get("is_static_face", False))
    singing_ratio = float(payload.get("singing_ratio", 0.0))
    vocal_music_ratio = float(payload.get("vocal_music_ratio", 0.0))
    music_ratio = float(payload.get("music_ratio", 0.0))
    audio_classification = str(payload.get("audio_classification", "unknown"))

    # Build input payload containing all required fields for strict classifier and logging
    input_payload = {
        "frames_with_face": int(frames_with_face),
        "total_frames": int(payload.get("total_frames", total_frames_sampled)),
        "total_frames_sampled": int(total_frames_sampled),
        "face_ratio": round(float(face_ratio), 4),
        "lip_sync_score": round(float(lip_sync_score), 4),
        "mean_speech": round(float(payload.get("mean_speech", 0.0)), 4),
        "speech_ratio": round(float(payload.get("speech_ratio", 0.0)), 4),
        "multiple_faces_inconsistent": bool(payload.get("multiple_faces_inconsistent", False)),
        "video_duration_sec": round(float(payload.get("video_duration_sec", 10.0)), 2),
        "has_audio": bool(payload.get("has_audio", True)),
        "is_static_face": is_static_face,
        "validated_face_frames": int(payload.get("validated_face_frames", 0)),
        "validated_face_ratio": round(float(payload.get("validated_face_ratio", 0.0)), 4),
        "face_validation_status": status,
        "effective_face_ratio": round(float(eff_ratio), 4),
        "effective_face_frames": int(eff_frames),
        "singing_ratio": round(singing_ratio, 4),
        "vocal_music_ratio": round(vocal_music_ratio, 4),
        "music_ratio": round(music_ratio, 4),
        "audio_classification": audio_classification
    }

    input_log = f"STRICT_INPUT account={account} video_id={video_id} payload={json.dumps(input_payload)}"
    logger.info(input_log)
    print(input_log)

    result = classify_video_strict(
        frames_with_face=input_payload["frames_with_face"],
        total_frames_sampled=input_payload["total_frames_sampled"],
        mean_speech=input_payload["mean_speech"],
        speech_ratio=input_payload["speech_ratio"],
        lip_sync_score=input_payload["lip_sync_score"],
        video_duration_sec=input_payload["video_duration_sec"],
        multiple_faces_inconsistent=input_payload["multiple_faces_inconsistent"],
        face_ratio=input_payload["face_ratio"],
        validated_face_frames=input_payload["validated_face_frames"],
        validated_face_ratio=input_payload["validated_face_ratio"],
        face_validation_status=input_payload["face_validation_status"],
        effective_face_ratio=input_payload["effective_face_ratio"],
        effective_face_frames=input_payload["effective_face_frames"],
        is_static_face=input_payload["is_static_face"],
        singing_ratio=input_payload["singing_ratio"],
        vocal_music_ratio=input_payload["vocal_music_ratio"],
        music_ratio=input_payload["music_ratio"],
        audio_classification=input_payload["audio_classification"]
    )

    output_log = f"STRICT_OUTPUT account={account} video_id={video_id} result={json.dumps(result)}"
    logger.info(output_log)
    print(output_log)

    # Consolidated diagnostic line for easy grep & analysis
    diag = (
        f"STRICT_DIAGNOSTIC account={account} video_id={video_id}"
        f" has_face={result.get('has_face')}"
        f" speaking={result.get('speaking')}"
        f" face_ratio={input_payload['face_ratio']}"
        f" eff_face_ratio={input_payload['effective_face_ratio']}"
        f" eff_face_frames={input_payload['effective_face_frames']}"
        f" face_val_status={input_payload['face_validation_status']}"
        f" speech_ratio={input_payload['speech_ratio']}"
        f" mean_speech={input_payload['mean_speech']}"
        f" lip_sync={input_payload['lip_sync_score']}"
        f" s_face={result.get('s_face', 'N/A')}"
        f" s_voice={result.get('s_voice', 'N/A')}"
        f" s_sync={result.get('s_sync', 'N/A')}"
        f" evidence_score={result.get('evidence_score', 'N/A')}"
        f" sync_available={result.get('sync_available', 'N/A')}"
        f" evidence_score_available_modalities={result.get('evidence_score_available_modalities', 'N/A')}"
        f" approval_blocker={result.get('approval_blocker', 'None')}"
        f" approval_basis={result.get('approval_basis', 'None')}"
        f" failed_sync_unavailable_constraints={json.dumps(result.get('failed_sync_unavailable_constraints', []))}"
        f" has_critical_zero={result.get('has_critical_zero', 'N/A')}"
        f" manager_decision={result.get('manager_decision', 'N/A')}"
        f" reason={result.get('reason', 'N/A')}"
    )
    logger.info(diag)
    print(diag)

    return result

def classify_video_strict(
    frames_with_face: int,
    total_frames_sampled: int,
    mean_speech: float,
    speech_ratio: float,
    lip_sync_score: float,
    video_duration_sec: float = 10.0,
    multiple_faces_inconsistent: bool = False,
    face_ratio: Optional[float] = None,
    validated_face_frames: int = 0,
    validated_face_ratio: float = 0.0,
    face_validation_status: str = 'RAW_ONLY',
    effective_face_ratio: Optional[float] = None,
    effective_face_frames: Optional[int] = None,
    is_static_face: bool = False,
    singing_ratio: float = 0.0,
    vocal_music_ratio: float = 0.0,
    music_ratio: float = 0.0,
    audio_classification: str = "unknown"
) -> Dict[str, Any]:
    if face_ratio is None:
        face_ratio = (frames_with_face / total_frames_sampled) if total_frames_sampled > 0 else 0.0

    # Treat these as face not present:
    # REJECTED_FALSE_FACE, NO_RELIABLE_FACE
    if face_validation_status in ('REJECTED_FALSE_FACE', 'NO_RELIABLE_FACE'):
        result = {
            "has_face": False,
            "speaking": False,
            "reason": f"Face validation rejected: status={face_validation_status}, raw YOLO={frames_with_face} but validated={validated_face_frames}"
        }
        return _add_evidence_scoring(
            result, 
            face_ratio, 
            speech_ratio, 
            lip_sync_score, 
            0.0, 
            mean_speech,
            effective_face_frames=0,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=is_static_face,
            singing_ratio=singing_ratio,
            vocal_music_ratio=vocal_music_ratio,
            music_ratio=music_ratio,
            audio_classification=audio_classification
        )

    # Decide effective metrics
    if effective_face_ratio is None:
        if face_validation_status in ('VALIDATED', 'VALIDATED_BY_MEDIAPIPE'):
            effective_face_ratio = face_ratio
        elif face_validation_status in ('YOLO_STRONG_MEDIAPIPE_UNCLEAR', 'YOLO_PARTIAL_MEDIAPIPE_UNCLEAR', 'YOLO_PARTIAL_MEDIAPIPE_PARTIAL'):
            effective_face_ratio = face_ratio
        else:
            effective_face_ratio = face_ratio

    if effective_face_frames is None:
        if face_validation_status in ('VALIDATED', 'VALIDATED_BY_MEDIAPIPE'):
            effective_face_frames = frames_with_face
        elif face_validation_status in ('YOLO_STRONG_MEDIAPIPE_UNCLEAR', 'YOLO_PARTIAL_MEDIAPIPE_UNCLEAR', 'YOLO_PARTIAL_MEDIAPIPE_PARTIAL'):
            effective_face_frames = frames_with_face
        else:
            effective_face_frames = frames_with_face

    # Safety bounds check
    if effective_face_frames is None:
        effective_face_frames = int(effective_face_ratio * total_frames_sampled) if total_frames_sampled > 0 else 0

    has_face = True

    if video_duration_sec < 3.0:
        has_face = False
        face_reason = 'Short appearance (< 3 seconds)'
    elif effective_face_frames < 5:
        has_face = False
        face_reason = f"Too few validated frames with face ({effective_face_frames})"
    elif effective_face_ratio < 0.25:
        has_face = False
        face_reason = f"Face ratio too low ({effective_face_ratio:.4f} < 0.25)"
    elif multiple_faces_inconsistent:
        has_face = False
        face_reason = 'No consistent face detected (multiple inconsistent faces)'
    else:
        face_reason = ''

    if not has_face:
        result = {
            "has_face": False,
            "speaking": False,
            "reason": face_reason or "No consistent face detected"
        }
        return _add_evidence_scoring(
            result, 
            face_ratio, 
            speech_ratio, 
            lip_sync_score, 
            effective_face_ratio or 0.0, 
            mean_speech,
            effective_face_frames=effective_face_frames or 0,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=is_static_face,
            singing_ratio=singing_ratio,
            vocal_music_ratio=vocal_music_ratio,
            music_ratio=music_ratio,
            audio_classification=audio_classification
        )

    # 2. AUDIO RULES
    # Tiered speech detection: VAD speech_ratio is more reliable than PANNs mean_speech.
    # If speech_ratio >= 0.5 (strong VAD confirmation), accept speech even with low mean_speech.
    # If speech_ratio >= 0.2, require mean_speech >= 0.05 as corroboration.
    # Below speech_ratio 0.2, treat as no speech.
    if speech_ratio >= 0.5:
        has_speech = True   # Strong VAD confirmation overrides low PANNs score
    elif speech_ratio >= 0.2 and mean_speech >= 0.05:
        has_speech = True   # Moderate VAD + moderate PANNs = speech
    else:
        has_speech = False  # Insufficient evidence of speech

    # CASE 2: IF HAS_FACE AND NO_SPEECH
    if not has_speech:
        result = {
            "has_face": True,
            "speaking": False,
            "reason": "Face visible but no speech detected"
        }
        return _add_evidence_scoring(
            result, 
            face_ratio, 
            speech_ratio, 
            lip_sync_score, 
            effective_face_ratio or face_ratio, 
            mean_speech,
            effective_face_frames=effective_face_frames or frames_with_face,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=is_static_face,
            singing_ratio=singing_ratio,
            vocal_music_ratio=vocal_music_ratio,
            music_ratio=music_ratio,
            audio_classification=audio_classification
        )

    # 3. LIP SYNC RULES & FINAL CLASSIFICATION
    # CASE 3: IF HAS_FACE AND SPEECH AND lip_sync_score >= 0.6
    if lip_sync_score >= 0.6:
        result = {
            "has_face": True,
            "speaking": True,
            "reason": "Face present and lip sync confirms speaking"
        }
        return _add_evidence_scoring(
            result, 
            face_ratio, 
            speech_ratio, 
            lip_sync_score, 
            effective_face_ratio, 
            mean_speech,
            effective_face_frames=effective_face_frames,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=is_static_face,
            singing_ratio=singing_ratio,
            vocal_music_ratio=vocal_music_ratio,
            music_ratio=music_ratio,
            audio_classification=audio_classification
        )

    # CASE 4: IF HAS_FACE AND SPEECH BUT lip_sync unclear (-1)
    if lip_sync_score == -1:
        if face_ratio > 0.5:
            result = {
                "has_face": True,
                "speaking": True,
                "reason": "Face present, speech detected, lip sync unclear but high face ratio"
            }
        else:
            result = {
                "has_face": True,
                "speaking": False,
                "reason": "Face present, speech detected, lip sync unclear and low face ratio"
            }
        return _add_evidence_scoring(
            result, 
            face_ratio, 
            speech_ratio, 
            lip_sync_score, 
            effective_face_ratio, 
            mean_speech,
            effective_face_frames=effective_face_frames,
            multiple_faces_inconsistent=multiple_faces_inconsistent,
            is_static_face=is_static_face,
            singing_ratio=singing_ratio,
            vocal_music_ratio=vocal_music_ratio,
            music_ratio=music_ratio,
            audio_classification=audio_classification
        )

    # IF HAS_FACE AND SPEECH BUT lip_sync_score < 0.6 (NOT_SPEAKING)
    result = {
        "has_face": True,
        "speaking": False,
        "reason": "Face present and speech detected but lip sync confirms not speaking"
    }
    return _add_evidence_scoring(
        result, 
        face_ratio, 
        speech_ratio, 
        lip_sync_score, 
        effective_face_ratio, 
        mean_speech,
        effective_face_frames=effective_face_frames,
        multiple_faces_inconsistent=multiple_faces_inconsistent,
        is_static_face=is_static_face,
        singing_ratio=singing_ratio,
        vocal_music_ratio=vocal_music_ratio,
        music_ratio=music_ratio,
        audio_classification=audio_classification
    )

def _add_evidence_scoring(
    result: dict,
    face_ratio: float,
    speech_ratio: float,
    lip_sync_score: float,
    effective_face_ratio: float,
    mean_speech: float,
    effective_face_frames: int = 0,
    multiple_faces_inconsistent: bool = False,
    is_static_face: bool = False,
    singing_ratio: float = 0.0,
    vocal_music_ratio: float = 0.0,
    music_ratio: float = 0.0,
    audio_classification: str = "unknown"
) -> dict:
    """Add evidence_score and manager_decision fields to a classify result.

    TASK-002: Computes a continuous evidence score as an additional layer
    on top of the raw has_face/speaking/reason output. This does NOT
    modify existing category logic — it only adds new fields.

    Returns the same dict with added keys:
        evidence_score, manager_decision, s_face, s_voice, s_sync, has_critical_zero,
        sync_available, evidence_score_available_modalities, approval_blocker,
        approval_basis, failed_sync_unavailable_constraints
    """
    WEIGHTS = {'face': 0.30, 'voice': 0.35, 'sync': 0.35}
    APPROVED_THRESHOLD = 0.75
    REVIEW_THRESHOLD = 0.55

    eff_face = effective_face_ratio if effective_face_ratio > 0 else face_ratio

    s_face = min(1.0, (face_ratio / 0.5) * 0.6 + (eff_face / 0.8) * 0.4)
    s_voice = min(1.0, (speech_ratio / 0.4) * 0.7 + (mean_speech / 0.15) * 0.3)
    
    # Check if sync (MediaPipe landmark validation) is available
    if lip_sync_score >= 0:
        s_sync = lip_sync_score
        sync_available = True
        evidence_score = (
            WEIGHTS['face'] * s_face
            + WEIGHTS['voice'] * s_voice
            + WEIGHTS['sync'] * s_sync
        )
        evidence_score = round(max(0.0, min(1.0, evidence_score)), 4)
        evidence_score_available_modalities = evidence_score
    else:
        # Legacy/backwards compatibility score treats missing data as neutral (s_sync=0.4)
        s_sync = 0.4
        sync_available = False
        evidence_score = (
            WEIGHTS['face'] * s_face
            + WEIGHTS['voice'] * s_voice
            + WEIGHTS['sync'] * s_sync
        )
        evidence_score = round(max(0.0, min(1.0, evidence_score)), 4)
        # Exclude sync modality from available modalities score
        evidence_score_available_modalities = (
            WEIGHTS['face'] * s_face + WEIGHTS['voice'] * s_voice
        ) / 0.65
        evidence_score_available_modalities = round(max(0.0, min(1.0, evidence_score_available_modalities)), 4)

    has_critical_zero = (face_ratio < 0.05 and eff_face < 0.05) or (
        speech_ratio < 0.05 and mean_speech < 0.02
    )

    # Determine speech status to help with reason updates and approval checks
    if speech_ratio >= 0.5:
        has_speech = True
    elif speech_ratio >= 0.2 and mean_speech >= 0.05:
        has_speech = True
    else:
        has_speech = False

    failed_constraints = []
    approval_basis = None
    approval_blocker = None

    from src.scoring import strict_classifier
    # Dynamically read current config variables to handle unit tests patches correctly
    mode = getattr(strict_classifier, "SYNC_UNAVAILABLE_APPROVAL_MODE", "disabled")
    allow_approval_sync_unavail = getattr(strict_classifier, "ALLOW_APPROVAL_WITH_SYNC_UNAVAILABLE", False) or (mode == "guarded")

    if sync_available:
        if evidence_score >= APPROVED_THRESHOLD and not has_critical_zero:
            manager_decision = "APPROVED"
            approval_basis = "SYNC_CONFIRMED"
        elif evidence_score >= REVIEW_THRESHOLD:
            manager_decision = "MANUAL_REVIEW"
        else:
            manager_decision = "REJECTED"
    else:
        # Sync is unavailable: check strict constraints for guarded approvals
        
        # 1. evidence_score_available_modalities >= 0.75
        if evidence_score_available_modalities < APPROVED_THRESHOLD:
            failed_constraints.append(f"evidence_score_available_modalities >= {APPROVED_THRESHOLD} (got {evidence_score_available_modalities})")
            
        # 2. s_face >= 0.75
        if s_face < 0.75:
            failed_constraints.append(f"s_face >= 0.75 (got {s_face})")
            
        # 3. effective_face_ratio >= 0.50
        if eff_face < 0.50:
            failed_constraints.append(f"effective_face_ratio >= 0.50 (got {eff_face})")
            
        # 4. effective_face_frames >= 30
        if effective_face_frames < 30:
            failed_constraints.append(f"effective_face_frames >= 30 (got {effective_face_frames})")
            
        # 5. s_voice >= 0.90
        if s_voice < 0.90:
            failed_constraints.append(f"s_voice >= 0.90 (got {s_voice})")
            
        # 6. speech_ratio >= 0.50
        if speech_ratio < 0.50:
            failed_constraints.append(f"speech_ratio >= 0.50 (got {speech_ratio})")
            
        # 7. not multiple_faces_inconsistent
        if multiple_faces_inconsistent:
            failed_constraints.append("not multiple_faces_inconsistent (got True)")
            
        # 8. not is_static_face
        if is_static_face:
            failed_constraints.append("not is_static_face (got True)")
            
        # 9. not music_singing_dominant
        music_singing_dominant = (
            audio_classification in ("singing", "music_only")
            or (singing_ratio >= 0.40 or vocal_music_ratio >= 0.40)
        )
        if music_singing_dominant:
            failed_constraints.append("not music_singing_dominant (got True)")
            
        # 10. audio_classification not in ("singing", "music_only")
        if audio_classification in ("singing", "music_only"):
            failed_constraints.append(f"audio_classification not in ('singing', 'music_only') (got {audio_classification})")

        # Policy enable check
        if not allow_approval_sync_unavail:
            failed_constraints.append(f"SYNC_UNAVAILABLE_APPROVAL_MODE is disabled (mode={mode})")

        # Determine decision based on constraint checks
        if len(failed_constraints) == 0 and not has_critical_zero:
            manager_decision = "APPROVED"
            approval_basis = "FACE_VOICE_STRONG_SYNC_UNAVAILABLE"
            approval_blocker = None
            result["reason"] = "Face and speech evidence are strong; lip-sync unavailable, but guarded approval constraints passed."
        else:
            if evidence_score_available_modalities >= APPROVED_THRESHOLD:
                # Modalities score qualifies but blocked by policy or constraints
                approval_blocker = "SYNC_UNAVAILABLE"
            
            # Decide between MANUAL_REVIEW and REJECTED
            if evidence_score_available_modalities >= REVIEW_THRESHOLD or evidence_score >= REVIEW_THRESHOLD:
                manager_decision = "MANUAL_REVIEW"
            else:
                manager_decision = "REJECTED"

            # Update reason with failure details if face and speech exist
            if result.get("has_face") and has_speech:
                result["reason"] = (
                    "Face and speech are present, but lip-sync validation is unavailable; "
                    f"manual review required. Blocked by constraints: {', '.join(failed_constraints)}."
                )

    result["evidence_score"] = evidence_score
    result["manager_decision"] = manager_decision
    result["s_face"] = round(s_face, 4)
    result["s_voice"] = round(s_voice, 4)
    result["s_sync"] = round(s_sync, 4)
    result["has_critical_zero"] = has_critical_zero
    result["sync_available"] = sync_available
    result["evidence_score_available_modalities"] = evidence_score_available_modalities
    result["approval_blocker"] = approval_blocker
    result["approval_basis"] = approval_basis
    result["failed_sync_unavailable_constraints"] = failed_constraints

    return result


