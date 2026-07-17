"""
classification_task.py
======================
Implements the influencer face and voice classification task.
Processes Excel inputs, unifies sheets, scrapes/downloads recent videos,
runs vision + audio pipelines under voice-first priority logic,
and exports results to Classification_Task_Results.xlsx.
"""

from __future__ import annotations

import os
import sys

# Apply Windows asyncio cleanup patch early
try:
    from src.shared.async_patch import apply_asyncio_patch
    apply_asyncio_patch()
except Exception:
    pass

import re
import json
import time
import uuid
import shutil
import tempfile
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple, TypedDict

import pandas as pd
import openpyxl

from src.shared.models import FaceResult, AudioResult
from src.detection.vision.face_pipeline import run_face_pipeline, FastFaceResult, run_fast_face_pipeline
from src.detection.audio.pipeline import _get_vad, _get_pann, PipelineConfig
from src.detection.audio.preprocess import load_and_normalise
from src.detection.audio.chunking import chunk_waveform
from src.detection.audio.features import aggregate_features, build_chunk_features
from src.detection.audio.extract import extract_audio
from src.detection.merger.classify import classify_face_only

# Log configuration
try:
    from src.shared.safe_logger import get_safe_logger
    logger = get_safe_logger("classification_task")
except ImportError:
    logger = logging.getLogger("classification_task")

CLASSIFICATION_PROGRESS: Dict[str, Any] = {}
CLASSIFICATION_RESULTS: Dict[str, List[Dict[str, Any]]] = {}
ACTIVE_RUN_ID: Optional[str] = None

def _has_face(face_res) -> bool:
    if not face_res:
        return False

    def _safe_val(attr, default):
        val = getattr(face_res, attr, default)
        if isinstance(val, (int, float, bool)):
            return val
        if "Mock" in type(val).__name__:
            return default
        try:
            return type(default)(val)
        except Exception:
            return default

    frames_with_face = _safe_val("frames_with_face", 0)
    total_frames = _safe_val("total_frames", 60)
    face_ratio = _safe_val("face_ratio", 0.0)
    multiple_faces_inconsistent = _safe_val("multiple_faces_inconsistent", False)
    lip_sync_score = _safe_val("lip_sync_score", 0.0)

    if frames_with_face == 0 and face_ratio > 0.0:
        frames_with_face = int(face_ratio * total_frames)

    fvs = getattr(face_res, "face_validation_status", "RAW_ONLY")
    if not isinstance(fvs, str):
        fvs = "RAW_ONLY"

    try:
        from src.scoring.strict_classifier import classify_video_strict
    except ImportError:
        from scratch.strict_classifier import classify_video_strict
    decision = classify_video_strict(
        frames_with_face=frames_with_face,
        total_frames_sampled=total_frames,
        mean_speech=0.5,
        speech_ratio=0.5,
        lip_sync_score=lip_sync_score,
        multiple_faces_inconsistent=multiple_faces_inconsistent,
        face_ratio=face_ratio,
        validated_face_frames=_safe_val("validated_face_frames", 0),
        validated_face_ratio=_safe_val("validated_face_ratio", 0.0),
        face_validation_status=fvs,
        effective_face_ratio=_safe_val("effective_face_ratio", None),
        effective_face_frames=_safe_val("effective_face_frames", None),
    )
    return decision["has_face"]

def _compute_video_face_status(face_res) -> str:
    if not face_res:
        return "FACE_NOT_PRESENT"
    second_pass_frames = getattr(face_res, "face_second_pass_frames_with_face", 0) or 0
    validated_frames = getattr(face_res, "validated_face_frames", 0) or 0
    lip_score = getattr(face_res, "lip_sync_score", -1.0)
    if lip_score is None:
        lip_score = -1.0
    if second_pass_frames >= 10 and validated_frames == 0 and lip_score == -1.0:
        return "FACE_CANDIDATES_NOT_VALIDATED"
    return "FACE_PRESENT" if _has_face(face_res) else "FACE_NOT_PRESENT"


def determine_scrape_failure_status(error_str: str, scrape_meta: dict, effective_auth_mode: str) -> str:
    """Classifies live scraping failure root causes into granular statuses."""
    err_lower = error_str.lower()
    
    # 1. BROWSER_CRASH check
    browser_crash_kws = [
        "browsercontext.new_page",
        "target page, context or browser has been closed",
        "targetclosederror",
        "browser has been closed",
        "context has been closed",
        "page has been closed",
        "closed",
        "connection lost",
        "disconnected",
        "browser crash",
        "playwright context closure",
        "browser context closure"
    ]
    if any(kw in err_lower for kw in browser_crash_kws):
        return "BROWSER_CRASH"
        
    # 2. RATE_LIMITED check
    rate_limit_kws = ["429", "too many requests", "rate limit", "rate_limit", "rate-limit"]
    if any(kw in err_lower for kw in rate_limit_kws) or (scrape_meta and scrape_meta.get("http_429_seen")):
        return "RATE_LIMITED"
        
    # 3. CDN_EXPIRED check
    cdn_expired_kws = [
        "expired", "sig_expired", "token_expired", "cdn_expired",
        "token expired", "signature expired", "signature_expired",
        "signature=expired"
    ]
    if any(kw in err_lower for kw in cdn_expired_kws):
        return "CDN_EXPIRED"
        
    # 4. ANON_BLOCKED vs AUTH_REQUIRED check
    has_401 = scrape_meta and (scrape_meta.get("http_401_seen") or scrape_meta.get("web_profile_info_status") in ("401", "unauthorized"))
    has_login_redirect = scrape_meta and scrape_meta.get("login_redirect")
    
    anon_blocked_kws = [
        "login redirect", "login_redirect", "redirect to login",
        "blocked", "anonymous scraping was blocked", "401", "unauthorized"
    ]
    is_blocked_indicator = (
        has_401 
        or has_login_redirect 
        or any(kw in err_lower for kw in anon_blocked_kws)
    )
    if is_blocked_indicator:
        if effective_auth_mode == "anonymous":
            return "ANON_BLOCKED"
        else:
            return "AUTH_REQUIRED"
            
    return "FAILED"


# ──────────────────────────────────────────────────────────────────────────────
# Typed definitions
# ──────────────────────────────────────────────────────────────────────────────

class ScrapedVideoInfo(TypedDict):
    url: str
    local_path: str
    date: str
    duration_sec: float

class InfluencerRow(TypedDict):
    platform: str
    username: str
    profile_url: str

# ──────────────────────────────────────────────────────────────────────────────
# Reader and Writer
# ──────────────────────────────────────────────────────────────────────────────

def normalize_classification_input(file_path: str) -> List[Dict[str, Any]]:
    """Loads and normalizes the input spreadsheet into a canonical schema."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    sheets = {}
    if ext in (".xlsx", ".xls"):
        try:
            sheets = pd.read_excel(file_path, sheet_name=None)
        except Exception as exc:
            raise ValueError(f"Failed to read Excel file: {exc}")
    elif ext == ".csv":
        try:
            df = pd.read_csv(file_path)
            sheets = {"Default": df}
        except Exception as exc:
            raise ValueError(f"Failed to read CSV file: {exc}")
    else:
        raise ValueError("Unsupported file format. Please upload an Excel (.xlsx, .xls) or CSV (.csv) file.")

    def infer_platform_from_url(url: str) -> str:
        if not url or pd.isna(url):
            return "Instagram"
        url_lower = str(url).lower()
        if "instagram.com" in url_lower:
            return "Instagram"
        if "tiktok.com" in url_lower:
            return "TikTok"
        if "snapchat.com" in url_lower:
            return "Snapchat"
        return "Instagram"

    def generate_profile_url(platform: str, username: str) -> str:
        plat = str(platform).strip().lower()
        user = str(username).strip()
        if plat == "instagram":
            return f"https://www.instagram.com/{user}/"
        elif plat == "tiktok":
            return f"https://www.tiktok.com/@{user}"
        elif plat in ("snapchat", "snap"):
            return f"https://www.snapchat.com/add/{user}"
        return f"https://www.instagram.com/{user}/"

    # 1. Classification_List sheet
    if "Classification_List" in sheets:
        df = sheets["Classification_List"]
        cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
        
        user_col = None
        for k in ('username', 'user_name', 'insta_user', 'tiktok_user'):
            if k in cols_lower:
                user_col = cols_lower[k]
                break
                
        url_col = None
        for k in ('profile_url', 'profile_link'):
            if k in cols_lower:
                url_col = cols_lower[k]
                break
                
        plat_col = cols_lower.get('platform', None)
        
        if user_col is not None:
            rows = []
            for _, r in df.iterrows():
                val_user = str(r[user_col]).strip()
                if not val_user or val_user.lower() in ("nan", ""):
                    continue
                
                val_url = str(r[url_col]).strip() if url_col and not pd.isna(r[url_col]) else ""
                val_plat = str(r[plat_col]).strip() if plat_col and not pd.isna(r[plat_col]) else ""
                
                if not val_plat:
                    val_plat = infer_platform_from_url(val_url)
                if not val_url and val_plat:
                    val_url = generate_profile_url(val_plat, val_user)
                    
                rows.append({
                    "platform": val_plat,
                    "username": val_user,
                    "profile_url": val_url
                })
            return rows

    # 2. Instagram/TikTok sheets
    has_insta_or_tiktok = any(s.strip() in ("Instagram", "TikTok") for s in sheets.keys())
    if has_insta_or_tiktok:
        rows = []
        for sname, df in sheets.items():
            platform_inferred = sname.strip()
            if platform_inferred not in ("Instagram", "TikTok"):
                continue
                
            cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
            
            user_col = None
            for k in ('insta_user', 'tiktok_user', 'username', 'user_name'):
                if k in cols_lower:
                    user_col = cols_lower[k]
                    break
                    
            url_col = None
            for k in ('profile_url', 'profile_link'):
                if k in cols_lower:
                    url_col = cols_lower[k]
                    break
                    
            plat_col = cols_lower.get('platform', None)
            
            if user_col is not None:
                for _, r in df.iterrows():
                    val_user = str(r[user_col]).strip()
                    if not val_user or val_user.lower() in ("nan", ""):
                        continue
                    
                    val_url = str(r[url_col]).strip() if url_col and not pd.isna(r[url_col]) else ""
                    val_plat = str(r[plat_col]).strip() if plat_col and not pd.isna(r[plat_col]) else platform_inferred
                    
                    if not val_url:
                        val_url = generate_profile_url(val_plat, val_user)
                        
                    rows.append({
                        "platform": val_plat,
                        "username": val_user,
                        "profile_url": val_url
                    })
        if rows:
            return rows

    # 3. Any sheet with user_name/profile_link (e.g. legacy scraper input)
    all_rows = []
    for sname, df in sheets.items():
        cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
        
        user_col = None
        for k in ('user_name', 'username', 'insta_user', 'tiktok_user'):
            if k in cols_lower:
                user_col = cols_lower[k]
                break
                
        url_col = None
        for k in ('profile_link', 'profile_url'):
            if k in cols_lower:
                url_col = cols_lower[k]
                break
                
        plat_col = cols_lower.get('platform', None)
        
        if user_col is not None:
            for _, r in df.iterrows():
                val_user = str(r[user_col]).strip()
                if not val_user or val_user.lower() in ("nan", ""):
                    continue
                
                val_url = str(r[url_col]).strip() if url_col and not pd.isna(r[url_col]) else ""
                val_plat = str(r[plat_col]).strip() if plat_col and not pd.isna(r[plat_col]) else ""
                
                if not val_plat:
                    val_plat = infer_platform_from_url(val_url)
                    if not val_plat:
                        if sname.strip() in ("Instagram", "TikTok", "Snapchat"):
                            val_plat = sname.strip()
                        else:
                            val_plat = "Instagram"
                            
                if not val_url and val_plat:
                    val_url = generate_profile_url(val_plat, val_user)
                    
                all_rows.append({
                    "platform": val_plat,
                    "username": val_user,
                    "profile_url": val_url
                })
    if all_rows:
        return all_rows

    supported_msg = (
        "Unsupported sheet or column schema in the uploaded file.\n"
        "Supported formats:\n"
        "1. Sheet 'Classification_List' with columns: 'username' (or 'user_name'), 'profile_url' (or 'profile_link'), and optional 'platform'.\n"
        "2. Sheets 'Instagram' and 'TikTok' with user columns (e.g. 'insta_user', 'tiktok_user') and optional 'profile_url'/'profile_link'.\n"
        "3. Any sheet with columns 'user_name' and 'profile_link' (platform optional)."
    )
    raise ValueError(supported_msg)


def load_classification_task_input(file_path: str) -> List[InfluencerRow]:
    """Reads Instagram and TikTok sheets from the Excel file and returns unified list."""
    rows = normalize_classification_input(file_path)
    logger.info("Normalized input: found %d Instagram and %d TikTok rows", 
                len([r for r in rows if r["platform"] == "Instagram"]),
                len([r for r in rows if r["platform"] == "TikTok"]))
    return rows


def copy_definitions_template(dest_path: str):
    """Copies the template to destination if it exists, preserving formats."""
    template_path = "Classification_Task_Output_Template.xlsx"
    if os.path.exists(template_path):
        shutil.copy(template_path, dest_path)
        logger.info("Copied template to %s", dest_path)
    else:
        # If template does not exist, create dummy file with correct sheets
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Classification_List"
        wb.create_sheet("Summary")
        wb.create_sheet("Field_Definitions")
        wb.save(dest_path)
        logger.warning("Template not found! Created blank Excel file: %s", dest_path)


def write_classification_results(dest_path: str, results: List[Dict[str, Any]], stats: Dict[str, int]):
    """Writes the results to Classification_Task_Results.xlsx sheets."""
    if not os.path.exists(dest_path):
        copy_definitions_template(dest_path)
        
    wb = openpyxl.load_workbook(dest_path)
    
    # 1. Populate Classification_List sheet
    if "Classification_List" in wb.sheetnames:
        ws = wb["Classification_List"]
        # Clear existing rows (keep header on row 1)
        if ws.max_row > 1:
            ws.delete_rows(2, ws.max_row)
    else:
        ws = wb.create_sheet("Classification_List", 0)
        
    # Header columns mapping from results keys
    headers = [
        "platform", "username", "profile_url",
        "scrape_status", "scrape_error", "scrape_attempts", "processed_video_count",
        "latest_video_url", "local_video_path", "video_date", "video_duration_sec",
        "evidence_source", "analysis_mode", "video_evidence_available",
        "face_status", "face_confidence", "face_evidence_notes",
        "voice_status", "voice_confidence", "voice_evidence_notes",
        "audio_classification", "speech_detected", "singing_music_detected", "background_music_detected",
        "foreground_speech_detected", "singer_or_external_voice_detected",
        "singing_ratio", "vocal_music_ratio", "music_ratio", "speech_ratio", "spoken_speech_confidence",
        "speaker_match_status", "lip_sync_status", "active_speaker_status",
        "selected_video_id", "selected_video_path", "selected_video_reason",
        "selected_frames_with_face", "selected_face_ratio", "selected_lip_sync_score",
        "selected_speech_ratio", "selected_mean_speech",
        "final_classification", "priority", "review_needed", "review_reason",
        "campaign_decision_focus", "final_score", "decision_confidence", "policy_reason",
        "audio_validation_status", "scrape_failure_reason", "model_evidence_json"
    ]
    
    header_display_names = {
        "campaign_decision_focus": "Campaign Focus",
        "final_score": "Final Score",
        "decision_confidence": "Decision Confidence",
        "policy_reason": "Policy Reason",
        "audio_validation_status": "Audio Validation Status",
        "scrape_failure_reason": "Scrape Failure Reason"
    }
    
    # Overwrite header row to ensure all columns are present and named correctly
    max_col = max(ws.max_column, 100)
    for c_idx in range(1, max_col + 1):
        if c_idx <= len(headers):
            h_key = headers[c_idx - 1]
            h_name = header_display_names.get(h_key, h_key)
            ws.cell(1, c_idx, h_name)
        else:
            ws.cell(1, c_idx, None)
            
    # Write data rows
    for r_idx, res in enumerate(results, 2):
        sanitized_res = deep_sanitize_pcloud_codes(res)
        for c_idx, h in enumerate(headers, 1):
            val = sanitized_res.get(h, None)
            # convert boolean to uppercase string or keep as standard excel value
            if isinstance(val, bool):
                val = str(val).upper()
            elif isinstance(val, (dict, list)):
                val = json.dumps(val, ensure_ascii=False)
            ws.cell(r_idx, c_idx, val)
            
    # 2. Populate Summary sheet
    if "Summary" in wb.sheetnames:
        ws_sum = wb["Summary"]
        if ws_sum.max_row > 1:
            ws_sum.delete_rows(2, ws_sum.max_row)
    else:
        ws_sum = wb.create_sheet("Summary")
        ws_sum.cell(1, 1, "metric")
        ws_sum.cell(1, 2, "value")
        
    # Write summary metrics
    summary_metrics = [
        ("Instagram usernames", stats.get("instagram_count", 0)),
        ("TikTok usernames", stats.get("tiktok_count", 0)),
        ("Total rows", stats.get("total_count", 0)),
        ("Processed rows", stats.get("processed_count", 0)),
        ("Failed scraping", stats.get("failed_scraping_count", 0)),
        ("FACE_PRESENT", stats.get("face_present_count", 0)),
        ("FACE_NOT_PRESENT", stats.get("face_not_present_count", 0)),
        ("OWN_VOICE", stats.get("own_voice_count", 0)),
        ("NOT_OWN_VOICE", stats.get("not_own_voice_count", 0)),
        ("MANUAL_REVIEW", stats.get("manual_review_count", 0)),
        ("ACCEPTED", stats.get("accepted_count", 0)),
        ("REJECTED", stats.get("rejected_count", 0)),
        ("Videos processed", stats.get("videos_processed", 0)),
        ("Videos skipped due to early exit", stats.get("videos_skipped_due_to_early_exit", 0)),
        ("Scraper failures", stats.get("scraper_failure_count", 0)),
        ("Audio missing", stats.get("audio_missing_count", 0)),
        ("Average processing time per account (sec)", stats.get("avg_processing_time_per_account", 0.0)),
        ("Average processing time per video (sec)", stats.get("avg_processing_time_per_video", 0.0)),
    ]
    
    for sum_idx, (metric, val) in enumerate(summary_metrics, 2):
        ws_sum.cell(sum_idx, 1, metric)
        ws_sum.cell(sum_idx, 2, val)
        
    wb.save(dest_path)
    logger.info("Saved results spreadsheet to %s", dest_path)

# ──────────────────────────────────────────────────────────────────────────────
# Detailed Audio Runner
# ──────────────────────────────────────────────────────────────────────────────

def run_audio_pipeline_custom(video_path: str) -> Optional[Any]:
    """Custom wrapper to extract detailed chunk-level metrics from a video file."""
    cfg = PipelineConfig()
    try:
        from src.shared.media_probe import probe_media
        probe = probe_media(video_path, quiet=True)
        if not probe.has_audio:
            from src.detection.audio.features import VideoFeatures
            vf = VideoFeatures(
                total_chunks=0, speech_chunks=0, music_chunks=0,
                speech_ratio=0.0, music_ratio=0.0, singing_ratio=0.0,
                vocal_music_ratio=0.0, mean_vocal_music_score=0.0,
                mean_speech_score=0.0, mean_music_score=0.0,
                mean_singing_score=0.0, mean_vad_ratio=0.0,
                max_speech_score=0.0, max_music_score=0.0,
                audio_status="NO_AUDIO_TRACK",
                evidence="No audio stream found in media file."
            )
            return vf

        from src.shared.runtime_paths import get_temp_dir
        with tempfile.TemporaryDirectory(dir=get_temp_dir()) as tmp:
            wav_path = os.path.join(tmp, "audio.wav")
            extract_audio(video_path, wav_path)
            waveform, sr = load_and_normalise(wav_path, trim_silence=cfg.trim_silence)
            
        if waveform.shape[-1] == 0:
            return None
            
        chunks = chunk_waveform(waveform, sr=sr, chunk_sec=cfg.chunk_sec, hop_sec=cfg.hop_sec)
        if not chunks:
            return None
            
        vad = _get_vad(cfg)
        vad_results = vad.filter_chunks(chunks, sr=sr)
        vad_ratio_map = {idx: ratio for idx, _, ratio in vad_results}
        
        pann = _get_pann(cfg)
        pann_scores = pann.predict_batch(chunks)
        
        chunk_features = [
            build_chunk_features(
                i,
                vad_ratio_map.get(i, 0.0),
                pann_scores[i],
                speech_pann_thresh=cfg.speech_pann_thresh,
                music_pann_thresh=cfg.music_pann_thresh
            )
            for i in range(len(chunks))
        ]
        video_features = aggregate_features(chunk_features)
        video_features.audio_status = "AUDIO_OK"
        video_features.evidence = f"speech_ratio={video_features.speech_ratio:.3f}, music_ratio={video_features.music_ratio:.3f}"
        return video_features
    except Exception as exc:
        if "ffmpeg failed" in str(exc) and "does not contain any stream" in str(exc):
            from src.detection.audio.features import VideoFeatures
            vf = VideoFeatures(
                total_chunks=0, speech_chunks=0, music_chunks=0,
                speech_ratio=0.0, music_ratio=0.0, singing_ratio=0.0,
                vocal_music_ratio=0.0, mean_vocal_music_score=0.0,
                mean_speech_score=0.0, mean_music_score=0.0,
                mean_singing_score=0.0, mean_vad_ratio=0.0,
                max_speech_score=0.0, max_music_score=0.0,
                audio_status="NO_AUDIO_TRACK",
                evidence="ffmpeg failed: Output file does not contain any stream (no audio track)."
            )
            return vf
        logger.error("Error running audio pipeline on %s: %s", video_path, exc)
        return None



# ──────────────────────────────────────────────────────────────────────────────
# Core Voice-First Rules and Decision Logic
# ──────────────────────────────────────────────────────────────────────────────

def classify_video_voice_and_face(
    vf: Optional[Any],
    face_res: Optional[FaceResult],
    speaker_match_status: str = "NO_REFERENCE",
    asr_transcript: Optional[str] = None
) -> Dict[str, Any]:
    """
    Evaluates one video using voice-first priority logic.
    """
    if vf is None:
        return {
            "audio_classification": "unclear",
            "speech_detected": False,
            "singing_music_detected": False,
            "background_music_detected": False,
            "foreground_speech_detected": False,
            "singer_or_external_voice_detected": False,
            "singing_ratio": 0.0,
            "vocal_music_ratio": 0.0,
            "music_ratio": 0.0,
            "speech_ratio": 0.0,
            "spoken_speech_confidence": 0.0,
            "face_status": _compute_video_face_status(face_res),
            "face_confidence": face_res.face_ratio if face_res else 0.0,
            "voice_status": "UNCLEAR",
            "voice_confidence": 0.5,
            "voice_notes": "Corrupted or missing audio.",
            "active_speaker_status": "UNCLEAR",
            "lip_sync_status": "UNCLEAR" if _has_face(face_res) else "NO_FACE",
            "speaker_match_status": speaker_match_status,
            "speech_chunks": 0,
            "total_chunks": 0,
            "mean_vad_ratio": 0.0,
            "vad_score": 0.0
        }

    if getattr(vf, "audio_status", "") == "NO_AUDIO_TRACK":
        return {
            "audio_classification": "no_audio",
            "speech_detected": False,
            "singing_music_detected": False,
            "background_music_detected": False,
            "foreground_speech_detected": False,
            "singer_or_external_voice_detected": False,
            "singing_ratio": 0.0,
            "vocal_music_ratio": 0.0,
            "music_ratio": 0.0,
            "speech_ratio": 0.0,
            "spoken_speech_confidence": 0.0,
            "face_status": _compute_video_face_status(face_res),
            "face_confidence": face_res.face_ratio if face_res else 0.0,
            "voice_status": "NO_SPEECH",
            "voice_confidence": 1.0,
            "voice_notes": getattr(vf, "evidence", "No audio track found in media file."),
            "active_speaker_status": "UNCLEAR",
            "lip_sync_status": "UNCLEAR" if _has_face(face_res) else "NO_FACE",
            "speaker_match_status": speaker_match_status,
            "speech_chunks": 0,
            "total_chunks": getattr(vf, "total_chunks", 0),
            "mean_vad_ratio": 0.0,
            "vad_score": 0.0
        }

    def _get_float(obj, attr, default=0.0):
        val = getattr(obj, attr, default)
        if isinstance(val, (int, float)):
            return float(val)
        return default

    # Safe extraction of attributes from vf (handling MagicMocks or older versions)
    vf_speech_ratio = _get_float(vf, "speech_ratio", 0.0)
    vf_mean_vad_ratio = _get_float(vf, "mean_vad_ratio", 0.0)
    vf_max_speech_score = _get_float(vf, "max_speech_score", 0.0)
    vf_singing_ratio = _get_float(vf, "singing_ratio", 0.0)
    vf_mean_singing_score = _get_float(vf, "mean_singing_score", 0.0)
    vf_vocal_music_ratio = _get_float(vf, "vocal_music_ratio", 0.0)
    vf_mean_vocal_music_score = _get_float(vf, "mean_vocal_music_score", 0.0)
    vf_music_ratio = _get_float(vf, "music_ratio", 0.0)
    vf_mean_music_score = _get_float(vf, "mean_music_score", 0.0)

    # Speech chunk counts vs singing/music chunk counts
    # A chunk is speech if speech_score >= 0.35 and vad_speech_ratio >= 0.3
    # We use aggregated ratios from VideoFeatures:
    speech_detected = vf_speech_ratio >= 0.20 and vf_mean_vad_ratio >= 0.08 and vf_max_speech_score >= 0.35
    
    # Fix 1: explicit detection for singing_ratio, vocal_music_ratio, music_ratio
    singing_detected = vf_singing_ratio >= 0.25 or vf_mean_singing_score >= 0.25
    vocal_music_detected = vf_vocal_music_ratio >= 0.25 or vf_mean_vocal_music_score >= 0.25
    music_detected = vf_music_ratio >= 0.25 or vf_mean_music_score >= 0.25
    
    # If singing_ratio >= 0.25 OR vocal_music_ratio >= 0.25: singing_music_detected = true
    singing_music_detected = singing_detected or vocal_music_detected or music_detected
    
    # Music dominates if music/singing scores are very high and speech ratio is low
    music_dominates = (vf_music_ratio >= 0.50 or vf_singing_ratio >= 0.40 or vf_vocal_music_ratio >= 0.40) or (
        (vf_mean_singing_score >= 0.35 or vf_mean_vocal_music_score >= 0.35) and vf_speech_ratio < 0.30
    )
    background_music_detected = singing_music_detected and speech_detected and (vf_mean_music_score >= 0.15 or vf_mean_singing_score >= 0.12 or vf_mean_vocal_music_score >= 0.12)
    
    # Determine audio_classification string
    if vf_speech_ratio < 0.05 and vf_music_ratio < 0.05 and vf_singing_ratio < 0.05 and vf_vocal_music_ratio < 0.05 and vf_mean_vad_ratio < 0.02:
        audio_classification = "silence"
    elif speech_detected and not (singing_detected or vocal_music_detected):
        audio_classification = "speech"
    elif (singing_detected or vocal_music_detected or music_detected) and not speech_detected:
        if vf_singing_ratio > vf_music_ratio or vf_vocal_music_ratio > vf_music_ratio:
            audio_classification = "singing"
        else:
            audio_classification = "music_only"
    elif speech_detected and (singing_detected or vocal_music_detected or music_detected):
        if vf_singing_ratio >= 0.25 or vf_vocal_music_ratio >= 0.25:
            audio_classification = "singing"
        else:
            audio_classification = "mixed"
    else:
        audio_classification = "unclear"
        
    singer_or_external_voice_detected = singing_detected or vocal_music_detected
    foreground_speech_detected = speech_detected and not music_dominates
    
    # Fix 2: spoken_speech_confidence
    spoken_speech_confidence = 0.0
    if speech_detected:
        base_conf = min(1.0, vf_speech_ratio * 1.2)
        penalty = max(0.0, vf_singing_ratio * 0.8) + max(0.0, vf_vocal_music_ratio * 0.8)
        if music_dominates:
            penalty += 0.5
        spoken_speech_confidence = max(0.0, base_conf - penalty)
        
    # If singing/vocal music dominates or spoken_speech_confidence is low, foreground speech is not clearly detected
    if spoken_speech_confidence < 0.40:
        foreground_speech_detected = False
        
    # Fix 6: ASR Lyric Guard
    lyric_guard_triggered = False
    lyric_guard_reason = ""
    if asr_transcript and (audio_classification in ("singing", "mixed") or vf_singing_ratio >= 0.20 or vf_vocal_music_ratio >= 0.20):
        words = [w.strip().lower() for w in asr_transcript.split() if w.strip()]
        unique_words = set(words)
        repetition_ratio = 1.0 - (len(unique_words) / len(words)) if words else 0.0
        
        if repetition_ratio > 0.40 or len(words) < 10 or vf_singing_ratio >= 0.25 or vf_vocal_music_ratio >= 0.25:
            lyric_guard_triggered = True
            lyric_guard_reason = "ASR transcript may be lyrics/background song; not used as own voice evidence."
            
    # Active Speaker and Lip-sync check
    lip_sync_status = "NO_FACE"
    active_speaker_status = "UNCLEAR"
    
    # We should determine local face status first to check if FACE_CANDIDATES_NOT_VALIDATED is true
    local_face_status = _compute_video_face_status(face_res)
    
    if _has_face(face_res) or local_face_status == "FACE_CANDIDATES_NOT_VALIDATED":
        lip_score = getattr(face_res, "lip_sync_score", -1.0)
        if lip_score is None:
            lip_score = -1.0
        if lip_score < 0.0:
            lip_sync_status = "UNCLEAR"
            if (foreground_speech_detected or speech_detected) and lip_score == -1.0:
                lip_sync_status = "LIPSYNC_UNAVAILABLE"
                active_speaker_status = "SPEAKER_UNCONFIRMED"
        elif lip_score >= 0.6:
            lip_sync_status = "SYNCED"
            if foreground_speech_detected:
                active_speaker_status = "INFLUENCER_SPEAKING"
            else:
                active_speaker_status = "BACKGROUND_AUDIO"
        else:
            lip_sync_status = "NOT_SYNCED"
            if singer_or_external_voice_detected:
                active_speaker_status = "SINGER_OR_OTHER_SPEAKER"
            else:
                active_speaker_status = "BACKGROUND_AUDIO"
    else:
        lip_sync_status = "NO_FACE"
        if foreground_speech_detected:
            active_speaker_status = "BACKGROUND_AUDIO"
            
    # Now determine voice_status
    voice_status = "UNCLEAR"
    voice_confidence = 0.5
    voice_notes = ""
    
    if audio_classification == "silence":
        voice_status = "NO_SPEECH"
        voice_confidence = 0.9
        voice_notes = "The audio track is silent."
    elif lyric_guard_triggered and speaker_match_status != "SAME_SPEAKER":
        voice_status = "NOT_OWN_VOICE"
        voice_confidence = 0.8
        voice_notes = lyric_guard_reason
    elif (audio_classification in ("singing", "music_only") or music_dominates) and not foreground_speech_detected:
        voice_status = "NOT_OWN_VOICE"
        voice_confidence = 0.85
        voice_notes = f"Audio is primarily {audio_classification}; no foreground speech detected."
    else:
        # Speech exists! Let's check speaker verification
        if speaker_match_status == "SAME_SPEAKER":
            voice_status = "OWN_VOICE"
            voice_confidence = 0.9
            voice_notes = "Speaker verification confirmed influencer's own voice."
        elif speaker_match_status == "DIFFERENT_SPEAKER":
            voice_status = "NOT_OWN_VOICE"
            voice_confidence = 0.9
            voice_notes = "Speaker verification detected a different speaker's voice."
        else:
            # No reference sample, use active speaker / lip sync
            if not _has_face(face_res) and local_face_status != "FACE_CANDIDATES_NOT_VALIDATED":
                voice_status = "UNCLEAR"
                voice_confidence = 0.5
                voice_notes = "Speech detected but no face/lip-sync or speaker reference to confirm influencer own voice."
                active_speaker_status = "UNCLEAR"
            else:
                if lip_sync_status == "SYNCED" and active_speaker_status == "INFLUENCER_SPEAKING" and foreground_speech_detected and not singing_music_detected and audio_classification == "speech" and not music_dominates:
                    voice_status = "LIKELY_OWN_VOICE"
                    voice_confidence = 0.8
                    voice_notes = "Mouth is synchronized with foreground speech; no singing/music dominates."
                elif lip_sync_status == "NOT_SYNCED":
                    voice_status = "NOT_OWN_VOICE"
                    voice_confidence = 0.75
                    voice_notes = "Visible mouth movements do not match the speech track (lip-sync mismatch)."
                elif lip_sync_status == "LIPSYNC_UNAVAILABLE":
                    voice_status = "SPEECH_DETECTED_FACE_UNCONFIRMED"
                    voice_confidence = 0.6
                    voice_notes = "Speech detected but lip-sync validation is unavailable (MediaPipe failed to extract face landmarks)."
                else:
                    voice_status = "UNCLEAR"
                    voice_confidence = 0.5
                    voice_notes = "Face visible but lip sync status is unclear."

    face_status = local_face_status
    face_confidence = face_res.face_ratio if face_res else 0.0

    return {
        "audio_classification": audio_classification,
        "speech_detected": speech_detected,
        "singing_music_detected": singing_music_detected,
        "background_music_detected": background_music_detected,
        "foreground_speech_detected": foreground_speech_detected,
        "singer_or_external_voice_detected": singer_or_external_voice_detected,
        "singing_ratio": vf_singing_ratio,
        "vocal_music_ratio": vf_vocal_music_ratio,
        "music_ratio": vf_music_ratio,
        "speech_ratio": vf_speech_ratio,
        "spoken_speech_confidence": spoken_speech_confidence,
        "face_status": face_status,
        "face_confidence": face_confidence,
        "voice_status": voice_status,
        "voice_confidence": voice_confidence,
        "voice_notes": voice_notes,
        "active_speaker_status": active_speaker_status,
        "lip_sync_status": lip_sync_status,
        "speaker_match_status": speaker_match_status,
        "speech_chunks": getattr(vf, "speech_chunks", 0),
        "total_chunks": getattr(vf, "total_chunks", 0),
        "mean_vad_ratio": vf_mean_vad_ratio,
        "vad_score": vf_mean_vad_ratio,
        "mediapipe_landmark_frames": face_res.face_landmark_frame_count if face_res else 0,
        "mediapipe_failure_reason": "MediaPipe extracted landmarks from too few frames" if face_res and face_res.face_landmark_frame_count < 3 else None
    }


# ---------------------------------------------------------------------------
# Audio Validation Status (per-video)
# ---------------------------------------------------------------------------
def _compute_audio_validation_status(v: Dict[str, Any], face_status: str = "UNCLEAR") -> str:
    """Compute audio_validation_status for a single video result.

    Returns one of:
        NO_AUDIO, SILENCE, MUSIC_ONLY, WEAK_SPEECH, CLEAR_SPEECH,
        BACKGROUND_OR_EXTERNAL_SPEECH, SPEECH_WITHOUT_VALID_FACE, UNKNOWN
    """
    has_audio = v.get("has_audio", True)
    if not has_audio:
        return "NO_AUDIO"

    speech_ratio = float(v.get("speech_ratio", 0.0))
    mean_speech = float(v.get("mean_speech", 0.0))
    music_ratio = float(v.get("music_ratio", 0.0))
    singing_ratio = float(v.get("singing_ratio", 0.0))
    vocal_music_ratio = float(v.get("vocal_music_ratio", 0.0))
    audio_classification = v.get("audio_classification", "unclear")

    # No meaningful speech
    if speech_ratio < 0.2 and mean_speech < 0.05:
        # Distinguish silence from music-only
        music_dominant = (music_ratio >= 0.25 or singing_ratio >= 0.25 or vocal_music_ratio >= 0.25
                          or audio_classification in ("singing", "music_only"))
        if music_dominant:
            return "MUSIC_ONLY"
        return "SILENCE"

    # Strong VAD confirmation: speech_ratio >= 0.5 overrides low mean_speech
    if speech_ratio >= 0.5:
        # Check if music/singing dominates even with speech present
        music_dominant = (audio_classification in ("singing", "music_only")
                          or (singing_ratio >= 0.40 or vocal_music_ratio >= 0.40))
        if music_dominant:
            return "BACKGROUND_OR_EXTERNAL_SPEECH"
        return "CLEAR_SPEECH"

    # Weak speech: ratio passes (0.2-0.5) but PANNs confidence is very low
    if speech_ratio >= 0.2 and mean_speech < 0.05:
        return "WEAK_SPEECH"

    # Clear speech detected (speech_ratio >= 0.2 and mean_speech >= 0.05)
    if speech_ratio >= 0.2 and mean_speech >= 0.05:
        # Check if music/singing dominates even with speech present
        music_dominant = (audio_classification in ("singing", "music_only")
                          or (singing_ratio >= 0.40 or vocal_music_ratio >= 0.40))
        if music_dominant:
            return "BACKGROUND_OR_EXTERNAL_SPEECH"
        return "CLEAR_SPEECH"

    return "UNKNOWN"


POLICIES = {
    "BALANCED": {
        "face_weight": 0.45,
        "voice_weight": 0.45,
        "scrape_weight": 0.10,
        "require_validated_face": False,
        "allow_voice_without_face": False,
        "manual_review_on_unclear": True,
        "early_exit_on_positive": True
    },
    "FACE_FIRST": {
        "face_weight": 0.65,
        "voice_weight": 0.25,
        "scrape_weight": 0.10,
        "require_validated_face": True,
        "allow_voice_without_face": False,
        "manual_review_on_unclear": True,
        "early_exit_on_face_positive": True
    },
    "VOICE_FIRST": {
        "face_weight": 0.25,
        "voice_weight": 0.65,
        "scrape_weight": 0.10,
        "require_validated_face": False,
        "allow_voice_without_face": True,
        "manual_review_on_unclear": True,
        "early_exit_on_voice_positive": True
    },
    "STRICT_FACE_AND_VOICE": {
        "face_weight": 0.50,
        "voice_weight": 0.50,
        "scrape_weight": 0.00,
        "require_validated_face": True,
        "require_own_voice": True,
        "allow_voice_without_face": False,
        "manual_review_on_unclear": False,
        "strict_rejection": True
    },
    "DISCOVERY_REVIEW": {
        "face_weight": 0.35,
        "voice_weight": 0.45,
        "scrape_weight": 0.20,
        "require_validated_face": False,
        "allow_voice_without_face": True,
        "manual_review_on_unclear": True,
        "prefer_manual_review_over_rejection": True
    }
}

def get_campaign_policy(campaign_decision_focus: str) -> dict:
    focus = (campaign_decision_focus or "BALANCED").upper()
    if focus not in POLICIES:
        focus = "BALANCED"
    return POLICIES[focus]

def compute_face_score(face_status: str, selected_video_metrics: dict) -> float:
    status = (face_status or "").upper()
    if status == "FACE_PRESENT":
        score = 1.0
    elif status == "FACE_NOT_PRESENT":
        score = 0.0
    else:
        score = 0.4
    
    validated_face_ratio = float(selected_video_metrics.get("validated_face_ratio", 0.0) or 0.0)
    lip_sync_score = float(selected_video_metrics.get("lip_sync_score", -1.0) or 0.0)
    
    if validated_face_ratio >= 0.5:
        score = min(1.0, score + 0.3)
    if lip_sync_score >= 0.6:
        score = 1.0
        
    return score

def compute_voice_score(voice_status: str, audio_validation_status: str, selected_video_metrics: dict) -> float:
    vs = (voice_status or "").upper()
    avs = (audio_validation_status or "").upper()
    
    if vs == "OWN_VOICE":
        return 1.0
    elif vs == "LIKELY_OWN_VOICE":
        return 0.85
    elif avs == "CLEAR_SPEECH":
        return 0.65
    elif vs == "SPEECH_WITHOUT_VALID_FACE" or avs == "SPEECH_WITHOUT_VALID_FACE":
        return 0.45
    elif vs == "WEAK_SPEECH" or avs == "WEAK_SPEECH":
        return 0.25
    elif vs == "MUSIC_ONLY" or avs == "MUSIC_ONLY":
        return 0.05
    elif vs == "NO_SPEECH" or avs in ("SILENCE", "NO_AUDIO"):
        return 0.0
    else:
        return 0.35

def compute_scrape_score(scrape_status: str) -> float:
    ss = (scrape_status or "").upper()
    if ss in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING"):
        return 1.0
    elif ss == "VIDEOS_FOUND_AUDIO_MISSING":
        return 0.5
    elif ss == "VIDEOS_FOUND_DOWNLOAD_FAILED":
        return 0.3
    elif ss in ("NO_PUBLIC_VIDEOS", "NO_VIDEOS"):
        return 0.0
    else:
        return 0.1


def classify_account_aggregated(
    platform: str,
    username: str,
    profile_url: str,
    video_results: List[Dict[str, Any]],
    scrape_status: str = "SUCCESS",
    scrape_error: str = "",
    scrape_attempts: int = 1,
    analysis_mode: str = "live_scraping",
    campaign_decision_focus: str = "BALANCED",
    influencer_id: Optional[str] = None,
    influencer_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Combines video evaluations for one influencer account and returns final report dictionary.
    """
    video_results = [complete_video_result_schema(v) for v in video_results]
    # Initialize default values
    res = {
        "influencer_id": influencer_id,
        "influencer_name": influencer_name,
        "platform": platform,
        "username": username,
        "profile_url": profile_url,
        "scrape_status": scrape_status,
        "scrape_error": scrape_error,
        "scrape_attempts": scrape_attempts,
        "processed_video_count": len(video_results),
        "latest_video_url": "",
        "local_video_path": "",
        "video_date": "",
        "video_duration_sec": 0.0,
        "evidence_source": "",
        "analysis_mode": analysis_mode,
        "video_evidence_available": False,
        "face_status": "UNCLEAR",
        "face_confidence": 0.0,
        "face_evidence_notes": "",
        "voice_status": "UNCLEAR",
        "voice_confidence": 0.0,
        "voice_evidence_notes": "",
        "audio_classification": "unclear",
        "speech_detected": False,
        "singing_music_detected": False,
        "background_music_detected": False,
        "foreground_speech_detected": False,
        "singer_or_external_voice_detected": False,
        "singing_ratio": 0.0,
        "vocal_music_ratio": 0.0,
        "music_ratio": 0.0,
        "speech_ratio": 0.0,
        "spoken_speech_confidence": 0.0,
        "speaker_match_status": "NO_REFERENCE",
        "lip_sync_status": "UNCLEAR",
        "active_speaker_status": "UNCLEAR",
        "selected_video_id": "",
        "selected_video_path": "",
        "selected_video_reason": "",
        "selected_frames_with_face": 0,
        "selected_face_ratio": 0.0,
        "selected_lip_sync_score": -1.0,
        "selected_speech_ratio": 0.0,
        "selected_mean_speech": 0.0,
        "final_classification": "MANUAL_REVIEW",
        "priority": "HIGH",
        "review_needed": "yes",
        "review_reason": "",
        "media_source_priority": "platform_pcloud_first",
        "media_source_used": None,
        "scraping_used_as_fallback": False,
        "platform_media_sources_found": 0,
        "pcloud_attempted": False,
        "pcloud_success": False,
        "ytdlp_available": True,
        "tiktok_url_resolved": False,
        "tiktok_resolution_method": None,
        "tiktok_resolution_error": None,
        "speech_chunks": 0,
        "total_chunks": 0,
        "vad_score": 0.0,
        "validated_face_frames": 0,
        "face_second_pass_frames_with_face": 0,
        "face_first_pass_frames_with_face": 0,
        "face_detection_contact_sheet_path": None,
        "face_first_pass_total_frames": 0,
        "face_second_pass_attempted": False,
        "face_second_pass_total_frames": 0,
        "face_validation_status": "RAW_ONLY",
        "tiktok_url_pattern_used": None,
        "tiktok_video_id_present": None,
        "tiktok_aweme_id_present": None,
        "tiktok_direct_url_present": None,
        "evidence_media_status": "NO_MEDIA",
        "evidence_face_status": "NO_FACE_CANDIDATES",
        "evidence_speech_status": "NO_SPEECH",
        "evidence_quality": "NO_EVIDENCE",
        "model_evidence_json": {}
    }

    # Construct input videos JSON for logging
    input_vids_compact = []
    for v in video_results:
        input_vids_compact.append({
            "video_url": v.get("video_url", ""),
            "local_path": v.get("local_path", ""),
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
            "error": v.get("error", "")
        })
    agg_input_log = f"ACCOUNT_AGGREGATION_INPUT account={username} videos={json.dumps(input_vids_compact)}"
    logger.info(agg_input_log)
    print(agg_input_log)

    # If simulation mode, fill with simulated metrics
    if analysis_mode == "simulation":
        res.update({
            "scrape_status": "SUCCESS",
            "scrape_error": "",
            "latest_video_url": f"https://www.{platform.lower()}.com/p/mock_evidence",
            "video_evidence_available": False,
            "face_status": "FACE_PRESENT",
            "face_confidence": 0.85,
            "face_evidence_notes": "Simulated face presence.",
            "voice_status": "LIKELY_OWN_VOICE",
            "voice_confidence": 0.80,
            "voice_evidence_notes": "Simulated own voice.",
            "audio_classification": "speech",
            "speech_detected": True,
            "singing_music_detected": False,
            "background_music_detected": False,
            "foreground_speech_detected": True,
            "singing_ratio": 0.0,
            "vocal_music_ratio": 0.0,
            "music_ratio": 0.0,
            "speech_ratio": 0.8,
            "spoken_speech_confidence": 0.8,
            "speaker_match_status": "NO_REFERENCE",
            "lip_sync_status": "SYNCED",
            "active_speaker_status": "INFLUENCER_SPEAKING",
            "final_classification": "MANUAL_REVIEW",
            "review_needed": "yes",
            "review_reason": "Simulated result; no video evidence analyzed.",
            "priority": "MEDIUM",
            "model_evidence_json": {"simulated": True}
        })
        res.update({
            "campaign_decision_focus": campaign_decision_focus,
            "final_score": 0.85,
            "decision_confidence": "HIGH",
            "policy_reason": "Simulated results; no campaign policy applied.",
            "audio_validation_status": "CLEAR_SPEECH",
            "scrape_failure_reason": ""
        })
        return res

    # If auth/session failed, go to manual review with a specific reason
    if scrape_status in ("AUTH_REQUIRED", "LOGIN_REQUIRED", "ANON_BLOCKED"):
        reason = "Instagram login/session required; videos were not analyzed."
        if scrape_status == "ANON_BLOCKED":
            reason = "Anonymous scraping was blocked or Instagram returned a login redirect; videos were not analyzed."
        res.update({
            "scrape_status": scrape_status,
            "scrape_error": scrape_error or reason,
            "final_classification": "MANUAL_REVIEW",
            "priority": "HIGH",
            "review_needed": "yes",
            "review_reason": reason,
            "processed_video_count": 0,
            "video_evidence_available": False,
            "model_evidence_json": {"error": scrape_error or reason}
        })
        return res

    # If scrape failed or no videos, go to manual review
    if scrape_status not in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING"):
        if scrape_status == "NO_PUBLIC_VIDEOS":
            review_reason = "No video URLs or media candidates found on public profile."
        elif scrape_status == "NO_VIDEOS":
            # Legacy status — treat same as NO_PUBLIC_VIDEOS
            review_reason = scrape_error or "No public videos found."
        elif scrape_status == "VIDEOS_FOUND_DOWNLOAD_FAILED":
            review_reason = scrape_error or "Videos found but all downloads failed."
        elif scrape_status == "VIDEOS_FOUND_AUDIO_MISSING":
            review_reason = scrape_error or "Videos found but audio missing from all downloads."
        else:
            review_reason = f"scrape issue / {scrape_status.lower().replace('_', ' ')}" + (f": {scrape_error}" if scrape_error else "")
        res.update({
            "final_classification": "MANUAL_REVIEW",
            "priority": "HIGH",
            "review_needed": "yes",
            "review_reason": review_reason,
            "model_evidence_json": {"error": scrape_error}
        })
        policy = get_campaign_policy(campaign_decision_focus)
        face_score = compute_face_score("UNCLEAR", {})
        voice_score = compute_voice_score("UNCLEAR", "UNKNOWN", {})
        scrape_score = compute_scrape_score(scrape_status)
        final_score = face_score * policy["face_weight"] + voice_score * policy["voice_weight"] + scrape_score * policy["scrape_weight"]
        res.update({
            "campaign_decision_focus": campaign_decision_focus,
            "final_score": round(final_score, 3),
            "decision_confidence": "LOW",
            "policy_reason": review_reason,
            "audio_validation_status": "UNKNOWN",
            "scrape_failure_reason": scrape_error or review_reason
        })
        return res

    def is_valid_video_result(v: dict) -> bool:
        if "error" in v and v["error"]:
            return False
        if v.get("total_frames", 0) <= 0:
            return False
        required_metrics = ["frames_with_face", "face_ratio", "lip_sync_score", "mean_speech", "speech_ratio"]
        for m in required_metrics:
            if m not in v or v[m] is None:
                return False
        if v.get("audio_status") in ("FAILED", "CORRUPTED"):
            return False
        return True

    # Filter out invalid or failed video downloads
    valid_video_results = [v for v in video_results if is_valid_video_result(v)]
    res["processed_video_count"] = len(valid_video_results)

    if not valid_video_results:
        # Distinguish: scraper returned SUCCESS (files exist) but all failed processing
        effective_scrape_status = "VIDEOS_FOUND_DOWNLOAD_FAILED" if len(video_results) > 0 else scrape_status
        res.update({
            "scrape_status": effective_scrape_status,
            "final_classification": "MANUAL_REVIEW",
            "priority": "HIGH",
            "review_needed": "yes",
            "review_reason": "Videos found but all failed processing or validation.",
            "model_evidence_json": {"videos_found": len(video_results), "valid_videos": 0},
            "selected_video_id": "",
            "selected_video_path": "",
            "selected_video_reason": "No valid videos found",
            "selected_frames_with_face": 0,
            "selected_face_ratio": 0.0,
            "selected_lip_sync_score": -1.0,
            "selected_speech_ratio": 0.0,
            "selected_mean_speech": 0.0
        })
        final_payload = {
            "face_status": "UNCLEAR",
            "voice_status": "UNCLEAR",
            "final_classification": "MANUAL_REVIEW",
            "priority": "HIGH",
            "review_needed": "yes",
            "review_reason": "No valid video evidence was successfully processed."
        }
        agg_output_log = f"ACCOUNT_AGGREGATION_OUTPUT account={username} final={json.dumps(final_payload)} selected_video_id= reason=No valid videos found"
        logger.info(agg_output_log)
        print(agg_output_log)
        policy = get_campaign_policy(campaign_decision_focus)
        face_score = compute_face_score("UNCLEAR", {})
        voice_score = compute_voice_score("UNCLEAR", "UNKNOWN", {})
        scrape_score = compute_scrape_score(effective_scrape_status)
        final_score = face_score * policy["face_weight"] + voice_score * policy["voice_weight"] + scrape_score * policy["scrape_weight"]
        res.update({
            "campaign_decision_focus": campaign_decision_focus,
            "final_score": round(final_score, 3),
            "decision_confidence": "LOW",
            "policy_reason": "No valid video evidence was successfully processed.",
            "audio_validation_status": "UNKNOWN",
            "scrape_failure_reason": scrape_error or "Videos found but all failed processing or validation."
        })
        return res

    # We have valid video results!
    res["video_evidence_available"] = True
    
    # Run each valid video through strict classifier
    try:
        from src.scoring.strict_classifier import run_strict_classifier_with_logging
    except ImportError:
        from scratch.strict_classifier import run_strict_classifier_with_logging
    video_decisions = []
    for idx, v in enumerate(valid_video_results, 1):
        vid_id = v.get("video_url") or v.get("local_path") or f"video_{idx}"
        vid_id = os.path.splitext(os.path.basename(vid_id))[0]
        dec = run_strict_classifier_with_logging(username, vid_id, v)
        video_decisions.append((v, dec))

    # ANY positive video logic
    positive_v_dec = None
    for v, dec in video_decisions:
        if dec["has_face"] and dec["speaking"]:
            positive_v_dec = (v, dec)
            break

    manual_review_v_dec = None
    if not positive_v_dec:
        for v, dec in video_decisions:
            if (dec.get("manager_decision") == "MANUAL_REVIEW"
                and dec.get("has_face")
                and v.get("speech_ratio", 0.0) >= 0.4):
                manual_review_v_dec = (v, dec)
                break

    accepted = False
    rejected = False
    
    if positive_v_dec:
        accepted = True
        selected_video, selected_dec = positive_v_dec
        selected_video_reason = f"Talking head confirmed: {selected_dec.get('reason', '')}"
        face_status = "FACE_PRESENT"
        voice_status = "OWN_VOICE" if selected_video.get("speaker_match_status") == "SAME_SPEAKER" else "LIKELY_OWN_VOICE"
        final_classification = "ACCEPTED"
        priority = "LOW"
        review_needed = "no"
        review_reason = "Confirmed influencer own voice."
    else:
        if manual_review_v_dec:
            selected_video, selected_dec = manual_review_v_dec
            face_status = "FACE_PRESENT"
        else:
            # Select best representative negative/neutral video: prioritize those with a face
            face_v_dec = None
            for v, dec in video_decisions:
                if dec["has_face"]:
                    face_v_dec = (v, dec)
                    break
            
            if face_v_dec:
                selected_video, selected_dec = face_v_dec
                face_status = "FACE_PRESENT"
            else:
                selected_video, selected_dec = video_decisions[0]
                face_status = "FACE_NOT_PRESENT"

        if manual_review_v_dec:
            voice_status = "SPEECH_NOT_VALIDATED"
            final_classification = "MANUAL_REVIEW"
            review_needed = "yes"
            priority = "MEDIUM"
            review_reason = (
                "Face present and speech detected (ratio={:.2f}) but lip-sync could not confirm "
                "speaking. Strict classifier recommends manual review."
            ).format(selected_video.get("speech_ratio", 0.0))
            selected_video_reason = f"Manual review: {selected_dec.get('reason', '')}"
        else:
            # Check if any video contains speech audio
            # Tiered: speech_ratio >= 0.5 (strong VAD) counts even with low mean_speech
            any_speech_audio = any(
                v.get("speech_detected", False) or 
                v.get("speech_ratio", 0.0) >= 0.5 or
                (v.get("mean_speech", 0.0) >= 0.05 and v.get("speech_ratio", 0.0) >= 0.2)
                for v, _ in video_decisions
            )
            
            if not any_speech_audio:
                rejected = True
                final_classification = "REJECTED"
                priority = "LOW"
                review_needed = "no"
                any_music = any(
                    v.get("audio_classification") in ("singing", "music_only")
                    for v, _ in video_decisions
                )
                if any_music:
                    # Part D: Do NOT say NOT_OWN_VOICE without speaker verification
                    voice_status = "MUSIC_ONLY"
                    review_reason = "No valid influencer speech detected. Audio is music, singing, or external voiceover only."
                    selected_video_reason = "No speech detected; dominated by music/singing."
                else:
                    voice_status = "NO_SPEECH"
                    review_reason = "No valid influencer speech detected."
                    selected_video_reason = "No speech detected (silent)."
            else:
                # Speech audio detected but not synced to face
 
                # Part C: Compute audio validation status for best audio evidence
                best_audio_status = "UNKNOWN"
                for v, dec in video_decisions:
                    avs = _compute_audio_validation_status(v, face_status)
                    if avs == "CLEAR_SPEECH":
                        best_audio_status = avs
                        break
                    elif avs in ("WEAK_SPEECH", "BACKGROUND_OR_EXTERNAL_SPEECH") and best_audio_status == "UNKNOWN":
                        best_audio_status = avs
 
                # Part D: Only use SAME_SPEAKER / DIFFERENT_SPEAKER from actual speaker verification
                has_speaker_verification = selected_video.get("speaker_match_status") in (
                    "SAME_SPEAKER", "DIFFERENT_SPEAKER"
                )
 
                if has_speaker_verification and selected_video.get("speaker_match_status") == "SAME_SPEAKER":
                    final_classification = "ACCEPTED"
                    voice_status = "OWN_VOICE"
                    priority = "LOW"
                    review_needed = "no"
                    review_reason = "Confirmed influencer own voice via speaker verification."
                    selected_video_reason = "Speaker verification confirmed influencer's own voice."
                elif has_speaker_verification and selected_video.get("speaker_match_status") == "DIFFERENT_SPEAKER":
                    final_classification = "REJECTED"
                    voice_status = "NOT_OWN_VOICE"
                    priority = "LOW"
                    review_needed = "no"
                    review_reason = "Confirmed voice is not influencer own voice via speaker verification."
                    selected_video_reason = "Speaker verification confirmed not influencer own voice."
                elif best_audio_status == "BACKGROUND_OR_EXTERNAL_SPEECH":
                    # Music/singing dominates even though speech was detected
                    final_classification = "REJECTED"
                    voice_status = "MUSIC_ONLY"
                    priority = "LOW"
                    review_needed = "no"
                    review_reason = "Music or external voiceover detected; no influencer talking evidence."
                    selected_video_reason = "Speech detected but dominated by music/singing/external audio."
                elif best_audio_status == "WEAK_SPEECH":
                    # Speech signal too weak to confirm
                    final_classification = "MANUAL_REVIEW"
                    voice_status = "WEAK_SPEECH"
                    review_needed = "yes"
                    if face_status == "FACE_PRESENT":
                        priority = "MEDIUM"
                        review_reason = "Face present but speech signal is weak; cannot confirm own voice."
                        selected_video_reason = "Face present but speech confidence too low."
                    else:
                        priority = "HIGH"
                        review_reason = "Weak speech detected but no validated face or speaker reference."
                        selected_video_reason = "Weak speech detected, no face visible."
                else:
                    # Clear or unknown speech, no speaker verification
                    final_classification = "MANUAL_REVIEW"
                    review_needed = "yes"
                    if face_status == "FACE_PRESENT":
                        priority = "MEDIUM"
                        review_reason = "Face present but no speaker verification to confirm own voice."
                        voice_status = "UNCLEAR"
                        selected_video_reason = "Face present and speech detected but no speaker verification."
                    else:
                        priority = "HIGH"
                        voice_status = "SPEECH_WITHOUT_VALID_FACE"
                        review_reason = "Speech detected but no validated face or speaker reference to confirm own voice."
                        selected_video_reason = "Speech detected but no face visible."

    # Part C: Store audio_validation_status for selected video
    audio_validation_status = _compute_audio_validation_status(selected_video, face_status)
    res["audio_validation_status"] = audio_validation_status

    # Populate selected evidence fields in res
    selected_path = selected_video.get("local_path") or selected_video.get("video_url") or ""
    selected_video_id = os.path.splitext(os.path.basename(selected_path))[0] if selected_path else ""
    
    res["selected_video_id"] = selected_video_id
    res["selected_video_path"] = selected_path
    res["selected_video_reason"] = selected_video_reason
    res["selected_frames_with_face"] = selected_video.get("frames_with_face", 0)
    res["selected_face_ratio"] = selected_video.get("face_ratio", 0.0)
    res["selected_lip_sync_score"] = selected_video.get("lip_sync_score", -1.0)
    res["selected_speech_ratio"] = selected_video.get("speech_ratio", 0.0)
    res["selected_mean_speech"] = selected_video.get("mean_speech", 0.0)

    res["speech_chunks"] = selected_video.get("speech_chunks", 0)
    res["total_chunks"] = selected_video.get("total_chunks", 0)
    res["vad_score"] = selected_video.get("mean_vad_ratio", selected_video.get("vad_score", 0.0))
    res["validated_face_frames"] = selected_video.get("validated_face_frames", 0)
    res["face_second_pass_frames_with_face"] = selected_video.get("face_second_pass_frames_with_face", 0)
    res["face_first_pass_frames_with_face"] = selected_video.get("face_first_pass_frames_with_face", 0)
    res["face_detection_contact_sheet_path"] = selected_video.get("face_detection_contact_sheet_path") or ""

    # Task 8 & 9 extra fields
    res["face_first_pass_total_frames"] = selected_video.get("face_first_pass_total_frames", 0)
    res["face_second_pass_attempted"] = selected_video.get("face_second_pass_attempted", False)
    res["face_second_pass_total_frames"] = selected_video.get("face_second_pass_total_frames", 0) or selected_video.get("total_frames", 0)
    res["face_validation_status"] = selected_video.get("face_validation_status", "RAW_ONLY")
    res["lip_sync_score"] = selected_video.get("lip_sync_score", 0.0)
    res["lip_sync_status"] = selected_video.get("lip_sync_status", "UNCLEAR")
    res["mediapipe_landmark_frames"] = selected_video.get("mediapipe_landmark_frames", 0)
    res["mediapipe_failure_reason"] = selected_video.get("mediapipe_failure_reason")

    # Task 11 extra fields
    res["tiktok_url_pattern_used"] = selected_video.get("tiktok_url_pattern_used")
    res["tiktok_video_id_present"] = selected_video.get("tiktok_video_id_present")
    res["tiktok_aweme_id_present"] = selected_video.get("tiktok_aweme_id_present")
    res["tiktok_direct_url_present"] = selected_video.get("tiktok_direct_url_present")
    res["tiktok_resolution_method"] = selected_video.get("tiktok_resolution_method")
    res["tiktok_resolution_error"] = selected_video.get("tiktok_resolution_error")
    res["ytdlp_available"] = selected_video.get("ytdlp_available", True)

    # General representative fields are copied ONLY from the selected video's evidence
    res["latest_video_url"] = selected_video.get("video_url", "")
    res["local_video_path"] = selected_video.get("local_path", "")
    res["video_date"] = selected_video.get("date", "")
    res["video_duration_sec"] = selected_video.get("duration_sec", 0.0)
    res["evidence_source"] = "downloaded_video"

    res["audio_classification"] = selected_video.get("audio_classification", "unclear")
    res["speech_detected"] = selected_video.get("speech_detected", False)
    res["singing_music_detected"] = selected_video.get("singing_music_detected", False)
    res["background_music_detected"] = selected_video.get("background_music_detected", False)
    res["foreground_speech_detected"] = selected_video.get("foreground_speech_detected", False)
    res["singer_or_external_voice_detected"] = selected_video.get("singer_or_external_voice_detected", False)
    res["speaker_match_status"] = selected_video.get("speaker_match_status", "NO_REFERENCE")
    res["lip_sync_status"] = selected_video.get("lip_sync_status", "UNCLEAR")
    res["active_speaker_status"] = selected_video.get("active_speaker_status", "UNCLEAR")
    res["singing_ratio"] = selected_video.get("singing_ratio", 0.0)
    res["vocal_music_ratio"] = selected_video.get("vocal_music_ratio", 0.0)
    res["music_ratio"] = selected_video.get("music_ratio", 0.0)
    res["speech_ratio"] = selected_video.get("speech_ratio", 0.0)
    res["spoken_speech_confidence"] = selected_video.get("spoken_speech_confidence", 0.0)

    res["face_status"] = face_status
    res["face_confidence"] = selected_video.get("face_ratio", 0.0)
    res["face_evidence_notes"] = f"Face presence ratio is {res['face_confidence']:.3f}. {selected_video_reason}"

    res["voice_status"] = voice_status
    if voice_status == "OWN_VOICE":
        res["voice_confidence"] = 0.9
    elif voice_status == "LIKELY_OWN_VOICE":
        res["voice_confidence"] = 0.8
    elif voice_status == "NOT_OWN_VOICE":
        res["voice_confidence"] = 0.85
    elif voice_status == "NO_SPEECH":
        res["voice_confidence"] = 0.9
    elif voice_status == "MUSIC_ONLY":
        res["voice_confidence"] = 0.85
    elif voice_status == "WEAK_SPEECH":
        res["voice_confidence"] = 0.4
    elif voice_status == "SPEECH_WITHOUT_VALID_FACE":
        res["voice_confidence"] = 0.5
    else:
        res["voice_confidence"] = 0.5
    res["voice_evidence_notes"] = selected_video_reason

    res["final_classification"] = final_classification
    res["priority"] = priority
    res["review_needed"] = review_needed
    res["review_reason"] = review_reason

    # Calculate Campaign Focus Score and decision confidence
    policy = get_campaign_policy(campaign_decision_focus)
    selected_metrics = {
        "validated_face_ratio": selected_video.get("validated_face_ratio", 0.0),
        "lip_sync_score": selected_video.get("lip_sync_score", -1.0)
    }
    face_score = compute_face_score(face_status, selected_metrics)
    voice_score = compute_voice_score(voice_status, audio_validation_status, selected_metrics)
    scrape_score = compute_scrape_score(scrape_status)
    
    final_score = face_score * policy["face_weight"] + voice_score * policy["voice_weight"] + scrape_score * policy["scrape_weight"]
    
    if final_score >= 0.75:
        decision_confidence = "HIGH"
    elif final_score >= 0.45:
        decision_confidence = "MEDIUM"
    else:
        decision_confidence = "LOW"

    policy_reason = ""
    # Apply focus overrides if not BALANCED
    focus_upper = campaign_decision_focus.upper()
    if focus_upper == "FACE_FIRST":
        if face_status == "FACE_PRESENT":
            if voice_status in ("OWN_VOICE", "LIKELY_OWN_VOICE"):
                final_classification = "ACCEPTED"
                policy_reason = "Face priority: validated face present and voice confirmed."
            else:
                final_classification = "MANUAL_REVIEW"
                policy_reason = "Face priority: face present but voice is weak, unclear, or music."
        else:
            if voice_status == "OWN_VOICE":
                final_classification = "ACCEPTED"
                policy_reason = "Face priority: face not present/unclear but verified own voice exists."
            elif face_status == "UNCLEAR":
                final_classification = "MANUAL_REVIEW"
                policy_reason = "Face priority: face presence is unclear."
            else:
                final_classification = "REJECTED"
                policy_reason = "Face priority: face not present and no verified own voice."
                
    elif focus_upper == "VOICE_FIRST":
        if voice_status in ("OWN_VOICE", "LIKELY_OWN_VOICE"):
            final_classification = "ACCEPTED"
            policy_reason = "Voice priority: confirmed own voice or likely own voice."
        elif audio_validation_status == "CLEAR_SPEECH" and face_status == "FACE_NOT_PRESENT":
            final_classification = "MANUAL_REVIEW"
            voice_status = "SPEECH_WITHOUT_VALID_FACE"
            policy_reason = "Voice priority: clear speech but no face present."
        elif voice_status == "SPEECH_WITHOUT_VALID_FACE":
            final_classification = "MANUAL_REVIEW"
            policy_reason = "Voice priority: speech detected without valid face."
        elif voice_status in ("MUSIC_ONLY", "NO_SPEECH") or audio_validation_status in ("MUSIC_ONLY", "SILENCE", "NO_AUDIO"):
            final_classification = "REJECTED"
            policy_reason = "Voice priority: no valid speech detected; music/singing or silence."
        else:
            final_classification = "MANUAL_REVIEW"
            policy_reason = "Voice priority: unclear speech signal."
            
    elif focus_upper == "STRICT_FACE_AND_VOICE":
        if face_status == "FACE_PRESENT" and voice_status in ("OWN_VOICE", "LIKELY_OWN_VOICE"):
            final_classification = "ACCEPTED"
            policy_reason = "Strict priority: both validated face and own voice confirmed."
        else:
            final_classification = "REJECTED"
            policy_reason = "Strict priority: criteria not met (requires both validated face and own voice)."
            
    elif focus_upper == "DISCOVERY_REVIEW":
        if final_score >= 0.75:
            final_classification = "ACCEPTED"
            policy_reason = f"Discovery priority: high final score ({final_score:.3f} >= 0.75)."
        elif final_score >= 0.35:
            final_classification = "MANUAL_REVIEW"
            policy_reason = f"Discovery priority: medium final score ({final_score:.3f} >= 0.35)."
        else:
            final_classification = "REJECTED"
            policy_reason = f"Discovery priority: low final score ({final_score:.3f} < 0.35)."
            
    else: # BALANCED mode
        policy_reason = f"Balanced priority: standard classification rules apply. Review reason: {review_reason}"

    # Overwrite output fields when focus is not BALANCED
    if focus_upper != "BALANCED":
        res["final_classification"] = final_classification
        res["review_reason"] = policy_reason
        if final_classification in ("ACCEPTED", "REJECTED"):
            res["priority"] = "LOW"
            res["review_needed"] = "no"
        else:
            res["priority"] = "MEDIUM" if face_status == "FACE_PRESENT" else "HIGH"
            res["review_needed"] = "yes"

    # Calculate Evidence Quality columns dynamically (Task 9)
    if valid_video_results:
        res["evidence_media_status"] = "DOWNLOADED"
        val_status = res.get("face_validation_status") or "RAW_ONLY"
        val_frames = res.get("validated_face_frames", 0)
        face_present_frames = res.get("face_first_pass_frames_with_face", 0) or res.get("face_second_pass_frames_with_face", 0) or res.get("selected_frames_with_face", 0)
        
        if val_status == "VALIDATED" or val_frames > 0:
            res["evidence_face_status"] = "VALIDATED_FACE"
        elif face_present_frames > 0:
            res["evidence_face_status"] = "FACE_CANDIDATES"
        else:
            res["evidence_face_status"] = "NO_FACE_CANDIDATES"
            
        has_speech = (res.get("speech_chunks", 0) > 0 or res.get("speech_detected", False) or res.get("foreground_speech_detected", False))
        if has_speech:
            res["evidence_speech_status"] = "SPEECH_DETECTED"
        else:
            res["evidence_speech_status"] = "NO_SPEECH"
            
        if res["evidence_face_status"] == "VALIDATED_FACE" and res["evidence_speech_status"] == "SPEECH_DETECTED":
            res["evidence_quality"] = "HIGH_QUALITY"
        elif (res["evidence_face_status"] in ("VALIDATED_FACE", "FACE_CANDIDATES") or res["evidence_speech_status"] == "SPEECH_DETECTED"):
            res["evidence_quality"] = "MEDIUM_QUALITY"
        else:
            res["evidence_quality"] = "LOW_QUALITY"
    else:
        res["evidence_media_status"] = "NO_MEDIA"
        res["evidence_face_status"] = "NO_FACE_CANDIDATES"
        res["evidence_speech_status"] = "NO_SPEECH"
        res["evidence_quality"] = "NO_EVIDENCE"

    res["campaign_decision_focus"] = campaign_decision_focus
    res["final_score"] = round(final_score, 3)
    res["decision_confidence"] = decision_confidence
    res["policy_reason"] = policy_reason
    res["scrape_failure_reason"] = scrape_error if scrape_status not in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING") else ""

    # Format exactly: ACCOUNT_AGGREGATION_OUTPUT account=<username> final=<json> selected_video_id=<video_id> reason=<reason>
    final_payload = {
        "face_status": res["face_status"],
        "voice_status": res["voice_status"],
        "final_classification": res["final_classification"],
        "priority": res["priority"],
        "review_needed": res["review_needed"],
        "review_reason": res["review_reason"]
    }
    agg_output_log = f"ACCOUNT_AGGREGATION_OUTPUT account={username} final={json.dumps(final_payload)} selected_video_id={selected_video_id} reason={selected_video_reason}"
    logger.info(agg_output_log)
    print(agg_output_log)

    res["model_evidence_json"] = {
        "video_count": len(valid_video_results),
        "video_evidence": [
            {
                "url": v.get("video_url"),
                "face_status": v.get("face_status"),
                "voice_status": v.get("voice_status"),
                "audio_classification": v.get("audio_classification"),
                "lip_sync_score": v.get("lip_sync_score"),
                "face_detector_has_face": v.get("face_detector_has_face"),
                "face_detector_ratio": v.get("face_detector_ratio"),
                "face_landmarks_available": v.get("face_landmarks_available"),
                "face_landmark_frame_count": v.get("face_landmark_frame_count"),
                "lip_sync_status": v.get("lip_sync_status"),
                "speech_pann_thresh": v.get("speech_pann_thresh"),
                "music_pann_thresh": v.get("music_pann_thresh"),
                "audio_status": v.get("audio_status"),
                "evidence": v.get("evidence"),
                "landmark_crop_attempted": v.get("landmark_crop_attempted"),
                "landmark_crop_success_frames": v.get("landmark_crop_success_frames"),
                "landmark_full_frame_fallback_frames": v.get("landmark_full_frame_fallback_frames"),
                "landmark_failed_frames": v.get("landmark_failed_frames"),
                "landmark_frames": v.get("landmark_frames"),
                "landmark_required_frames": v.get("landmark_required_frames")
            }
            for v in valid_video_results
        ]
    }
    return res



def default_classification_result(
    platform: str,
    username: str,
    profile_url: str,
    scrape_status: str = "PIPELINE_ERROR",
    scrape_error: str = "",
    analysis_mode: str = "live_scraping",
    campaign_decision_focus: str = "BALANCED",
    influencer_id: Optional[str] = None,
    influencer_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates a safe fallback result row for an account when the pipeline crashes.
    Guarantees all required output columns are present with safe default values.
    """
    return {
        "influencer_id": influencer_id,
        "influencer_name": influencer_name,
        "campaign_decision_focus": campaign_decision_focus,
        "final_score": 0.0,
        "decision_confidence": "LOW",
        "policy_reason": scrape_error or "Pipeline error.",
        "audio_validation_status": "UNKNOWN",
        "scrape_failure_reason": scrape_error or "",
        "platform": platform,
        "username": username,
        "profile_url": profile_url,
        "scrape_status": scrape_status,
        "scrape_error": scrape_error,
        "scrape_attempts": 1,
        "processed_video_count": 0,
        "latest_video_url": "",
        "local_video_path": "",
        "video_date": "",
        "video_duration_sec": 0.0,
        "evidence_source": "",
        "analysis_mode": analysis_mode,
        "video_evidence_available": False,
        "ytdlp_available": True,
        "tiktok_url_resolved": False,
        "tiktok_resolution_method": None,
        "tiktok_resolution_error": None,
        "speech_chunks": 0,
        "total_chunks": 0,
        "vad_score": 0.0,
        "validated_face_frames": 0,
        "face_second_pass_frames_with_face": 0,
        "face_first_pass_frames_with_face": 0,
        "face_detection_contact_sheet_path": None,
        "face_first_pass_total_frames": 0,
        "face_second_pass_attempted": False,
        "face_second_pass_total_frames": 0,
        "face_validation_status": "RAW_ONLY",
        "tiktok_url_pattern_used": None,
        "tiktok_video_id_present": None,
        "tiktok_aweme_id_present": None,
        "tiktok_direct_url_present": None,
        "evidence_media_status": "NO_MEDIA",
        "evidence_face_status": "NO_FACE_CANDIDATES",
        "evidence_speech_status": "NO_SPEECH",
        "evidence_quality": "NO_EVIDENCE",
        "face_status": "UNCLEAR",
        "face_confidence": 0.0,
        "face_evidence_notes": "",
        "voice_status": "UNCLEAR",
        "voice_confidence": 0.0,
        "voice_evidence_notes": "",
        "audio_classification": "unclear",
        "speech_detected": False,
        "singing_music_detected": False,
        "background_music_detected": False,
        "foreground_speech_detected": False,
        "singer_or_external_voice_detected": False,
        "singing_ratio": 0.0,
        "vocal_music_ratio": 0.0,
        "music_ratio": 0.0,
        "speech_ratio": 0.0,
        "spoken_speech_confidence": 0.0,
        "speaker_match_status": "NO_REFERENCE",
        "lip_sync_status": "UNCLEAR",
        "active_speaker_status": "UNCLEAR",
        "selected_video_id": "",
        "selected_video_path": "",
        "selected_video_reason": "",
        "selected_frames_with_face": 0,
        "selected_face_ratio": 0.0,
        "selected_lip_sync_score": -1.0,
        "selected_speech_ratio": 0.0,
        "selected_mean_speech": 0.0,
        "final_classification": "MANUAL_REVIEW",
        "priority": "HIGH",
        "review_needed": "yes",
        "review_reason": f"Pipeline error: {scrape_error}" if scrape_error else "Pipeline error during processing.",
        "platform_media_discovery_attempted": False,
        "platform_top_reels_count": 0,
        "platform_top_reel_shortcode_candidates_found": 0,
        "platform_top_reel_downloadable_media_found": 0,
        "platform_top_reel_pcloud_eligible_found": 0,
        "top_posts_ignored_count": 0,
        "all_ignored_count": 0,
        "platform_media_endpoint_used": None,
        "platform_media_raw_keys": [],
        "pcloud_attempted": False,
        "pcloud_success": False,
        "pcloud_error": None,
        "media_source_priority": "platform_top_reels_first",
        "media_source_used": "none",
        "scraping_used_as_fallback": False,
        "fallback_reason": None,
        "platform_top_reel_url_resolution_attempted": False,
        "platform_top_reel_url_resolution_success": False,
        "media_source_endpoint_type": "none",
        "model_evidence_json": {"error": scrape_error or "pipeline_crash"}
    }


def _build_video_classification_dict(res: Dict[str, Any]) -> Dict[str, Any]:
    audio_vf = res.get("raw_results", {}).get("audio")
    has_face = res.get("has_face", False)
    speaking = res.get("speaking", False)
    category = res.get("category", 5)
    
    return {
        "face_status": res.get("face_status", "UNCLEAR"),
        "face_confidence": res.get("face_confidence", 0.0),
        "voice_status": res.get("voice_status", "UNCLEAR"),
        "voice_confidence": res.get("voice_confidence", 0.5),
        "voice_notes": res.get("reason", ""),
        "audio_classification": res.get("audio_classification", "unclear"),
        "speech_detected": speaking or (audio_vf.speech_ratio >= 0.2 if audio_vf else False),
        "singing_music_detected": (audio_vf.music_ratio >= 0.25 or getattr(audio_vf, "singing_ratio", 0.0) >= 0.25 if audio_vf else False),
        "background_music_detected": (audio_vf.music_ratio >= 0.15 if audio_vf else False),
        "foreground_speech_detected": speaking,
        "singer_or_external_voice_detected": (getattr(audio_vf, "singing_ratio", 0.0) >= 0.25 if audio_vf else False),
        "singing_ratio": getattr(audio_vf, "singing_ratio", 0.0) if audio_vf else 0.0,
        "vocal_music_ratio": getattr(audio_vf, "vocal_music_ratio", 0.0) if audio_vf else 0.0,
        "music_ratio": getattr(audio_vf, "music_ratio", 0.0) if audio_vf else 0.0,
        "speech_ratio": getattr(audio_vf, "speech_ratio", 0.0) if audio_vf else 0.0,
        "spoken_speech_confidence": res.get("voice_confidence", 0.5),
        "speaker_match_status": "NO_REFERENCE",
        "lip_sync_status": "SYNCED" if category == 1 else ("NO_FACE" if not has_face else "UNCLEAR"),
        "active_speaker_status": "INFLUENCER_SPEAKING" if category == 1 else "UNCLEAR",
        "speech_chunks": getattr(audio_vf, "speech_chunks", 0) if audio_vf else 0,
        "total_chunks": getattr(audio_vf, "total_chunks", 0) if audio_vf else 0,
        "mean_vad_ratio": getattr(audio_vf, "mean_vad_ratio", 0.0) if audio_vf else 0.0,
        "vad_score": getattr(audio_vf, "mean_vad_ratio", 0.0) if audio_vf else 0.0,
    }


def complete_video_result_schema(partial: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures a video-level result dict has all required keys with safe defaults.
    Used to sanitize results from classify_video_voice_and_face before aggregation.
    """
    defaults = {
        "video_url": "",
        "local_path": "",
        "date": "",
        "duration_sec": 0.0,
        "face_status": "UNCLEAR",
        "face_confidence": 0.0,
        "voice_status": "UNCLEAR",
        "voice_confidence": 0.5,
        "voice_notes": "",
        "audio_classification": "unclear",
        "speech_detected": False,
        "singing_music_detected": False,
        "background_music_detected": False,
        "foreground_speech_detected": False,
        "singer_or_external_voice_detected": False,
        "singing_ratio": 0.0,
        "vocal_music_ratio": 0.0,
        "music_ratio": 0.0,
        "speech_ratio": 0.0,
        "spoken_speech_confidence": 0.0,
        "speaker_match_status": "NO_REFERENCE",
        "lip_sync_status": "UNCLEAR",
        "active_speaker_status": "UNCLEAR",
        "lip_sync_score": 0.0,
        "face_detector_has_face": False,
        "face_detector_ratio": 0.0,
        "face_landmarks_available": False,
        "face_landmark_frame_count": 0,
        "speech_pann_thresh": 0.02,
        "music_pann_thresh": 0.25,
        "audio_status": "AUDIO_OK",
        "evidence": "",
        "landmark_crop_attempted": False,
        "landmark_crop_success_frames": 0,
        "landmark_full_frame_fallback_frames": 0,
        "landmark_failed_frames": 0,
        "landmark_frames": 0,
        "landmark_required_frames": 0,
        "frames_with_face": 0,
        "total_frames": 60,
        "face_ratio": 0.0,
        "multiple_faces_inconsistent": False,
        "has_audio": True,
        "is_static_face": False,
        "mean_speech": 0.0,
        "video_duration_sec": 0.0,
        "yolo_frames_with_face": 0,
        "yolo_face_ratio": 0.0,
        "landmark_valid_frames": 0,
        "validated_face_frames": 0,
        "validated_face_ratio": 0.0,
        "face_validation_status": "RAW_ONLY",
        "speech_chunks": 0,
        "total_chunks": 0,
        "mean_vad_ratio": 0.0,
        "vad_score": 0.0,
        "face_first_pass_frames_with_face": 0,
        "face_first_pass_total_frames": 60,
        "face_second_pass_attempted": False,
        "face_second_pass_frames_with_face": 0,
        "face_second_pass_regions_used": [],
        "face_second_pass_success": False,
        "face_detection_contact_sheet_path": "",
        "first_pass_face_ratio": 0.0,
        "second_pass_face_ratio": 0.0,
        "face_second_pass_total_frames": 0,
        "tiktok_url_pattern_used": None,
        "tiktok_video_id_present": None,
        "tiktok_aweme_id_present": None,
        "tiktok_direct_url_present": None,
        "tiktok_resolution_method": None,
        "tiktok_resolution_error": None
    }
    merged = dict(defaults)
    merged.update(partial)
    return merged


def _update_stats_from_result(stats: Dict[str, int], rep: Dict[str, Any]):
    """Updates stats counters from a single account result. Centralised to avoid duplication."""
    stats["processed_count"] += 1
    scrape_status = rep.get("scrape_status", "")
    if scrape_status == "SKIPPED_ALREADY_CLASSIFIED":
        stats["skipped_already_classified_count"] = stats.get("skipped_already_classified_count", 0) + 1
        return
        
    if scrape_status not in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING"):
        stats["failed_scraping_count"] += 1
        stats["scraper_failure_count"] = stats.get("scraper_failure_count", 0) + 1
    if scrape_status == "VIDEOS_FOUND_AUDIO_MISSING":
        stats["audio_missing_count"] = stats.get("audio_missing_count", 0) + 1
        
    if rep.get("face_status") == "FACE_PRESENT":
        stats["face_present_count"] += 1
    elif rep.get("face_status") == "FACE_NOT_PRESENT":
        stats["face_not_present_count"] += 1
    if rep.get("voice_status") == "OWN_VOICE":
        stats["own_voice_count"] += 1
    elif rep.get("voice_status") == "NOT_OWN_VOICE":
        stats["not_own_voice_count"] += 1
        
    if rep.get("final_classification") == "ACCEPTED":
        stats["accepted_count"] += 1
    elif rep.get("final_classification") == "REJECTED":
        stats["rejected_count"] += 1
    else:
        stats["manual_review_count"] += 1


def _update_progress_from_results(
    progress: Dict[str, Any],
    results: List[Dict[str, Any]],
    stats: Dict[str, int],
    influencers: List,
    idx: int,
    batch_size: int,
    t_start: float,
    start_index: int
):
    """Updates progress dict from current results. Centralised to avoid duplication."""
    progress["processed_accounts"] = len(results)
    progress["completed_accounts"] = stats["accepted_count"] + stats["rejected_count"]
    progress["failed_accounts"] = stats["failed_scraping_count"]
    progress["pending_accounts"] = len(influencers) - len(results)
    progress["last_processed_index"] = idx
    progress["current_batch_number"] = (len(results) // batch_size) + 1

    # Publish all classification counters so the API/dashboard can read them directly
    progress["accepted_count"] = stats.get("accepted_count", 0)
    progress["rejected_count"] = stats.get("rejected_count", 0)
    progress["manual_review_count"] = stats.get("manual_review_count", 0)
    progress["own_voice_count"] = stats.get("own_voice_count", 0)
    progress["not_own_voice_count"] = stats.get("not_own_voice_count", 0)
    progress["face_present_count"] = stats.get("face_present_count", 0)
    progress["face_not_present_count"] = stats.get("face_not_present_count", 0)
    progress["failed_scraping_count"] = stats.get("failed_scraping_count", 0)
    progress["skipped_already_classified_count"] = stats.get("skipped_already_classified_count", 0)

    # Estimate ETA
    elapsed = time.time() - t_start
    rate = len(results) - start_index
    if rate > 0:
        avg_time = elapsed / rate
        progress["estimated_remaining_time"] = int(avg_time * progress["pending_accounts"])


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoint and Resume Helpers
# ──────────────────────────────────────────────────────────────────────────────

from src.shared.runtime_paths import get_classification_runs_dir

def get_run_dir(run_id: str) -> str:
    from pathlib import Path
    from src.shared.runtime_paths import get_classification_runs_dir, get_output_dir
    dir1 = Path(get_classification_runs_dir()) / run_id
    dir2 = Path(get_output_dir()) / "influencer_dry_runs" / run_id
    if not (dir1 / "partial_results.jsonl").exists() and (dir2 / "partial_results.jsonl").exists():
        return str(dir2)
    return str(dir1)

def load_checkpoint(run_id: str, retry_auth_failed: bool = True) -> set:
    """
    Checks standard classification runs directory and Platform dry-runs directory
    for a partial_results.jsonl file. Parses the file line by line to build
    and return a set of completed completion keys (influencer_id, id, and normalized username).
    """
    from pathlib import Path
    from src.shared.runtime_paths import get_classification_runs_dir, get_output_dir
    from src.shared.safe_logger import sanitize
    import json

    path1 = Path(get_classification_runs_dir()) / run_id / "partial_results.jsonl"
    path2 = Path(get_output_dir()) / "influencer_dry_runs" / run_id / "partial_results.jsonl"
    
    selected_path = None
    if path1.exists():
        selected_path = path1
    elif path2.exists():
        selected_path = path2
        
    if not selected_path:
        return set()
        
    completed_keys = set()
    try:
        with open(selected_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                
                status = record.get("status")
                scrape_status = record.get("scrape_status")
                if status in ("PIPELINE_ERROR", "SKIPPED") or scrape_status in ("PIPELINE_ERROR", "SKIPPED"):
                    continue
                    
                if retry_auth_failed and scrape_status in ("AUTH_REQUIRED", "LOGIN_REQUIRED", "ANON_BLOCKED"):
                    continue
                
                inf_id = record.get("influencer_id")
                if inf_id is not None:
                    completed_keys.add(inf_id)
                    completed_keys.add(str(inf_id))
                
                rec_id = record.get("id")
                if rec_id is not None:
                    completed_keys.add(rec_id)
                    completed_keys.add(str(rec_id))
                
                username = record.get("username")
                if username is not None:
                    completed_keys.add(str(username).strip().lower())
    except Exception as e:
        try:
            logger.warning(f"Error reading checkpoint file: {sanitize(str(e))}")
        except Exception:
            pass
            
    return completed_keys

def load_run_progress(run_id: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Loads existing progress and completed rows for resume."""
    run_dir = get_run_dir(run_id)
    progress_file = os.path.join(run_dir, "progress.json")
    partial_file = os.path.join(run_dir, "partial_results.jsonl")
    
    progress = {}
    completed_rows = []
    
    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as f:
            progress = json.load(f)
            
    if os.path.exists(partial_file):
        with open(partial_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        completed_rows.append(json.loads(line))
                    except Exception:
                        pass
    return progress, completed_rows

def deep_sanitize_pcloud_codes(obj: Any) -> Any:
    """Recursively removes _pcloud_code and redacts raw pcloud codes/links."""
    if isinstance(obj, dict):
        scrubbed = {}
        for k, v in obj.items():
            k_str = str(k)
            k_lower = k_str.lower()
            if k_str == "_pcloud_code":
                continue  # completely remove internal key
            if "pcloud" in k_lower and ("code" in k_lower or "link" in k_lower):
                scrubbed[k] = None
            elif k_lower in ("code", "pcloud_code", "pcloudcode"):
                scrubbed[k] = None
            else:
                scrubbed[k] = deep_sanitize_pcloud_codes(v)
        return scrubbed
    elif isinstance(obj, list):
        return [deep_sanitize_pcloud_codes(item) for item in obj]
    else:
        return obj

def save_run_progress(
    run_id: str,
    progress: Optional[Dict[str, Any]],
    results: Optional[List[Dict[str, Any]]],
    stats: Optional[Dict[str, Any]] = None
) -> None:
    """Saves progress metadata and partial results to disk atomically and updates in-memory globals."""
    if progress is None:
        progress = {}
    if results is None:
        results = []
    if stats is None:
        stats = {}

    progress["stats"] = stats

    # Sanitize before storing in memory globals
    sanitized_progress = deep_sanitize_pcloud_codes(progress)
    sanitized_results = deep_sanitize_pcloud_codes(results)

    CLASSIFICATION_PROGRESS[run_id] = sanitized_progress
    CLASSIFICATION_RESULTS[run_id] = sanitized_results

    run_dir = get_run_dir(run_id)
    os.makedirs(run_dir, exist_ok=True)

    progress_file = os.path.join(run_dir, "progress.json")
    partial_file = os.path.join(run_dir, "partial_results.jsonl")

    try:
        tmp_progress = progress_file + ".tmp"
        with open(tmp_progress, "w", encoding="utf-8") as f:
            json.dump(sanitized_progress, f, indent=2)
        os.replace(tmp_progress, progress_file)
    except Exception as exc:
        logger.error("Failed to save progress metadata atomically: %s", exc)

    try:
        existing_lines_count = 0
        if os.path.exists(partial_file):
            try:
                with open(partial_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            existing_lines_count += 1
            except Exception:
                pass
        
        if existing_lines_count < len(sanitized_results):
            with open(partial_file, "a", encoding="utf-8") as f:
                for r in sanitized_results[existing_lines_count:]:
                    f.write(json.dumps(r) + "\n")
    except Exception as exc:
        logger.error("Failed to save partial results via append: %s", exc)

def build_recent_classifications_cache(recency_days: int) -> Tuple[set, dict]:
    """
    Returns (cache_keys_set, skip_reasons_dict).
    Cache keys can be:
      - f"id:{influencer_id}"
      - f"platform:{platform.lower()}:username:{username.lower()}"
    skip_reasons_dict maps cache key -> skip_candidate_source
    """
    import datetime
    import json
    
    cache = set()
    skip_reasons = {}
    today = datetime.date.today()
    cutoff_date = today - datetime.timedelta(days=recency_days)
    
    from src.shared.runtime_paths import get_output_dir, get_classification_runs_dir
    
    # Paths to look in
    paths_to_check = []
    
    dry_runs_dir = os.path.join(get_output_dir(), "influencer_dry_runs")
    if os.path.exists(dry_runs_dir):
        for run_id in os.listdir(dry_runs_dir):
            paths_to_check.append(os.path.join(dry_runs_dir, run_id))
            
    runs_dir = get_classification_runs_dir()
    if os.path.exists(runs_dir):
        for run_id in os.listdir(runs_dir):
            paths_to_check.append(os.path.join(runs_dir, run_id))
            
    for run_dir in paths_to_check:
        if not os.path.isdir(run_dir):
            continue
            
        progress_path = os.path.join(run_dir, "progress.json")
        partial_path = os.path.join(run_dir, "partial_results.jsonl")
        
        # 1. Date Check: Use started_at timestamp when available
        started_at_date = None
        if os.path.exists(progress_path):
            try:
                with open(progress_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    started_at = meta.get("started_at")
                    if started_at:
                        started_at_date = datetime.date.fromisoformat(started_at[:10])
            except Exception:
                pass
                
        # Fallback to mtime only if no started_at exists
        if not started_at_date and os.path.exists(partial_path):
            try:
                mtime = os.path.getmtime(partial_path)
                started_at_date = datetime.date.fromtimestamp(mtime)
            except Exception:
                pass
                
        # If run is older than recency window, skip it entirely
        if not started_at_date or started_at_date < cutoff_date:
            continue
            
        # 2. Check if this was a real run, not just a simulation/smoke test
        is_real_run = False
        run_mode = "unknown"
        if os.path.exists(progress_path):
            try:
                with open(progress_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    run_mode = meta.get("mode") or meta.get("progress", {}).get("mode", "unknown")
                    is_sim = (run_mode == "simulation" or meta.get("is_simulated") is True)
                    evidence_analyzed = meta.get("evidence_analyzed", False) or meta.get("stats", {}).get("videos_processed", 0) > 0
                    videos_processed = meta.get("stats", {}).get("videos_processed", 0) or meta.get("videos_processed", 0)
                    
                    if not is_sim or evidence_analyzed or (videos_processed > 0):
                        is_real_run = True
            except Exception:
                pass
                
        # Determine skip candidate source label
        if not is_real_run:
            if run_mode == "simulation":
                source_label = "simulation_ignored"
            else:
                source_label = "unknown_ignored"
        else:
            source_label = "real_run"
            
        # Parse partial_results.jsonl if it's a real run
        if is_real_run and os.path.exists(partial_path):
            try:
                with open(partial_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            item = json.loads(line)
                            ss = item.get("scrape_status", "")
                            if ss in ("SKIPPED_ALREADY_CLASSIFIED", "SIMULATED"):
                                continue
                                
                            inf_id = item.get("influencer_id")
                            plat = item.get("platform")
                            uname = item.get("username")
                            
                            if inf_id:
                                key = f"id:{inf_id}"
                                cache.add(key)
                                skip_reasons[key] = source_label
                            if plat and uname:
                                key = f"platform:{plat.lower()}:username:{uname.lower()}"
                                cache.add(key)
                                skip_reasons[key] = source_label
            except Exception:
                pass
                
    return cache, skip_reasons

async def process_classification_task_async(
    run_id: str,
    influencers: List[InfluencerRow],
    videos_per_user: int = 3,
    mode: str = "live_scraping",
    scrape_delay_seconds: float = 2.0,
    batch_cooldown_seconds: float = 30.0,
    max_retries_per_account: int = 2,
    retry_backoff_seconds: float = 10.0,
    batch_size: int = 50,
    local_video_folder: Optional[str] = None,
    resume_run_id: Optional[str] = None,
    retry_auth_failed: bool = True,
    auth_mode: str = "anonymous",
    campaign_decision_focus: str = "BALANCED",
    enable_early_exit: bool = True,
    skip_already_classified: bool = True,
    classification_recency_days: int = 90,
):
    """
    Main background worker for executing the classification task.
    """
    logger.info("Starting run_id=%s with total %d rows in mode=%s focus=%s", run_id, len(influencers), mode, campaign_decision_focus)
    
    global ACTIVE_RUN_ID
    ACTIVE_RUN_ID = run_id

    # 6. Integrate resume logic near the start of process_classification_task_async
    target_resume_id = resume_run_id or run_id
    already_done = load_checkpoint(target_resume_id, retry_auth_failed=retry_auth_failed)
    original_influencers = influencers
    
    rows_to_process = []
    for inf in influencers:
        inf_id = inf.get("influencer_id")
        rec_id = inf.get("id")
        username = inf.get("username")
        norm_username = username.strip().lower() if username else None
        
        if (inf_id is not None and (inf_id in already_done or str(inf_id) in already_done)) or \
           (rec_id is not None and (rec_id in already_done or str(rec_id) in already_done)) or \
           (norm_username is not None and norm_username in already_done):
            continue
        rows_to_process.append(inf)
        
    influencers = rows_to_process
    
    logger.info("Resuming: %d done, %d remaining.", len(original_influencers) - len(influencers), len(influencers))
    
    # Register run immediately to prevent 404 polling errors
    CLASSIFICATION_PROGRESS[run_id] = {
        "run_id": run_id,
        "status": "RUNNING",
        "processed_count": 0,
        "total_count": len(original_influencers),
        "message": "Classification run initialized",
        "campaign_decision_focus": campaign_decision_focus,
        "skip_already_classified": skip_already_classified,
        "classification_recency_days": classification_recency_days,
    }
    CLASSIFICATION_RESULTS[run_id] = []
    progress = CLASSIFICATION_PROGRESS[run_id]
    
    recent_cache = set()
    recent_cache_reasons = {}
    if skip_already_classified:
        logger.info("Building skip cache for already classified influencers (recency=%d days)...", classification_recency_days)
        try:
            recent_cache, recent_cache_reasons = build_recent_classifications_cache(classification_recency_days)
            logger.info("Skip cache built: %d matching keys cached.", len(recent_cache))
        except Exception as cache_exc:
            logger.exception("Failed to build skip cache: %s", cache_exc)
            
    stats = {}
    save_run_progress(run_id, progress, [], stats)

    # 1. Handle resume
    completed_keys = set()
    results = []
    start_index = 0
    rate_limit_count = 0
    retry_count = 0
    
    # New auth failure tracking variables
    consecutive_auth_failures = 0
    auth_failures_window = []
    
    prev_progress, prev_results = load_run_progress(target_resume_id)
    if prev_results:
        logger.info("Resuming from target_resume_id=%s", target_resume_id)
        for r in prev_results:
            key = f"{r['platform']}:{r['username']}"
            
            # Status filtering: PIPELINE_ERROR or SKIPPED must NOT be added to completed results
            status = r.get("status")
            scrape_status = r.get("scrape_status")
            if status in ("PIPELINE_ERROR", "SKIPPED") or scrape_status in ("PIPELINE_ERROR", "SKIPPED"):
                continue
                
            is_auth_fail = scrape_status in ("AUTH_REQUIRED", "LOGIN_REQUIRED", "ANON_BLOCKED")
            if is_auth_fail and retry_auth_failed:
                logger.info("Will retry auth-failed account: %s", key)
            else:
                if key not in completed_keys:
                    completed_keys.add(key)
                    results.append(r)
        
        # Sync progress metrics
        start_index = len(results)
        rate_limit_count = prev_progress.get("rate_limit_count", 0)
        retry_count = prev_progress.get("retry_count", 0)
        logger.info("Loaded %d completed rows from resume target", len(results))
        
        # Reconstruct auth failures window & consecutive auth failures
        consecutive_auth_failures = prev_progress.get("consecutive_auth_failures", 0)
        for r in results[-10:]:
            if r.get("scrape_status") in ("AUTH_REQUIRED", "LOGIN_REQUIRED", "ANON_BLOCKED"):
                auth_failures_window.append(1)
            else:
                auth_failures_window.append(0)
 
    # Initialize stats counters
    stats = {
        "instagram_count": len([i for i in original_influencers if i["platform"] == "Instagram"]),
        "tiktok_count": len([i for i in original_influencers if i["platform"] == "TikTok"]),
        "total_count": len(original_influencers),
        "processed_count": len(results),
        "failed_scraping_count": len([r for r in results if r.get("scrape_status") not in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING", "SKIPPED_ALREADY_CLASSIFIED")]),
        "face_present_count": len([r for r in results if r.get("face_status") == "FACE_PRESENT"]),
        "face_not_present_count": len([r for r in results if r.get("face_status") == "FACE_NOT_PRESENT"]),
        "own_voice_count": len([r for r in results if r.get("voice_status") == "OWN_VOICE"]),
        "not_own_voice_count": len([r for r in results if r.get("voice_status") == "NOT_OWN_VOICE"]),
        "manual_review_count": len([r for r in results if r.get("final_classification") == "MANUAL_REVIEW"]),
        "accepted_count": len([r for r in results if r.get("final_classification") == "ACCEPTED"]),
        "rejected_count": len([r for r in results if r.get("final_classification") == "REJECTED"]),
        "skipped_already_classified_count": len([r for r in results if r.get("scrape_status") == "SKIPPED_ALREADY_CLASSIFIED"]),
        # New counters
        "videos_processed": 0,
        "videos_skipped_due_to_early_exit": 0,
        "scraper_failure_count": 0,
        "audio_missing_count": 0,
    }

    # Resolve effective_auth_mode
    from src.scraper.mcp_scraper import CHROME_USER_DATA
    resolved_auth_mode = auth_mode.strip().lower()
    if resolved_auth_mode == "auto":
        if CHROME_USER_DATA and os.path.isdir(CHROME_USER_DATA):
            effective_auth_mode = "session"
        else:
            effective_auth_mode = "anonymous"
    elif resolved_auth_mode == "session":
        effective_auth_mode = "session"
    else:
        effective_auth_mode = "anonymous"

    # Reconstruct count of auth issues from resume
    resume_login_required = len([r for r in results if r.get("scrape_status") == "LOGIN_REQUIRED"])
    resume_auth_required = len([r for r in results if r.get("scrape_status") == "AUTH_REQUIRED"])
    resume_anon_blocked = len([r for r in results if r.get("scrape_status") == "ANON_BLOCKED"])
    resume_success_with_auth_warning = len([r for r in results if r.get("scrape_status") == "SUCCESS_WITH_AUTH_WARNING"])

    resume_scraper_health = prev_progress.get("scraper_health_status", "healthy") if resume_run_id else "healthy"
    resume_anon_blocked_streak = prev_progress.get("anon_blocked_streak", 0) if resume_run_id else 0
    resume_zero_video_streak = prev_progress.get("zero_video_streak", 0) if resume_run_id else 0
    resume_first_success = prev_progress.get("first_successful_video_account", "") if resume_run_id else ""
    resume_preflight_passed = prev_progress.get("scraper_preflight_passed", False) if resume_run_id else False
    resume_last_error = prev_progress.get("last_scraper_error", "") if resume_run_id else ""

    # Initialize progress structure
    progress = {
        "run_id": run_id,
        "status": "processing",
        "total_accounts": len(original_influencers),
        "max_accounts": len(original_influencers),
        "batch_size": batch_size,
        "processed_accounts": len(results),
        "completed_accounts": len([r for r in results if r["final_classification"] in ("ACCEPTED", "REJECTED")]),
        "failed_accounts": stats["failed_scraping_count"],
        "pending_accounts": len(original_influencers) - len(results),
        "current_batch_number": (len(results) // batch_size) + 1,
        "total_batches": (len(original_influencers) + batch_size - 1) // batch_size,
        "last_processed_index": start_index - 1,
        "estimated_remaining_time": 0,
        "current_username": "",
        "current_platform": "",
        "rate_limit_count": rate_limit_count,
        "retry_count": retry_count,
        "done": False,
        "stop": False,
        # New auth fields
        "auth_mode": auth_mode,
        "effective_auth_mode": effective_auth_mode,
        "auth_required": False,
        "consecutive_auth_failures": consecutive_auth_failures,
        "login_required_count": resume_login_required,
        "auth_required_count": resume_auth_required,
        "anon_blocked_count": resume_anon_blocked,
        "success_with_auth_warning_count": resume_success_with_auth_warning,
        "last_auth_error": "",
        "warning": "",
        # Preflight & streaks fields
        "scraper_health_status": resume_scraper_health,
        "anon_blocked_streak": resume_anon_blocked_streak,
        "zero_video_streak": resume_zero_video_streak,
        "first_successful_video_account": resume_first_success,
        "scraper_preflight_passed": resume_preflight_passed,
        "last_scraper_error": resume_last_error,
        "chrome_user_data_path": "",
        "chrome_profile_detected": False,
        "cookies_extracted_count": 0,
        "cookie_db_locked": False,
        "influencers": original_influencers
    }

    CLASSIFICATION_PROGRESS[run_id] = progress
    CLASSIFICATION_RESULTS[run_id] = results

    run_dir = get_run_dir(run_id)
    os.makedirs(run_dir, exist_ok=True)
    
    t_start = time.time()
    
    # 2. Main processing loop
    try:
        if mode == "simulation":
            for loop_idx, inf in enumerate(influencers):
                orig_idx = next(i for i, x in enumerate(original_influencers) if x is inf)
                username = inf["username"]
                platform = inf["platform"]
                profile_url = inf["profile_url"]
                
                key = f"{platform}:{username}"
                if key in completed_keys:
                    continue
                if progress.get("stop"):
                    logger.info("Run stopped by request.")
                    break
                
                progress["current_username"] = username
                progress["current_platform"] = platform
                
                # Small simulation delay
                await asyncio.sleep(0.05)
                
                # Generate simulated report
                rep = classify_account_aggregated(
                    platform=platform,
                    username=username,
                    profile_url=profile_url,
                    video_results=[],
                    scrape_status="SUCCESS",
                    analysis_mode="simulation",
                    campaign_decision_focus=campaign_decision_focus,
                    influencer_id=inf.get("influencer_id"),
                    influencer_name=inf.get("influencer_name")
                )
                
                results.append(rep)
                completed_keys.add(f"{platform}:{username}")
                
                # Update counters
                stats["processed_count"] += 1
                stats["manual_review_count"] += 1
                
                progress["processed_accounts"] = len(results)
                progress["pending_accounts"] = len(original_influencers) - len(results)
                progress["last_processed_index"] = orig_idx
                progress["current_batch_number"] = (len(results) // batch_size) + 1
                
                # Estimate ETA
                elapsed = time.time() - t_start
                rate = len(results) - start_index
                if rate > 0:
                    avg_time = elapsed / rate
                    progress["estimated_remaining_time"] = int(avg_time * progress["pending_accounts"])
                
                # Checkpoint after each row
                save_run_progress(run_id, progress, results, stats)
                
        elif mode == "local_video":
            # Scan directory for matching videos
            for loop_idx, inf in enumerate(influencers):
                orig_idx = next(i for i, x in enumerate(original_influencers) if x is inf)
                username = inf["username"]
                platform = inf["platform"]
                profile_url = inf["profile_url"]
                
                key = f"{platform}:{username}"
                if key in completed_keys:
                    continue
                if progress.get("stop"):
                    logger.info("Run stopped by request.")
                    break
                
                # Skip check
                is_skipped = False
                skip_source = "real_run"
                if skip_already_classified:
                    influencer_id = inf.get("influencer_id")
                    if influencer_id and f"id:{influencer_id}" in recent_cache:
                        is_skipped = True
                        skip_source = recent_cache_reasons.get(f"id:{influencer_id}", "real_run")
                    elif platform and username and f"platform:{platform.lower()}:username:{username.lower()}" in recent_cache:
                        is_skipped = True
                        skip_source = recent_cache_reasons.get(f"platform:{platform.lower()}:username:{username.lower()}", "real_run")
                        
                if is_skipped:
                    logger.info("Skipping recently classified influencer (local video): %s (source: %s)", key, skip_source)
                    rep = default_classification_result(
                        platform=platform,
                        username=username,
                        profile_url=profile_url,
                        scrape_status="SKIPPED_ALREADY_CLASSIFIED",
                        scrape_error="This influencer was classified within the configured recency window.",
                        analysis_mode=mode,
                        campaign_decision_focus=campaign_decision_focus
                    )
                    rep["display_status"] = "SKIPPED_ALREADY_CLASSIFIED"
                    rep["display_label"] = "Skipped — recently classified"
                    rep["display_reason"] = "This influencer was classified within the configured recency window."
                    rep["media_source_used"] = "none"
                    rep["fallback_reason"] = "skipped_already_classified"
                    rep["skip_candidate_source"] = skip_source
                    rep["influencer_id"] = inf.get("influencer_id")
                    
                    results.append(rep)
                    completed_keys.add(key)
                    _update_stats_from_result(stats, rep)
                    _update_progress_from_results(progress, results, stats, original_influencers, orig_idx, batch_size, t_start, start_index)
                    save_run_progress(run_id, progress, results, stats)
                    continue
                    
                progress["current_username"] = username
                progress["current_platform"] = platform
                
                rep = None
                try:
                    # Find local video files matching the username
                    matching_videos = []
                    if local_video_folder and os.path.exists(local_video_folder):
                        for file in os.listdir(local_video_folder):
                            file_lower = file.lower()
                            user_lower = username.lower()
                            if user_lower in file_lower and file.endswith((".mp4", ".mov", ".mkv")):
                                matching_videos.append(os.path.join(local_video_folder, file))
                                
                    video_results = []
                    scrape_status = "SUCCESS"
                    scrape_error = ""
                    
                    if not matching_videos:
                        scrape_status = "NO_VIDEOS"
                        scrape_error = f"No local videos matching username '{username}' found in folder."
                    else:
                        for v_idx, vpath in enumerate(matching_videos[:videos_per_user], 1):
                            try:
                                # Run classification via pluggable interface
                                from src.classifier.interface import classify_video
                                res = classify_video(vpath)
                                face_res = res["raw_results"]["face"]
                                audio_vf = res["raw_results"]["audio"]
                                video_classification = _build_video_classification_dict(res)
                                
                                vr = complete_video_result_schema({
                                    "video_url": f"local_file://{vpath}",
                                    "local_path": vpath,
                                    "date": "unknown",
                                    "duration_sec": float(audio_vf.total_chunks) if audio_vf else 0.0,
                                    "face_status": video_classification.get("face_status", "UNCLEAR"),
                                    "face_confidence": face_res.face_ratio if face_res else 0.0,
                                    "voice_status": video_classification.get("voice_status", "UNCLEAR"),
                                    "voice_confidence": video_classification.get("voice_confidence", 0.5),
                                    "voice_notes": video_classification.get("voice_notes", ""),
                                    "audio_classification": video_classification.get("audio_classification", "unclear"),
                                    "speech_detected": video_classification.get("speech_detected", False),
                                    "singing_music_detected": video_classification.get("singing_music_detected", False),
                                    "background_music_detected": video_classification.get("background_music_detected", False),
                                    "foreground_speech_detected": video_classification.get("foreground_speech_detected", False),
                                    "singer_or_external_voice_detected": video_classification.get("singer_or_external_voice_detected", False),
                                    "singing_ratio": video_classification.get("singing_ratio", 0.0),
                                    "vocal_music_ratio": video_classification.get("vocal_music_ratio", 0.0),
                                    "music_ratio": video_classification.get("music_ratio", 0.0),
                                    "speech_ratio": video_classification.get("speech_ratio", 0.0),
                                    "spoken_speech_confidence": video_classification.get("spoken_speech_confidence", 0.0),
                                    "speaker_match_status": video_classification.get("speaker_match_status", "NO_REFERENCE"),
                                    "lip_sync_status": video_classification.get("lip_sync_status", "UNCLEAR"),
                                    "active_speaker_status": video_classification.get("active_speaker_status", "UNCLEAR"),
                                    "lip_sync_score": face_res.lip_sync_score if face_res else 0.0,
                                    "face_detector_has_face": face_res.face_detector_has_face if face_res else False,
                                    "face_detector_ratio": face_res.face_detector_ratio if face_res else 0.0,
                                    "face_landmarks_available": face_res.face_landmarks_available if face_res else False,
                                    "face_landmark_frame_count": face_res.face_landmark_frame_count if face_res else 0,
                                    "speech_pann_thresh": PipelineConfig.speech_pann_thresh,
                                    "music_pann_thresh": PipelineConfig.music_pann_thresh,
                                    "audio_status": getattr(audio_vf, "audio_status", "AUDIO_OK") if audio_vf else "NO_AUDIO",
                                    "evidence": getattr(audio_vf, "evidence", "") if audio_vf else "Corrupted or missing audio.",
                                    "landmark_crop_attempted": getattr(face_res, "landmark_crop_attempted", False) if face_res else False,
                                    "landmark_crop_success_frames": getattr(face_res, "landmark_crop_success_frames", 0) if face_res else 0,
                                    "landmark_full_frame_fallback_frames": getattr(face_res, "landmark_full_frame_fallback_frames", 0) if face_res else 0,
                                    "landmark_failed_frames": getattr(face_res, "landmark_failed_frames", 0) if face_res else 0,
                                    "landmark_frames": getattr(face_res, "landmark_frames", 0) if face_res else 0,
                                    "landmark_required_frames": getattr(face_res, "landmark_required_frames", 0) if face_res else 0,
                                    "frames_with_face": face_res.frames_with_face if face_res else 0,
                                    "total_frames": face_res.total_frames if face_res else 60,
                                    "face_ratio": face_res.face_ratio if face_res else 0.0,
                                    "multiple_faces_inconsistent": face_res.multiple_faces_inconsistent if face_res else False,
                                    "has_audio": (audio_vf.audio_status != "NO_AUDIO_TRACK") if audio_vf else True,
                                    "is_static_face": face_res.is_static_face if face_res else False,
                                    "mean_speech": getattr(audio_vf, "mean_speech_score", 0.0) if audio_vf else 0.0,
                                    "video_duration_sec": float(audio_vf.total_chunks) if audio_vf else 0.0,
                                    "yolo_frames_with_face": getattr(face_res, "yolo_frames_with_face", 0) if face_res else 0,
                                    "yolo_face_ratio": getattr(face_res, "yolo_face_ratio", 0.0) if face_res else 0.0,
                                    "landmark_valid_frames": getattr(face_res, "landmark_valid_frames", 0) if face_res else 0,
                                    "validated_face_frames": getattr(face_res, "validated_face_frames", 0) if face_res else 0,
                                    "validated_face_ratio": getattr(face_res, "validated_face_ratio", 0.0) if face_res else 0.0,
                                    "face_validation_status": getattr(face_res, "face_validation_status", "RAW_ONLY") if face_res else "RAW_ONLY",
                                    "speech_chunks": video_classification.get("speech_chunks", 0),
                                    "total_chunks": video_classification.get("total_chunks", 0),
                                    "mean_vad_ratio": video_classification.get("mean_vad_ratio", 0.0),
                                    "vad_score": video_classification.get("vad_score", 0.0),
                                    "face_first_pass_frames_with_face": getattr(face_res, "face_first_pass_frames_with_face", 0) if face_res else 0,
                                    "face_first_pass_total_frames": getattr(face_res, "face_first_pass_total_frames", 60) if face_res else 60,
                                    "face_second_pass_attempted": getattr(face_res, "face_second_pass_attempted", False) if face_res else False,
                                    "face_second_pass_frames_with_face": getattr(face_res, "face_second_pass_frames_with_face", 0) if face_res else 0,
                                    "face_second_pass_regions_used": getattr(face_res, "face_second_pass_regions_used", []) if face_res else [],
                                    "face_second_pass_success": getattr(face_res, "face_second_pass_success", False) if face_res else False,
                                    "face_detection_contact_sheet_path": getattr(face_res, "face_detection_contact_sheet_path", "") if face_res else "",
                                    "first_pass_face_ratio": getattr(face_res, "first_pass_face_ratio", 0.0) if face_res else 0.0,
                                    "second_pass_face_ratio": getattr(face_res, "second_pass_face_ratio", 0.0) if face_res else 0.0
                                })
                                video_results.append(vr)
                                stats["videos_processed"] = stats.get("videos_processed", 0) + 1
                                # Early exit check
                                if enable_early_exit and campaign_decision_focus != "BALANCED":
                                    is_early_exit = False
                                    exit_reason = ""
                                    v_face_status = vr.get("face_status", "UNCLEAR")
                                    v_voice_status = vr.get("voice_status", "UNCLEAR")
                                    v_lip_sync_score = vr.get("lip_sync_score", -1.0)
                                    v_speech_ratio = vr.get("speech_ratio", 0.0)
                                    v_mean_speech = vr.get("mean_speech", 0.0)
                                    v_audio_validation_status = _compute_audio_validation_status(vr, v_face_status)
                                    
                                    focus_upper = campaign_decision_focus.upper()
                                    if focus_upper == "FACE_FIRST":
                                        if v_face_status == "FACE_PRESENT" and v_lip_sync_score >= 0.6:
                                            is_early_exit = True
                                            exit_reason = f"FACE_PRESENT with lip_sync_score={v_lip_sync_score:.3f} >= 0.6"
                                    elif focus_upper == "VOICE_FIRST":
                                        is_clear_speech_strong = (
                                            v_audio_validation_status == "CLEAR_SPEECH" and 
                                            v_speech_ratio >= 0.4 and 
                                            v_mean_speech >= 0.15
                                        )
                                        if v_voice_status == "OWN_VOICE" or is_clear_speech_strong:
                                            is_early_exit = True
                                            exit_reason = f"voice_status={v_voice_status} or CLEAR_SPEECH with strong speech metrics"
                                    elif focus_upper == "STRICT_FACE_AND_VOICE":
                                        if v_face_status == "FACE_PRESENT" and v_voice_status in ("OWN_VOICE", "LIKELY_OWN_VOICE"):
                                            is_early_exit = True
                                            exit_reason = f"FACE_PRESENT and voice_status={v_voice_status}"
                                            
                                    if is_early_exit:
                                        video_id = os.path.splitext(os.path.basename(vpath))[0]
                                        exit_log = f"EARLY_EXIT account={username} focus={campaign_decision_focus} video_id={video_id} reason={exit_reason}"
                                        logger.info(exit_log)
                                        print(exit_log)
                                        
                                        total_vids = len(matching_videos[:videos_per_user])
                                        skipped_count = total_vids - v_idx
                                        stats["videos_skipped_due_to_early_exit"] = stats.get("videos_skipped_due_to_early_exit", 0) + max(0, skipped_count)
                                        break
                            except Exception as e:
                                logger.error("Error processing local video %s: %s", vpath, e)
                                
                    rep = classify_account_aggregated(
                        platform=platform,
                        username=username,
                        profile_url=profile_url,
                        video_results=video_results,
                        scrape_status=scrape_status,
                        scrape_error=scrape_error,
                        analysis_mode="local_video",
                        campaign_decision_focus=campaign_decision_focus,
                        influencer_id=inf.get("influencer_id"),
                        influencer_name=inf.get("influencer_name")
                    )
                except Exception as acct_exc:
                    logger.exception("Account-level error on @%s: %s", username, acct_exc)
                    rep = default_classification_result(
                        platform=platform,
                        username=username,
                        profile_url=profile_url,
                        scrape_status="PIPELINE_ERROR",
                        scrape_error=str(acct_exc),
                        analysis_mode="local_video",
                        campaign_decision_focus=campaign_decision_focus,
                        influencer_id=inf.get("influencer_id"),
                        influencer_name=inf.get("influencer_name")
                    )
                finally:
                    # ALWAYS write exactly one row per account
                    if rep is None:
                        rep = default_classification_result(
                            platform=platform,
                            username=username,
                            profile_url=profile_url,
                            scrape_status="PIPELINE_ERROR",
                            scrape_error="Unknown error — no result produced.",
                            analysis_mode="local_video",
                            campaign_decision_focus=campaign_decision_focus,
                            influencer_id=inf.get("influencer_id"),
                            influencer_name=inf.get("influencer_name")
                        )
                    results.append(rep)
                    completed_keys.add(f"{platform}:{username}")
                    _update_stats_from_result(stats, rep)
                    _update_progress_from_results(progress, results, stats, original_influencers, orig_idx, batch_size, t_start, start_index)
                    save_run_progress(run_id, progress, results, stats)
                
        else:
            # LIVE SCRAPING MODE (Production default)
            from src.scraper.mcp_scraper import scraping_session, CHROME_USER_DATA, PLATFORM_COOKIE_DOMAINS, _extract_chrome_cookies
            from src.shared.data_source import fetch_profile_videos
            from contextlib import AsyncExitStack

            chrome_user_data_configured = bool(CHROME_USER_DATA and os.path.isdir(CHROME_USER_DATA))
            has_cookies = False
            cookie_meta = {}
            if chrome_user_data_configured:
                all_domains = []
                for domains in PLATFORM_COOKIE_DOMAINS.values():
                    all_domains.extend(domains)
                try:
                    cookies = _extract_chrome_cookies(all_domains, meta=cookie_meta)
                    has_cookies = bool(cookies)
                except Exception as exc:
                    logger.warning("Failed to extract cookies for warning check: %s", exc)
            
            # Store cookie diagnostics in progress
            progress["chrome_user_data_path"] = CHROME_USER_DATA or ""
            progress["chrome_profile_detected"] = chrome_user_data_configured
            progress["cookies_extracted_count"] = cookie_meta.get("cookies_extracted_count", 0)
            progress["cookie_db_locked"] = cookie_meta.get("cookie_db_locked", False)
            progress["effective_auth_mode"] = effective_auth_mode
            progress["warning"] = ""

            if effective_auth_mode == "session":
                if chrome_user_data_configured:
                    logger.info("Chrome user data configured at: %s", CHROME_USER_DATA)
                    progress["chrome_user_data_path"] = CHROME_USER_DATA
                    
                    if not has_cookies:
                        logger.error("No Chrome cookies extracted but session mode was requested. Pause run.")
                        progress["status"] = "PAUSED_AUTH_REQUIRED"
                        progress["auth_required"] = True
                        progress["last_auth_error"] = "No Chrome cookies extracted or cookie DB is locked/empty for session mode."
                        save_run_progress(run_id, progress, results, stats)
                        
                        excel_file = os.path.join(run_dir, "Classification_Task_Results.xlsx")
                        write_classification_results(excel_file, results, stats)
                        
                        progress["done"] = True
                        progress["estimated_remaining_time"] = 0
                        save_run_progress(run_id, progress, results, stats)
                        return
                    
            # Lazy scraper session initialization setup
            class WarmupPauseRequired(Exception):
                pass

            class LazySession:
                def __init__(self, init_async_fn):
                    self._init_async_fn = init_async_fn
                    self._real_session = None
                    self._local_warmed_up = None

                async def _ensure_session(self):
                    if self._real_session is None:
                        self._real_session = await self._init_async_fn()
                        if self._local_warmed_up is not None:
                            self._real_session._warmed_up = self._local_warmed_up
                    return self._real_session

                @property
                def _warmed_up(self):
                    if self._real_session is not None:
                        return getattr(self._real_session, "_warmed_up", None)
                    return self._local_warmed_up

                @_warmed_up.setter
                def _warmed_up(self, value):
                    if self._real_session is not None:
                        self._real_session._warmed_up = value
                    else:
                        self._local_warmed_up = value

                async def fetch(self, *args, **kwargs):
                    sess = await self._ensure_session()
                    return await sess.fetch(*args, **kwargs)

            # Initialize streak and preflight state
            anon_blocked_streak = progress.get("anon_blocked_streak", 0)
            zero_video_streak = progress.get("zero_video_streak", 0)
            first_successful_video_account = progress.get("first_successful_video_account", "")
            scraper_preflight_passed = progress.get("scraper_preflight_passed", False)

            exit_stack = AsyncExitStack()
            real_sess = None

            async def get_or_create_session(purpose: str):
                nonlocal real_sess
                if real_sess is not None:
                    return real_sess
                
                if purpose == "platform_reel":
                    logger.info("Initializing resolver for Platform-provided Reel URL")
                else:
                    logger.info("Initializing scrapers session...")
                    if effective_auth_mode == "anonymous":
                        warn_msg = "Running in anonymous scraping mode."
                        logger.warning(warn_msg)
                        progress["warning"] = warn_msg
                    else:
                        if not has_cookies:
                            warn_msg = "Running without Instagram cookies. Large runs may hit login wall after some accounts."
                            logger.warning(warn_msg)
                            progress["warning"] = warn_msg
                        else:
                            progress["warning"] = ""
                
                real_sess = await exit_stack.enter_async_context(scraping_session())
                
                if effective_auth_mode == "session":
                    warmup_redirect_detected = False
                    async def check_warmup(page):
                        nonlocal warmup_redirect_detected
                        try:
                            cur_url = str(page.url)
                            if "login" in cur_url.lower() or "accounts/login" in cur_url.lower():
                                warmup_redirect_detected = True
                        except Exception:
                            pass

                    try:
                        logger.info("Performing startup session warmup check on Instagram...")
                        await real_sess.fetch(
                            "https://www.instagram.com/",
                            page_setup=None,
                            page_action=check_warmup,
                            wait=3000,
                            timeout=20000
                        )
                    except Exception as exc:
                        logger.warning("Startup session warmup check failed: %s", exc)
                        
                    if warmup_redirect_detected:
                        raise WarmupPauseRequired("Instagram login/session required or expired during warmup.")
                
                return real_sess

            session_purpose = "platform_reel"
            session = LazySession(lambda: get_or_create_session(session_purpose))

            try:
                for loop_idx, inf in enumerate(influencers):
                    orig_idx = next(i for i, x in enumerate(original_influencers) if x is inf)
                    username = inf["username"]
                    platform = inf["platform"]
                    profile_url = inf["profile_url"]
                    
                    key = f"{platform}:{username}"
                    if key in completed_keys:
                        continue
                    if progress.get("stop"):
                        logger.info("Run stopped by request.")
                        break
                    
                    # Skip check
                    is_skipped = False
                    skip_source = "real_run"
                    if skip_already_classified:
                        influencer_id = inf.get("influencer_id")
                        if influencer_id and f"id:{influencer_id}" in recent_cache:
                            is_skipped = True
                            skip_source = recent_cache_reasons.get(f"id:{influencer_id}", "real_run")
                        elif platform and username and f"platform:{platform.lower()}:username:{username.lower()}" in recent_cache:
                            is_skipped = True
                            skip_source = recent_cache_reasons.get(f"platform:{platform.lower()}:username:{username.lower()}", "real_run")
                            
                    if is_skipped:
                        logger.info("Skipping recently classified influencer: %s (source: %s)", key, skip_source)
                        rep = default_classification_result(
                            platform=platform,
                            username=username,
                            profile_url=profile_url,
                            scrape_status="SKIPPED_ALREADY_CLASSIFIED",
                            scrape_error="This influencer was classified within the configured recency window.",
                            analysis_mode=mode,
                            campaign_decision_focus=campaign_decision_focus
                        )
                        rep["display_status"] = "SKIPPED_ALREADY_CLASSIFIED"
                        rep["display_label"] = "Skipped — recently classified"
                        rep["display_reason"] = "This influencer was classified within the configured recency window."
                        rep["media_source_used"] = "none"
                        rep["fallback_reason"] = "skipped_already_classified"
                        rep["skip_candidate_source"] = skip_source
                        rep["influencer_id"] = inf.get("influencer_id")
                        
                        results.append(rep)
                        completed_keys.add(key)
                        _update_stats_from_result(stats, rep)
                        _update_progress_from_results(progress, results, stats, original_influencers, orig_idx, batch_size, t_start, start_index)
                        save_run_progress(run_id, progress, results, stats)
                        continue
                    
                    progress["current_username"] = username
                    progress["current_platform"] = platform
                    
                    rep = None
                    try:
                        # Check for batch cooldown
                        if orig_idx > start_index and orig_idx % batch_size == 0:
                            logger.info("Reached batch boundary (processed %d). Cooldown for %d seconds...", 
                                        orig_idx, batch_cooldown_seconds)
                            progress["status"] = "cooldown"
                            await asyncio.sleep(batch_cooldown_seconds)
                            progress["status"] = "processing"
                            
                        # Rate limiting delay
                        await asyncio.sleep(scrape_delay_seconds)
                        
                        # Try Platform-first media discovery layer first
                        platform_media_sources = []
                        platform_media_discovery_attempted = False
                        platform_top_reels_count = 0
                        platform_top_reel_shortcode_candidates_found = 0
                        platform_top_reel_downloadable_media_found = 0
                        platform_top_reel_pcloud_eligible_found = 0
                        top_posts_ignored_count = 0
                        all_ignored_count = 0
                        platform_all_items_count = 0
                        platform_all_video_candidates_count = 0
                        all_video_fallback_used = False
                        all_video_fallback_reason = None
                        platform_media_endpoint_used = None
                        platform_media_raw_keys = []
                        
                        pcloud_attempted = False
                        pcloud_success = False
                        pcloud_error = None
                        media_source_priority = "platform_top_reels_first"
                        media_source_used = "none"
                        scraping_used_as_fallback = False
                        fallback_reason = None
                        platform_top_reel_url_resolution_attempted = False
                        platform_top_reel_url_resolution_success = False
                        media_source_endpoint_type = "none"
                        platform_video_collections_scanned = []
                        platform_video_candidates_found = 0
                        platform_video_candidates_by_collection = {}
                        platform_video_fallback_used = False
                        platform_video_reject_reasons = {}
                        platform_profile_data_available = False
                        
                        attempts = 0
                        scrape_status = "SUCCESS"
                        scrape_error = ""
                        scrape_meta = {}
                        
                        influencer_id = inf.get("influencer_id")
                        best_cand = None
                        candidates_evaluated = []
                        max_analyze = int(os.getenv("TOP_REELS_MAX_ANALYZE", "3"))

                        if False:  # Platform integration disabled in standalone portfolio version
                            pass
                        
                        if platform_media_discovery_attempted and not platform_media_sources:
                            fallback_reason = "no_grand_video_shortcode_found"

                        vid_dir = os.path.join(run_dir, "videos", f"{orig_idx:04d}_{username}")
                        os.makedirs(vid_dir, exist_ok=True)
                        
                        video_paths = []
                        
                        # Shortcode URL resolution is the ONLY system-guided media target for Influencer Classification
                        # pCloud and direct media fields are ignored.
                        if platform_media_sources:
                            for ms_idx, ms in enumerate(platform_media_sources[:max_analyze]):
                                platform_url = ms.get("platform_url")
                                if platform_url:
                                    vpath = None
                                    try:
                                        platform_top_reel_url_resolution_attempted = True
                                        logger.info("Platform_TOP_REEL_URL_RESOLVE_ATTEMPT influencer_id=%s url_type=instagram_reel", influencer_id)
                                        print(f"Platform_TOP_REEL_URL_RESOLVE_ATTEMPT influencer_id={influencer_id} url_type=instagram_reel")
                                        
                                        session_purpose = "platform_reel"
                                        scraped_paths = await fetch_profile_videos(
                                            username=username,
                                            platform=platform,
                                            limit=1,
                                            dest_dir=vid_dir,
                                            session=session,
                                            scrape_meta=scrape_meta
                                        )
                                        if scraped_paths:
                                            vpath = scraped_paths[0]
                                            platform_top_reel_url_resolution_success = True
                                            logger.info("Platform_TOP_REEL_URL_RESOLVE_SUCCESS influencer_id=%s success=true", influencer_id)
                                            print(f"Platform_TOP_REEL_URL_RESOLVE_SUCCESS influencer_id={influencer_id} success=true")
                                            
                                            # Log download diagnostics (BUG 4)
                                            import hashlib
                                            import cv2
                                            
                                            fsize = 0
                                            md5_hash = ""
                                            duration = 0.0
                                            resolution = "unknown"
                                            
                                            if vpath and os.path.exists(vpath):
                                                fsize = os.path.getsize(vpath)
                                                # Streaming MD5 hash
                                                h_md5 = hashlib.md5()
                                                try:
                                                    with open(vpath, "rb") as f:
                                                        for chunk in iter(lambda: f.read(65536), b""):
                                                            h_md5.update(chunk)
                                                    md5_hash = h_md5.hexdigest()
                                                except Exception as hash_err:
                                                    logger.warning("Failed to calculate hash for %s: %s", vpath, hash_err)
                                                
                                                # Get duration and resolution
                                                try:
                                                    cap = cv2.VideoCapture(vpath)
                                                    if cap.isOpened():
                                                        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                                                        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                                                        duration = round(frame_count / fps, 2)
                                                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                                        resolution = f"{width}x{height}"
                                                        cap.release()
                                                except Exception as meta_err:
                                                    logger.warning("Failed to extract metadata for %s: %s", vpath, meta_err)
                                                    
                                            shortcode = ms.get("shortcode") or ms.get("video_id") or ms.get("aweme_id") or ms.get("post_id") or "unknown"
                                            sanitized_url = "unknown"
                                            if platform_url:
                                                sanitized_url = platform_url.split('?')[0].split('#')[0]
                                            logger.info(
                                                "DOWNLOAD_DIAGNOSTIC shortcode=%s platform_url=%s filename=%s size=%d duration=%.2f resolution=%s md5=%s",
                                                shortcode,
                                                sanitized_url,
                                                os.path.basename(vpath) if vpath else "unknown",
                                                fsize,
                                                duration,
                                                resolution,
                                                md5_hash
                                            )
                                            
                                            # Run classification via pluggable interface
                                            from src.classifier.interface import classify_video
                                            res = classify_video(vpath)
                                            face_res = res["raw_results"]["face"]
                                            audio_vf = res["raw_results"]["audio"]
                                            video_classification = _build_video_classification_dict(res)
                                            
                                            has_face = _has_face(face_res)
                                            voice_status = video_classification.get("voice_status", "UNCLEAR")
                                            
                                            if has_face:
                                                if voice_status in ("OWN_VOICE", "LIKELY_OWN_VOICE"):
                                                    rank = 1
                                                elif voice_status == "NO_SPEECH":
                                                    rank = 2
                                                else:
                                                    rank = 3
                                            else:
                                                rank = 4
                                                
                                            cand_info = {
                                                "index": ms_idx,
                                                "platform_url": platform_url,
                                                "shortcode_present": bool(ms.get("shortcode_present")),
                                                "vpath": vpath,
                                                "face_res": face_res,
                                                "audio_vf": audio_vf,
                                                "video_classification": video_classification,
                                                "rank": rank,
                                                "effective_face_ratio": face_res.effective_face_ratio if face_res else 0.0,
                                                "speech_ratio": audio_vf.speech_ratio if audio_vf else 0.0,
                                                "reason": f"Rank {rank} (face_present={has_face}, voice_status={voice_status})",
                                                "media_source_used_candidate": ms.get("media_source_used_candidate", "platform_top_reel_shortcode"),
                                                "download_hash": md5_hash,
                                                "shortcode_or_id": shortcode
                                            }
                                            candidates_evaluated.append(cand_info)
                                            
                                            if os.getenv("Platform_INFLUENCER_MODEL_DEBUG") == "true":
                                                try:
                                                    from src.scoring.strict_classifier import run_strict_classifier_with_logging
                                                except ImportError:
                                                    from scratch.strict_classifier import run_strict_classifier_with_logging
                                                
                                                cand_vid_id = f"cand_{ms_idx}"
                                                cand_dec = run_strict_classifier_with_logging(username, cand_vid_id, {
                                                    "frames_with_face": face_res.frames_with_face if face_res else 0,
                                                    "total_frames": face_res.total_frames if face_res else 60,
                                                    "face_ratio": face_res.face_ratio if face_res else 0.0,
                                                    "lip_sync_score": face_res.lip_sync_score if face_res else -1.0,
                                                    "mean_speech": audio_vf.mean_speech_score if audio_vf else 0.0,
                                                    "speech_ratio": audio_vf.speech_ratio if audio_vf else 0.0,
                                                    "multiple_faces_inconsistent": face_res.multiple_faces_inconsistent if face_res else False,
                                                    "video_duration_sec": audio_vf.total_chunks if audio_vf else 10.0,
                                                    "has_audio": True if audio_vf and audio_vf.audio_status != "NO_AUDIO_TRACK" else False,
                                                    "is_static_face": face_res.is_static_face if face_res else False,
                                                    "validated_face_frames": face_res.validated_face_frames if face_res else 0,
                                                    "validated_face_ratio": face_res.validated_face_ratio if face_res else 0.0,
                                                    "face_validation_status": getattr(face_res, "face_validation_status", "RAW_ONLY"),
                                                    "effective_face_ratio": face_res.effective_face_ratio if face_res else 0.0,
                                                    "effective_face_frames": face_res.effective_face_frames if face_res else 0,
                                                })
                                                
                                                c_face_status = video_classification.get("face_status", "UNCLEAR")
                                                c_voice_status = video_classification.get("voice_status", "UNCLEAR")
                                                
                                                c_face_present_frames = (
                                                    (face_res.face_first_pass_frames_with_face if face_res else 0)
                                                    or (face_res.face_second_pass_frames_with_face if face_res else 0)
                                                    or (face_res.frames_with_face if face_res else 0)
                                                )
                                                c_face_val = "VALIDATED_FACE" if (face_res and (face_res.face_validation_status == "VALIDATED" or face_res.validated_face_frames > 0)) else ("FACE_CANDIDATES" if c_face_present_frames > 0 else "NO_FACE_CANDIDATES")
                                                c_speech_val = "SPEECH_DETECTED" if (video_classification.get("speech_chunks", 0) > 0 or video_classification.get("speech_detected", False)) else "NO_SPEECH"
                                                
                                                if c_face_val == "VALIDATED_FACE" and c_speech_val == "SPEECH_DETECTED":
                                                    c_quality = "HIGH"
                                                elif c_face_val in ("VALIDATED_FACE", "FACE_CANDIDATES") or c_speech_val == "SPEECH_DETECTED":
                                                    c_quality = "MEDIUM"
                                                else:
                                                    c_quality = "LOW"
                                                    
                                                if c_face_status == "FACE_PRESENT" and c_voice_status in ["LIKELY_OWN_VOICE", "SPEAKING_CONFIRMED", "SPEECH_DETECTED"]:
                                                    c_decision = "VERIFIED"
                                                elif c_face_status == "FACE_CANDIDATES_NOT_VALIDATED" or c_voice_status == "SPEECH_DETECTED_FACE_UNCONFIRMED":
                                                    c_decision = "MANUAL_REVIEW"
                                                    c_quality = "MANUAL_REVIEW"
                                                elif c_face_status in ["NO_FACE", "FACE_NOT_PRESENT", "REJECTED_FALSE_FACE"] and c_voice_status in ["NO_SPEECH", "NOT_SPEAKING"]:
                                                    c_decision = "REJECTED_LOW_EVIDENCE"
                                                elif c_face_status == "FACE_PRESENT" and c_voice_status in ["NO_SPEECH", "NOT_SPEAKING"]:
                                                    c_decision = "REJECTED_LOW_EVIDENCE"
                                                else:
                                                    c_decision = "MANUAL_REVIEW"
                                                    c_quality = "MANUAL_REVIEW"
                                                    
                                                debug_log = (
                                                    f"MODEL_DEBUG account={username} platform={platform} "
                                                    f"candidate_index={ms_idx} media_downloaded=true "
                                                    f"speech_ratio={audio_vf.speech_ratio:.4f} "
                                                    f"speech_chunks={video_classification.get('speech_chunks', 0)} "
                                                    f"total_chunks={video_classification.get('total_chunks', 0)} "
                                                    f"first_pass_face_frames={face_res.face_first_pass_frames_with_face if face_res else 0} "
                                                    f"second_pass_face_frames={face_res.face_second_pass_frames_with_face if face_res else 0} "
                                                    f"validated_face_frames={face_res.validated_face_frames if face_res else 0} "
                                                    f"lip_sync_score={face_res.lip_sync_score if face_res else -1.0:.4f} "
                                                    f"strict_has_face={str(cand_dec.get('has_face', False)).lower()} "
                                                    f"strict_speaking={str(cand_dec.get('speaking', False)).lower()} "
                                                    f"manager_decision={c_decision} "
                                                    f"evidence_quality={c_quality}"
                                                )
                                                logger.info(debug_log)
                                                print(debug_log)
                                            
                                            # Early exit if Rank 1 candidate found
                                            if rank == 1:
                                                logger.info("Candidate %d is Rank 1 -> selecting early.", ms_idx)
                                                break
                                        else:
                                            logger.info("Platform_TOP_REEL_URL_RESOLVE_SUCCESS influencer_id=%s success=false", influencer_id)
                                            print(f"Platform_TOP_REEL_URL_RESOLVE_SUCCESS influencer_id={influencer_id} success=false")
                                            candidates_evaluated.append({
                                                "index": ms_idx,
                                                "platform_url": platform_url,
                                                "shortcode_present": bool(ms.get("shortcode")),
                                                "vpath": None,
                                                "face_res": None,
                                                "audio_vf": None,
                                                "video_classification": None,
                                                "rank": 5,
                                                "effective_face_ratio": 0.0,
                                                "speech_ratio": 0.0,
                                                "reason": "Download failed"
                                            })
                                            if os.getenv("Platform_INFLUENCER_MODEL_DEBUG") == "true":
                                                debug_log = (
                                                    f"MODEL_DEBUG account={username} platform={platform} "
                                                    f"candidate_index={ms_idx} media_downloaded=false "
                                                    f"speech_ratio=0.0000 speech_chunks=0 total_chunks=0 "
                                                    f"first_pass_face_frames=0 second_pass_face_frames=0 validated_face_frames=0 "
                                                    f"lip_sync_score=-1.0000 strict_has_face=false strict_speaking=false "
                                                    f"manager_decision=NO_MEDIA_FOUND evidence_quality=NO_EVIDENCE"
                                                )
                                                logger.info(debug_log)
                                                print(debug_log)
                                    except Exception as sc_err:
                                        logger.warning("Shortcode URL resolution failed for %s: %s", platform_url, sc_err)
                                        logger.info("Platform_TOP_REEL_URL_RESOLVE_SUCCESS influencer_id=%s success=false", influencer_id)
                                        print(f"Platform_TOP_REEL_URL_RESOLVE_SUCCESS influencer_id={influencer_id} success=false")
                                        candidates_evaluated.append({
                                            "index": ms_idx,
                                            "platform_url": platform_url,
                                            "shortcode_present": bool(ms.get("shortcode")),
                                            "vpath": None,
                                            "face_res": None,
                                            "audio_vf": None,
                                            "video_classification": None,
                                            "rank": 5,
                                            "effective_face_ratio": 0.0,
                                            "speech_ratio": 0.0,
                                            "reason": f"Resolution error: {sc_err}"
                                        })
                                        if os.getenv("Platform_INFLUENCER_MODEL_DEBUG") == "true":
                                            debug_log = (
                                                f"MODEL_DEBUG account={username} platform={platform} "
                                                f"candidate_index={ms_idx} media_downloaded=false "
                                                f"speech_ratio=0.0000 speech_chunks=0 total_chunks=0 "
                                                f"first_pass_face_frames=0 second_pass_face_frames=0 validated_face_frames=0 "
                                                f"lip_sync_score=-1.0000 strict_has_face=false strict_speaking=false "
                                                f"manager_decision=NO_MEDIA_FOUND evidence_quality=NO_EVIDENCE"
                                            )
                                            logger.info(debug_log)
                                            print(debug_log)
                            
                            # Select the best candidate
                            # Select the best candidate
                            if candidates_evaluated:
                                candidates_evaluated.sort(key=lambda x: (
                                    x["rank"],
                                    -x["effective_face_ratio"],
                                    -x["speech_ratio"],
                                    x["index"]
                                ))
                                
                                # Check for possible duplicate downloads (BUG 4)
                                seen_hashes = {}
                                for cand in candidates_evaluated:
                                    if cand.get("download_hash"):
                                        h = cand["download_hash"]
                                        if h in seen_hashes:
                                            logger.warning(
                                                "POSSIBLE_DUPLICATE_MEDIA_DOWNLOAD hash=%s "
                                                "shortcode_a=%s shortcode_b=%s",
                                                h, seen_hashes[h], cand.get("shortcode_or_id", "unknown")
                                            )
                                        else:
                                            seen_hashes[h] = cand.get("shortcode_or_id", "unknown")

                                best_cand = candidates_evaluated[0]
                                if best_cand["vpath"]:
                                    video_paths = [best_cand["vpath"]]
                                    media_source_used = best_cand.get("media_source_used_candidate", "platform_top_reel_shortcode")
                                    platform_top_reel_url_resolution_success = True
                                    
                                    # Clean up the files for candidates that were NOT chosen
                                    for cand in candidates_evaluated:
                                        if cand != best_cand and cand["vpath"] and os.path.exists(cand["vpath"]):
                                            try:
                                                os.remove(cand["vpath"])
                                            except Exception:
                                                pass
                        
                        REQUIRE_SYSTEM_MEDIA = os.getenv("REQUIRE_SYSTEM_MEDIA_FOR_CLASSIFICATION", "false").lower() == "true"
                        
                        cand_has_face = False
                        if candidates_evaluated:
                            for c in candidates_evaluated:
                                if c.get("vpath") and c.get("face_res") and getattr(c["face_res"], "face_detector_has_face", False):
                                    cand_has_face = True
                                    break
                                    
                        if video_paths:
                            # Platform media download succeeded! Bypassing live scraping
                            scraping_used_as_fallback = False
                            if not cand_has_face:
                                fallback_reason = "platform_video_candidates_analyzed_no_valid_face"
                            else:
                                fallback_reason = None
                        elif REQUIRE_SYSTEM_MEDIA:
                            # Do NOT run fallback scraping
                            media_source_used = "none"
                            scraping_used_as_fallback = False
                            if not platform_media_sources:
                                fallback_reason = "no_grand_video_shortcode_found"
                                scrape_status = "NO_MEDIA_FOUND"
                                scrape_error = "No Platform video shortcode media found"
                            else:
                                fallback_reason = "platform_video_shortcode_media_resolution_failed"
                                scrape_status = "NO_MEDIA_FOUND"
                                scrape_error = "Platform video items were found, but Reel URL media resolution failed."
                        else:
                            # Fallback to existing live scraping
                            scraping_used_as_fallback = True
                            if not platform_media_sources:
                                fallback_reason = "no_grand_video_shortcode_found"
                            else:
                                fallback_reason = "platform_video_shortcode_media_resolution_failed"
                            media_source_used = "profile_scraping_fallback"
                            
                            for attempt in range(max_retries_per_account + 1):
                                attempts += 1
                                try:
                                    session_purpose = "profile_fallback"
                                    video_paths = await fetch_profile_videos(
                                        username=username,
                                        platform=platform,
                                        limit=videos_per_user,
                                        dest_dir=vid_dir,
                                        session=session,
                                        scrape_meta=scrape_meta
                                    )
                                    
                                    # Check if private or redirections/auth failures
                                    has_401 = (
                                        scrape_meta.get("http_401_seen")
                                        or scrape_meta.get("web_profile_info_status") in ("401", "unauthorized")
                                    )
                                    has_login_redirect = scrape_meta.get("login_redirect")
                                    
                                    if len(video_paths) > 0:
                                        if has_401 or has_login_redirect:
                                            scrape_status = "SUCCESS_WITH_AUTH_WARNING"
                                            scrape_error = "web_profile_info returned 401, but videos were extracted from reels/XHR."
                                        else:
                                            scrape_status = "SUCCESS"
                                            scrape_error = ""
                                    else:
                                        # Zero videos found
                                        if has_401 or has_login_redirect:
                                            if effective_auth_mode == "anonymous":
                                                scrape_status = "ANON_BLOCKED"
                                                scrape_error = "Anonymous scraping was blocked or Instagram returned a login redirect; videos were not analyzed."
                                            else:
                                                scrape_status = "AUTH_REQUIRED"
                                                scrape_error = "Instagram login/session required or expired."
                                        elif scrape_meta and scrape_meta.get("http_429_seen"):
                                            scrape_status = "RATE_LIMITED"
                                            scrape_error = "Scraper was rate limited (429)."
                                        else:
                                            # Zero downloaded paths — distinguish cause
                                            candidates_found = scrape_meta.get("video_candidates_found", 0) if scrape_meta else 0
                                            download_failures = scrape_meta.get("download_failed_count", 0) if scrape_meta else 0
                                            audio_missing = scrape_meta.get("audio_missing_count", 0) if scrape_meta else 0
                                            if candidates_found > 0:
                                                # URLs were found but downloads failed
                                                if audio_missing > 0 and download_failures == 0:
                                                    scrape_status = "VIDEOS_FOUND_AUDIO_MISSING"
                                                    ytdlp_note = ""
                                                    if scrape_meta and not scrape_meta.get("ytdlp_available", True):
                                                        ytdlp_note = " yt-dlp fallback unavailable."
                                                    scrape_error = f"Video URLs found ({candidates_found}) but audio missing from all downloads.{ytdlp_note}"
                                                else:
                                                    scrape_status = "VIDEOS_FOUND_DOWNLOAD_FAILED"
                                                    ytdlp_note = ""
                                                    if scrape_meta and not scrape_meta.get("ytdlp_available", True):
                                                        ytdlp_note = " yt-dlp fallback unavailable."
                                                    scrape_error = f"Video URLs found ({candidates_found}) but all downloads failed or were corrupt.{ytdlp_note}"
                                            else:
                                                scrape_status = "NO_PUBLIC_VIDEOS"
                                                scrape_error = "No video URLs or media candidates found on public profile."
                                    break  # Success
                                except Exception as e:
                                    logger.warning("Scraping @%s failed on attempt %d: %s", username, attempt, e)
                                    error_str = str(e)
                                    retry_count += 1
                                    progress["retry_count"] = retry_count
                                    
                                    # Determine root cause failure status
                                    failure_status = determine_scrape_failure_status(error_str, scrape_meta, effective_auth_mode)
                                    
                                    if failure_status == "RATE_LIMITED":
                                        rate_limit_count += 1
                                        progress["rate_limit_count"] = rate_limit_count
                                        scrape_status = "RETRY_PENDING"
                                        progress["status"] = f"rate_limit_backoff_attempt_{attempt}"
                                        await asyncio.sleep(retry_backoff_seconds)
                                        progress["status"] = "processing"
                                    else:
                                        await asyncio.sleep(2)
                                        
                                    scrape_status = failure_status
                                    scrape_error = error_str
                                
                        # Evaluate videos if successfully fetched
                        video_results = []
                        if scrape_status in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING") and video_paths:
                            for v_idx, vpath in enumerate(video_paths, 1):
                                try:
                                    if media_source_used == "platform_top_reel_shortcode" and best_cand and best_cand["vpath"] == vpath:
                                        face_res = best_cand["face_res"]
                                        audio_vf = best_cand["audio_vf"]
                                        video_classification = best_cand["video_classification"]
                                    else:
                                        # Run classification via pluggable interface
                                        from src.classifier.interface import classify_video
                                        res = classify_video(vpath)
                                        face_res = res["raw_results"]["face"]
                                        audio_vf = res["raw_results"]["audio"]
                                        video_classification = _build_video_classification_dict(res)
                                    
                                    vr = complete_video_result_schema({
                                        "video_url": f"url_reconstructed://{v_idx}",
                                        "local_path": vpath,
                                        "date": "recent",
                                        "duration_sec": float(audio_vf.total_chunks) if audio_vf else 0.0,
                                        "face_status": video_classification.get("face_status", "UNCLEAR"),
                                        "face_confidence": face_res.face_ratio if face_res else 0.0,
                                        "voice_status": video_classification.get("voice_status", "UNCLEAR"),
                                        "voice_confidence": video_classification.get("voice_confidence", 0.5),
                                        "voice_notes": video_classification.get("voice_notes", ""),
                                        "audio_classification": video_classification.get("audio_classification", "unclear"),
                                        "speech_detected": video_classification.get("speech_detected", False),
                                        "singing_music_detected": video_classification.get("singing_music_detected", False),
                                        "background_music_detected": video_classification.get("background_music_detected", False),
                                        "foreground_speech_detected": video_classification.get("foreground_speech_detected", False),
                                        "singer_or_external_voice_detected": video_classification.get("singer_or_external_voice_detected", False),
                                        "singing_ratio": video_classification.get("singing_ratio", 0.0),
                                        "vocal_music_ratio": video_classification.get("vocal_music_ratio", 0.0),
                                        "music_ratio": video_classification.get("music_ratio", 0.0),
                                        "speech_ratio": video_classification.get("speech_ratio", 0.0),
                                        "spoken_speech_confidence": video_classification.get("spoken_speech_confidence", 0.0),
                                        "speaker_match_status": video_classification.get("speaker_match_status", "NO_REFERENCE"),
                                        "lip_sync_status": video_classification.get("lip_sync_status", "UNCLEAR"),
                                        "active_speaker_status": video_classification.get("active_speaker_status", "UNCLEAR"),
                                        "lip_sync_score": face_res.lip_sync_score if face_res else 0.0,
                                        "face_detector_has_face": face_res.face_detector_has_face if face_res else False,
                                        "face_detector_ratio": face_res.face_detector_ratio if face_res else 0.0,
                                        "face_landmarks_available": face_res.face_landmarks_available if face_res else False,
                                        "face_landmark_frame_count": face_res.face_landmark_frame_count if face_res else 0,
                                        "speech_pann_thresh": PipelineConfig.speech_pann_thresh,
                                        "music_pann_thresh": PipelineConfig.music_pann_thresh,
                                        "audio_status": getattr(audio_vf, "audio_status", "AUDIO_OK") if audio_vf else "NO_AUDIO",
                                        "evidence": getattr(audio_vf, "evidence", "") if audio_vf else "Corrupted or missing audio.",
                                        "landmark_crop_attempted": getattr(face_res, "landmark_crop_attempted", False) if face_res else False,
                                        "landmark_crop_success_frames": getattr(face_res, "landmark_crop_success_frames", 0) if face_res else 0,
                                        "landmark_full_frame_fallback_frames": getattr(face_res, "landmark_full_frame_fallback_frames", 0) if face_res else 0,
                                        "landmark_failed_frames": getattr(face_res, "landmark_failed_frames", 0) if face_res else 0,
                                        "landmark_frames": getattr(face_res, "landmark_frames", 0) if face_res else 0,
                                        "landmark_required_frames": getattr(face_res, "landmark_required_frames", 0) if face_res else 0,
                                        "frames_with_face": face_res.frames_with_face if face_res else 0,
                                        "total_frames": face_res.total_frames if face_res else 60,
                                        "face_ratio": face_res.face_ratio if face_res else 0.0,
                                        "multiple_faces_inconsistent": face_res.multiple_faces_inconsistent if face_res else False,
                                        "has_audio": (audio_vf.audio_status != "NO_AUDIO_TRACK") if audio_vf else True,
                                        "is_static_face": face_res.is_static_face if face_res else False,
                                        "mean_speech": getattr(audio_vf, "mean_speech_score", 0.0) if audio_vf else 0.0,
                                        "video_duration_sec": float(audio_vf.total_chunks) if audio_vf else 0.0,
                                        "yolo_frames_with_face": getattr(face_res, "yolo_frames_with_face", 0) if face_res else 0,
                                        "yolo_face_ratio": getattr(face_res, "yolo_face_ratio", 0.0) if face_res else 0.0,
                                        "landmark_valid_frames": getattr(face_res, "landmark_valid_frames", 0) if face_res else 0,
                                        "validated_face_frames": getattr(face_res, "validated_face_frames", 0) if face_res else 0,
                                        "validated_face_ratio": getattr(face_res, "validated_face_ratio", 0.0) if face_res else 0.0,
                                        "face_validation_status": getattr(face_res, "face_validation_status", "RAW_ONLY") if face_res else "RAW_ONLY",
                                        "speech_chunks": video_classification.get("speech_chunks", 0),
                                        "total_chunks": video_classification.get("total_chunks", 0),
                                        "mean_vad_ratio": video_classification.get("mean_vad_ratio", 0.0),
                                        "vad_score": video_classification.get("vad_score", 0.0),
                                        "face_first_pass_frames_with_face": getattr(face_res, "face_first_pass_frames_with_face", 0) if face_res else 0,
                                        "face_first_pass_total_frames": getattr(face_res, "face_first_pass_total_frames", 60) if face_res else 60,
                                        "face_second_pass_attempted": getattr(face_res, "face_second_pass_attempted", False) if face_res else False,
                                        "face_second_pass_frames_with_face": getattr(face_res, "face_second_pass_frames_with_face", 0) if face_res else 0,
                                        "face_second_pass_regions_used": getattr(face_res, "face_second_pass_regions_used", []) if face_res else [],
                                        "face_second_pass_success": getattr(face_res, "face_second_pass_success", False) if face_res else False,
                                        "face_detection_contact_sheet_path": getattr(face_res, "face_detection_contact_sheet_path", "") if face_res else "",
                                        "first_pass_face_ratio": getattr(face_res, "first_pass_face_ratio", 0.0) if face_res else 0.0,
                                        "second_pass_face_ratio": getattr(face_res, "second_pass_face_ratio", 0.0) if face_res else 0.0
                                    })
                                    video_results.append(vr)
                                    stats["videos_processed"] = stats.get("videos_processed", 0) + 1
                                    # Early exit check
                                    if enable_early_exit and campaign_decision_focus != "BALANCED":
                                        is_early_exit = False
                                        exit_reason = ""
                                        v_face_status = vr.get("face_status", "UNCLEAR")
                                        v_voice_status = vr.get("voice_status", "UNCLEAR")
                                        v_lip_sync_score = vr.get("lip_sync_score", -1.0)
                                        v_speech_ratio = vr.get("speech_ratio", 0.0)
                                        v_mean_speech = vr.get("mean_speech", 0.0)
                                        v_audio_validation_status = _compute_audio_validation_status(vr, v_face_status)
                                        
                                        focus_upper = campaign_decision_focus.upper()
                                        if focus_upper == "FACE_FIRST":
                                            if v_face_status == "FACE_PRESENT" and v_lip_sync_score >= 0.6:
                                                is_early_exit = True
                                                exit_reason = f"FACE_PRESENT with lip_sync_score={v_lip_sync_score:.3f} >= 0.6"
                                        elif focus_upper == "VOICE_FIRST":
                                            is_clear_speech_strong = (
                                                v_audio_validation_status == "CLEAR_SPEECH" and 
                                                v_speech_ratio >= 0.4 and 
                                                v_mean_speech >= 0.15
                                            )
                                            if v_voice_status == "OWN_VOICE" or is_clear_speech_strong:
                                                is_early_exit = True
                                                exit_reason = f"voice_status={v_voice_status} or CLEAR_SPEECH with strong speech metrics"
                                        elif focus_upper == "STRICT_FACE_AND_VOICE":
                                            if v_face_status == "FACE_PRESENT" and v_voice_status in ("OWN_VOICE", "LIKELY_OWN_VOICE"):
                                                is_early_exit = True
                                                exit_reason = f"FACE_PRESENT and voice_status={v_voice_status}"
                                                
                                        if is_early_exit:
                                            video_id = os.path.splitext(os.path.basename(vpath))[0]
                                            exit_log = f"EARLY_EXIT account={username} focus={campaign_decision_focus} video_id={video_id} reason={exit_reason}"
                                            logger.info(exit_log)
                                            print(exit_log)
                                            
                                            total_vids = len(video_paths)
                                            skipped_count = total_vids - v_idx
                                            stats["videos_skipped_due_to_early_exit"] = stats.get("videos_skipped_due_to_early_exit", 0) + max(0, skipped_count)
                                            break
                                except Exception as e:
                                    logger.error("Pipeline error on @%s video %d: %s", username, v_idx, e)
                                finally:
                                    # Clean up local video file immediately
                                    if os.path.exists(vpath):
                                        try:
                                            os.remove(vpath)
                                        except Exception:
                                            pass
                                            
                        # Clean up temp folder
                        try:
                            shutil.rmtree(vid_dir, ignore_errors=True)
                        except Exception:
                            pass
                            
                        # Aggregate
                        rep = classify_account_aggregated(
                            platform=platform,
                            username=username,
                            profile_url=profile_url,
                            video_results=video_results,
                            scrape_status=scrape_status,
                            scrape_error=scrape_error,
                            scrape_attempts=attempts,
                            analysis_mode="live_scraping",
                            campaign_decision_focus=campaign_decision_focus,
                            influencer_id=inf.get("influencer_id"),
                            influencer_name=inf.get("influencer_name")
                        )
                    except Exception as acct_exc:
                        from src.shared.safe_logger import sanitize
                        sanitized_exc = sanitize(str(acct_exc))
                        logger.exception("Account-level error on @%s: %s", username, sanitized_exc)
                        
                        failure_status = determine_scrape_failure_status(str(acct_exc), scrape_meta, effective_auth_mode)
                        if failure_status == "BROWSER_CRASH":
                            scrape_status_val = "BROWSER_CRASH"
                        elif failure_status == "RATE_LIMITED":
                            scrape_status_val = "RATE_LIMITED"
                        elif failure_status == "CDN_EXPIRED":
                            scrape_status_val = "CDN_EXPIRED"
                        elif failure_status == "ANON_BLOCKED":
                            scrape_status_val = "ANON_BLOCKED"
                        else:
                            scrape_status_val = "PIPELINE_ERROR"
                            
                        rep = default_classification_result(
                            platform=platform,
                            username=username,
                            profile_url=profile_url,
                            scrape_status=scrape_status_val,
                            scrape_error=sanitized_exc,
                            analysis_mode="live_scraping",
                            campaign_decision_focus=campaign_decision_focus,
                            influencer_id=inf.get("influencer_id"),
                            influencer_name=inf.get("influencer_name")
                        )
                    finally:
                        # ALWAYS write exactly one row per account
                        if rep is None:
                            rep = default_classification_result(
                                platform=platform,
                                username=username,
                                profile_url=profile_url,
                                scrape_status="PIPELINE_ERROR",
                                scrape_error="Unknown error — no result produced.",
                                analysis_mode="live_scraping",
                                campaign_decision_focus=campaign_decision_focus,
                                influencer_id=inf.get("influencer_id"),
                                influencer_name=inf.get("influencer_name")
                            )
                        if "model_evidence_json" not in rep or not isinstance(rep["model_evidence_json"], dict):
                            rep["model_evidence_json"] = {}
                        rep["model_evidence_json"]["scrape_meta"] = scrape_meta
                        
                        # Set media source diagnostics on rep
                        rep["platform_media_discovery_attempted"] = platform_media_discovery_attempted
                        rep["platform_top_reels_count"] = platform_top_reels_count
                        rep["platform_top_reel_shortcode_candidates_found"] = platform_top_reel_shortcode_candidates_found
                        rep["platform_top_reel_downloadable_media_found"] = platform_top_reel_downloadable_media_found
                        rep["platform_top_reel_pcloud_eligible_found"] = platform_top_reel_pcloud_eligible_found
                        rep["top_posts_ignored_count"] = top_posts_ignored_count
                        rep["all_ignored_count"] = all_ignored_count
                        rep["platform_all_items_count"] = platform_all_items_count
                        rep["platform_all_video_candidates_count"] = platform_all_video_candidates_count
                        rep["all_video_fallback_used"] = all_video_fallback_used
                        rep["all_video_fallback_reason"] = all_video_fallback_reason
                        rep["platform_media_endpoint_used"] = platform_media_endpoint_used
                        rep["platform_media_raw_keys"] = platform_media_raw_keys
                        rep["pcloud_attempted"] = pcloud_attempted
                        rep["pcloud_success"] = pcloud_success
                        rep["pcloud_error"] = pcloud_error
                        rep["media_source_priority"] = media_source_priority
                        rep["media_source_used"] = media_source_used
                        rep["scraping_used_as_fallback"] = scraping_used_as_fallback
                        rep["fallback_reason"] = fallback_reason
                        rep["platform_top_reel_url_resolution_attempted"] = platform_top_reel_url_resolution_attempted
                        rep["platform_top_reel_url_resolution_success"] = platform_top_reel_url_resolution_success
                        rep["media_source_endpoint_type"] = media_source_endpoint_type
                        
                        # New unified diagnostics
                        rep["platform_video_collections_scanned"] = platform_video_collections_scanned
                        rep["platform_video_candidates_found"] = platform_video_candidates_found
                        rep["platform_video_candidates_by_collection"] = platform_video_candidates_by_collection
                        rep["platform_video_fallback_used"] = platform_video_fallback_used
                        rep["platform_video_reject_reasons"] = platform_video_reject_reasons
                        rep["platform_profile_data_available"] = platform_profile_data_available
                        
                        # Set the new diagnostics metadata fields on rep
                        if best_cand:
                            rep["selected_reel_index"] = best_cand["index"]
                            rep["selected_reel_shortcode_present"] = best_cand["shortcode_present"]
                            rep["selected_reel_reason"] = best_cand["reason"]
                            rep["source_collection"] = best_cand.get("source_collection", "top_reels")
                            rep["platform_url_type"] = best_cand.get("platform_url_type", "instagram_reel")
                            rep["candidate_source_path"] = best_cand.get("candidate_source_path", "")
                            
                            url_method = "direct_api_url"
                            if best_cand.get("platform") == "TikTok" and "@" in best_cand.get("platform_url", ""):
                                url_method = "tiktok_reconstructed_from_video_id"
                            elif best_cand.get("platform") == "Instagram" and "/reel/" in best_cand.get("platform_url", ""):
                                url_method = "instagram_reel_shortcode_normalization"
                            rep["url_construction_method"] = url_method
                            
                            face_res = best_cand["face_res"]
                            if face_res:
                                rep["face_first_pass_frames_with_face"] = getattr(face_res, "face_first_pass_frames_with_face", 0)
                                rep["face_first_pass_total_frames"] = getattr(face_res, "face_first_pass_total_frames", 60)
                                rep["face_second_pass_attempted"] = getattr(face_res, "face_second_pass_attempted", False)
                                rep["face_second_pass_frames_with_face"] = getattr(face_res, "face_second_pass_frames_with_face", 0)
                                rep["face_second_pass_regions_used"] = getattr(face_res, "face_second_pass_regions_used", [])
                                rep["face_second_pass_success"] = getattr(face_res, "face_second_pass_success", False)
                                rep["face_detection_contact_sheet_path"] = getattr(face_res, "face_detection_contact_sheet_path", "")
                                rep["first_pass_face_ratio"] = getattr(face_res, "first_pass_face_ratio", 0.0)
                                rep["second_pass_face_ratio"] = getattr(face_res, "second_pass_face_ratio", 0.0)
                            else:
                                rep["face_first_pass_frames_with_face"] = 0
                                rep["face_first_pass_total_frames"] = 60
                                rep["face_second_pass_attempted"] = False
                                rep["face_second_pass_frames_with_face"] = 0
                                rep["face_second_pass_regions_used"] = []
                                rep["face_second_pass_success"] = False
                                rep["face_detection_contact_sheet_path"] = ""
                                rep["first_pass_face_ratio"] = 0.0
                                rep["second_pass_face_ratio"] = 0.0
                        else:
                            rep["selected_reel_index"] = None
                            rep["selected_reel_shortcode_present"] = False
                            rep["selected_reel_reason"] = None
                            
                            sheet_path = ""
                            if video_results:
                                for vr in video_results:
                                    if vr.get("face_detection_contact_sheet_path"):
                                        sheet_path = vr.get("face_detection_contact_sheet_path")
                                        break
                            rep["face_first_pass_frames_with_face"] = 0
                            rep["face_first_pass_total_frames"] = 60
                            rep["face_second_pass_attempted"] = False
                            rep["face_second_pass_frames_with_face"] = 0
                            rep["face_second_pass_regions_used"] = []
                            rep["face_second_pass_success"] = False
                            rep["face_detection_contact_sheet_path"] = sheet_path
                            rep["first_pass_face_ratio"] = 0.0
                            rep["second_pass_face_ratio"] = 0.0
                        
                        # Build candidates_diagnostics for drawer
                        c_diags = []
                        for c in candidates_evaluated:
                            face_res_c = c.get("face_res")
                            audio_vf_c = c.get("audio_vf")
                            video_classification_c = c.get("video_classification") or {}
                            
                            c_idx = c.get("index")
                            media_src = c.get("media_source_used_candidate") or "platform_top_reel_shortcode"
                            dl_success = c.get("vpath") is not None
                            
                            s_ratio = audio_vf_c.speech_ratio if audio_vf_c else 0.0
                            
                            first_p = face_res_c.face_first_pass_frames_with_face if face_res_c else 0
                            second_p = face_res_c.face_second_pass_frames_with_face if face_res_c else 0
                            face_cand_frames = max(first_p, second_p)
                            
                            val_frames = face_res_c.validated_face_frames if face_res_c else 0
                            
                            c_face_status = video_classification_c.get("face_status", "UNCLEAR")
                            c_voice_status = video_classification_c.get("voice_status", "UNCLEAR")
                            c_audio_validation_status = _compute_audio_validation_status(c, c_face_status) if face_res_c else "UNKNOWN"
                            
                            c_metrics = {
                                "validated_face_ratio": face_res_c.validated_face_ratio if face_res_c else 0.0,
                                "lip_sync_score": face_res_c.lip_sync_score if face_res_c else -1.0
                            }
                            f_score = compute_face_score(c_face_status, c_metrics)
                            v_score = compute_voice_score(c_voice_status, c_audio_validation_status, c_metrics)
                            evidence_score = round(f_score * 3.0 + v_score * 2.0, 1)
                            
                            sel_reason = ""
                            if best_cand and best_cand["index"] == c_idx:
                                sel_reason = "Selected: Best performing candidate"
                            else:
                                if not dl_success:
                                    sel_reason = c.get("reason", "Download failed")
                                else:
                                    sel_reason = f"Not selected (Rank {c.get('rank')}, face_present={_has_face(face_res_c)}, voice_status={c_voice_status})"
                            
                            c_diags.append({
                                "candidate_index": c_idx,
                                "media_source": media_src,
                                "download_success": dl_success,
                                "speech_ratio": s_ratio,
                                "face_candidate_frames": face_cand_frames,
                                "validated_face_frames": val_frames,
                                "evidence_score": evidence_score,
                                "selected_reason": sel_reason
                            })
                        rep["candidates_diagnostics"] = c_diags
                        
                        results.append(rep)
                        completed_keys.add(f"{platform}:{username}")
                        _update_stats_from_result(stats, rep)
                        _update_progress_from_results(progress, results, stats, original_influencers, orig_idx, batch_size, t_start, start_index)
                        
                        # Track auth failures and rolling window
                        is_auth_failure = rep.get("scrape_status") in ("AUTH_REQUIRED", "LOGIN_REQUIRED", "ANON_BLOCKED")
                        
                        if is_auth_failure:
                            if effective_auth_mode == "session":
                                consecutive_auth_failures += 1
                                auth_failures_window.append(1)
                            else:
                                consecutive_auth_failures = 0
                                auth_failures_window.append(0)
                            progress["last_auth_error"] = rep.get("scrape_error") or "Instagram login/session required or expired."
                        else:
                            consecutive_auth_failures = 0
                            auth_failures_window.append(0)

                        if len(auth_failures_window) > 10:
                            auth_failures_window.pop(0)

                        progress["consecutive_auth_failures"] = consecutive_auth_failures
                        status_val = rep.get("scrape_status")
                        if status_val == "LOGIN_REQUIRED":
                            progress["login_required_count"] = progress.get("login_required_count", 0) + 1
                        elif status_val == "AUTH_REQUIRED":
                            progress["auth_required_count"] = progress.get("auth_required_count", 0) + 1
                        elif status_val == "ANON_BLOCKED":
                            progress["anon_blocked_count"] = progress.get("anon_blocked_count", 0) + 1
                        elif status_val == "RATE_LIMITED":
                            progress["rate_limited_count"] = progress.get("rate_limited_count", 0) + 1
                        elif status_val == "CDN_EXPIRED":
                            progress["cdn_expired_count"] = progress.get("cdn_expired_count", 0) + 1
                        elif status_val == "BROWSER_CRASH":
                            progress["browser_crash_count"] = progress.get("browser_crash_count", 0) + 1
                        elif status_val == "SUCCESS_WITH_AUTH_WARNING":
                            progress["success_with_auth_warning_count"] = progress.get("success_with_auth_warning_count", 0) + 1

                        # Update streaks & preflight status
                        scrape_status = rep.get("scrape_status", "")
                        num_videos = rep.get("processed_video_count", 0)

                        if num_videos > 0 and not first_successful_video_account:
                            first_successful_video_account = username
                            progress["first_successful_video_account"] = username
                            scraper_preflight_passed = True
                            progress["scraper_preflight_passed"] = True

                        # Update ANON_BLOCKED streak
                        if scrape_status == "ANON_BLOCKED":
                            anon_blocked_streak += 1
                        elif scrape_status in ("SUCCESS", "SUCCESS_WITH_AUTH_WARNING") or num_videos > 0:
                            anon_blocked_streak = 0
                        else:
                            # Transient statuses (RATE_LIMITED, CDN_EXPIRED, BROWSER_CRASH)
                            # are neutral and do not affect the ANON_BLOCKED streak (neither increment nor reset).
                            # Other non-blocking failure statuses are also neutral.
                            pass

                        # Zero video with block/redirect/401 is tracked for zero_video_streak
                        has_block_indicator = (
                            scrape_status == "ANON_BLOCKED"
                            or (rep.get("scrape_error") and ("login" in str(rep.get("scrape_error")).lower() or "401" in str(rep.get("scrape_error")).lower()))
                        )
                        if num_videos == 0 and has_block_indicator:
                            zero_video_streak += 1
                        elif num_videos > 0:
                            zero_video_streak = 0

                        progress["anon_blocked_streak"] = anon_blocked_streak
                        progress["zero_video_streak"] = zero_video_streak
                        if rep.get("scrape_error"):
                            progress["last_scraper_error"] = str(rep.get("scrape_error"))

                        # Check for early stop trigger: halt batch ONLY after 5 consecutive ANON_BLOCKED events
                        if anon_blocked_streak >= 5:
                            logger.error("Scraper early stop triggered: 5 consecutive ANON_BLOCKED events encountered. Stopping batch run.")
                            progress["early_stop_reason"] = "ANON_BLOCKED"
                            progress["status"] = "stopped_early"
                            progress["done"] = True
                            progress["estimated_remaining_time"] = 0
                            save_run_progress(run_id, progress, results, stats)
                            
                            # Write Excel results
                            excel_file = os.path.join(run_dir, "Classification_Task_Results.xlsx")
                            write_classification_results(excel_file, results, stats)
                            break

                        # If we completed the first 5 accounts without triggering early stop, preflight is passed
                        if orig_idx - start_index >= 4 and not scraper_preflight_passed:
                            scraper_preflight_passed = True
                            progress["scraper_preflight_passed"] = True

                        save_run_progress(run_id, progress, results, stats)

                        # Auto-pause check
                        auth_fail_rate = 0.0
                        if len(auth_failures_window) > 0:
                            auth_fail_rate = sum(auth_failures_window) / len(auth_failures_window)
                        
                        should_pause = False
                        if effective_auth_mode == "session":
                            should_pause = (
                                consecutive_auth_failures >= 3
                                or (len(auth_failures_window) >= 10 and auth_fail_rate >= 0.50)
                            )
                        if should_pause:
                            logger.warning("Auto-Pause triggered! Consecutive auth failures: %d, rate: %.1f%%. Pausing run.",
                                           consecutive_auth_failures, auth_fail_rate * 100)
                            progress["status"] = "PAUSED_AUTH_REQUIRED"
                            progress["auth_required"] = True
                            progress["done"] = True
                            progress["estimated_remaining_time"] = 0
                            save_run_progress(run_id, progress, results, stats)
                            break

            except WarmupPauseRequired as wpr:
                logger.error("Instagram login redirect detected during warmup. Pause run.")
                progress["status"] = "PAUSED_AUTH_REQUIRED"
                progress["auth_required"] = True
                progress["last_auth_error"] = str(wpr)
                save_run_progress(run_id, progress, results, stats)
                
                excel_file = os.path.join(run_dir, "Classification_Task_Results.xlsx")
                write_classification_results(excel_file, results, stats)
                
                progress["done"] = True
                progress["estimated_remaining_time"] = 0
                save_run_progress(run_id, progress, results, stats)
            finally:
                await exit_stack.aclose()

        # 3. Finalize run
        elapsed_total = time.time() - t_start
        processed_accounts = len(results) - start_index
        avg_acct_time = (elapsed_total / processed_accounts) if processed_accounts > 0 else 0.0
        
        vids_processed = stats.get("videos_processed", 0)
        avg_vid_time = (elapsed_total / vids_processed) if vids_processed > 0 else 0.0
        
        stats["avg_processing_time_per_account"] = avg_acct_time
        stats["avg_processing_time_per_video"] = avg_vid_time
        
        # Log run summary
        summary_log = (
            f"RUN_SUMMARY run_id={run_id} "
            f"avg_processing_time_per_account={avg_acct_time:.2f}s "
            f"avg_processing_time_per_video={avg_vid_time:.2f}s "
            f"videos_processed={vids_processed} "
            f"videos_skipped_due_to_early_exit={stats.get('videos_skipped_due_to_early_exit', 0)} "
            f"scraper_failure_count={stats.get('scraper_failure_count', 0)} "
            f"audio_missing_count={stats.get('audio_missing_count', 0)} "
            f"manual_review_count={stats.get('manual_review_count', 0)}"
        )
        logger.info(summary_log)
        print(summary_log)

        if progress["status"] not in ("PAUSED_AUTH_REQUIRED", "SCRAPER_BLOCKED_ANON", "stopped_early"):
            progress["status"] = "completed"
            progress["done"] = True
            progress["estimated_remaining_time"] = 0
            save_run_progress(run_id, progress, results, stats)
        
        # Write Excel results on completion
        excel_file_path = os.path.join(run_dir, "Classification_Task_Results.xlsx")
        try:
            write_classification_results(excel_file_path, results, stats)
        except Exception as e:
            logger.error("Failed to write final Excel results: %s", e)

        # Copy the final report to the workspace root for convenient access
        if os.path.exists(excel_file_path):
            try:
                shutil.copy(excel_file_path, "Classification_Task_Results.xlsx")
                logger.info("Copied final report to root Classification_Task_Results.xlsx")
            except Exception as e:
                logger.error("Failed to copy final Excel to workspace root: %s", e)
                
    except Exception as exc:
        logger.exception("Unexpected classification task crash: %s", exc)
        progress["status"] = "failed"
        progress["done"] = True
        progress["scrape_error"] = str(exc)
        save_run_progress(run_id, progress, results, stats)

