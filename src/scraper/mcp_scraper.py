"""
batch/mcp_scraper.py
====================
Stealthy video scraper using Scrapling's Python API.

Uses AsyncStealthySession with real Chrome, XHR capture, and page
automation to extract video URLs from Instagram, TikTok, and Snapchat
public profiles.

For Instagram (which requires login), set the CHROME_USER_DATA env var
to your Chrome profile path so that existing session cookies are reused.
No passwords are stored in code — it reuses your browser's active session.

    Windows default: %LOCALAPPDATA%\\Google\\Chrome\\User Data
    set CHROME_USER_DATA=C:\\Users\\YourName\\AppData\\Local\\Google\\Chrome\\User Data

Compliance
----------
- Only fetches publicly accessible pages where permitted
- Respects rate limits (configurable delay between requests)
- Does not collect private or login-gated content (unless browser has cookies)
- Does not store any social media credentials
- Failed/blocked profiles are returned for logging
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

RATE_LIMIT_DELAY = float(os.getenv("SCRAPE_RATE_LIMIT", "5.0"))

# If set, Scrapling will reuse cookies from this Chrome profile.
# This lets Instagram/etc. see your existing logged-in session.
CHROME_USER_DATA = os.getenv("CHROME_USER_DATA", "")

VIDEO_CSS_SELECTORS = {
    "instagram": "video[src], video source[src], meta[property='og:video']",
    "tiktok": "video[src], video source[src]",
    "snapchat": "video[src], video source[src]",
}

# XHR capture pattern — catches video API calls and direct video URLs.
# Must be broad enough to catch /api/graphql and /api/v1/users/web_profile_info
# which contain video URLs even on login-redirect pages.
XHR_CAPTURE_PATTERN = (
    r".*\.(mp4|webm|m3u8).*"
    r"|.*video_url.*"
    r"|.*video_versions.*"
    r"|.*/api/.*"                  # all /api/ endpoints (graphql, clips, web_profile_info, etc.)
    r"|.*graphql.*"                # GraphQL queries (may not live under /api/)
    r"|.*/api/post/item_list.*"
    r"|.*tiktokcdn.*"
    r"|.*cdninstagram.*"
)

CDN_PATTERNS = [
    re.compile(r"https?://[^\s\"']+\.cdninstagram\.com/[^\s\"']+\.mp4[^\s\"']*", re.IGNORECASE),
    re.compile(r"https?://[^\s\"']+tiktokcdn[^\s\"']+\.mp4[^\s\"']*", re.IGNORECASE),
    re.compile(r"https?://[^\s\"']+tiktokv[^\s\"']+\.mp4[^\s\"']*", re.IGNORECASE),
    re.compile(r"https?://[^\s\"']+sc-cdn\.net/[^\s\"']+\.mp4[^\s\"']*", re.IGNORECASE),
    re.compile(r"https?://[^\s\"']+snap[^\s\"']+\.mp4[^\s\"']*", re.IGNORECASE),
    re.compile(r"https?://[^\s\"']+\.mp4[^\s\"']*", re.IGNORECASE),
]

VIDEO_URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+\.(mp4|webm|m3u8)", re.IGNORECASE)

# JSON-embedded video URL patterns (Instagram API responses)
JSON_VIDEO_PATTERNS = [
    re.compile(r'"video_url"\s*:\s*"(https?://[^"]+)"'),
    re.compile(r'"video_versions"\s*:\s*\[.*?"url"\s*:\s*"(https?://[^"]+)"'),
    re.compile(r'"playAddr"\s*:\s*"(https?://[^"]+)"'),
    re.compile(r'"downloadAddr"\s*:\s*"(https?://[^"]+)"'),
]

# ---------------------------------------------------------------------------
# DASH audio extraction — deep multi-layer decoder
# ---------------------------------------------------------------------------

# Multiple patterns for Instagram DASH manifests in different response formats
DASH_MANIFEST_PATTERNS = [
    # Standard JSON key — greedy match to handle escaped content
    re.compile(r'"video_dash_manifest"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL),
    # dash_info variant
    re.compile(r'"dash_info"\s*:\s*\{[^}]*"video_dash_manifest"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL),
    # Broader fallback: look for MPD XML content directly
    re.compile(r'(<MPD[^>]*>.*?</MPD>)', re.DOTALL | re.IGNORECASE),
]

# Pattern for audio URLs in any text
AUDIO_URL_PATTERN = re.compile(
    r'https?://[^\s"\'<>]+?(?:audio[^\s"\'<>]*\.(?:mp4|m4a)|\.(?:m4a))[^\s"\'<>]*',
    re.IGNORECASE,
)


def _deep_unescape(text: str) -> str:
    """Multi-layer unescape for Instagram's nested JSON/HTML/unicode encoding.

    Instagram API responses often have 2-3 levels of escaping:
    - JSON string escaping: \\/ \\n \\" \\u0026
    - HTML entity escaping: &amp; &lt; &gt;
    - Sometimes double-escaped: \\\\u0026 becomes \\u0026 after first pass
    """
    import html as html_mod

    result = text

    # Layer 1: JSON unicode escapes (most common in Instagram)
    result = result.replace("\\u0026", "&")
    result = result.replace("\\u003c", "<").replace("\\u003C", "<")
    result = result.replace("\\u003e", ">").replace("\\u003E", ">")
    result = result.replace("\\u0022", '"')
    result = result.replace("\\u002F", "/").replace("\\u002f", "/")

    # Layer 2: JSON string escapes
    result = result.replace("\\/", "/")
    result = result.replace("\\n", "\n").replace("\\t", "\t")
    result = result.replace('\\"', '"')
    result = result.replace("\\\\", "\\")

    # Layer 3: HTML entities
    result = html_mod.unescape(result)

    # Layer 4: If there are still escaped sequences, do another pass
    if "\\u00" in result or "\\u003" in result:
        result = result.replace("\\u0026", "&")
        result = result.replace("\\u003c", "<").replace("\\u003C", "<")
        result = result.replace("\\u003e", ">").replace("\\u003E", ">")
        result = result.replace("\\/", "/")

    return result


def _extract_mpd_audio_urls(mpd_xml: str) -> List[str]:
    """Parse a DASH MPD XML string and extract audio stream BaseURLs."""
    audio_urls: List[str] = []

    # Clean up the XML — remove any leading/trailing junk
    mpd_xml = mpd_xml.strip()
    if not mpd_xml.startswith("<"):
        # Try to find the MPD start
        idx = mpd_xml.find("<MPD")
        if idx == -1:
            idx = mpd_xml.find("<mpd")
        if idx >= 0:
            mpd_xml = mpd_xml[idx:]

    try:
        root = ET.fromstring(mpd_xml)
    except ET.ParseError as e:
        verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
        if verbose_debug:
            print(f"[DASH DEBUG] XML parse failed: {e}")
        # Try with additional cleanup
        mpd_xml = re.sub(r'&(?!amp;|lt;|gt;|quot;|apos;)', '&amp;', mpd_xml)
        try:
            root = ET.fromstring(mpd_xml)
        except ET.ParseError:
            return audio_urls

    # Detect namespace
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    video_count = 0
    audio_count = 0

    for adaptation in root.iter(f"{ns}AdaptationSet"):
        mime = adaptation.get("mimeType", "").lower()
        content_type = adaptation.get("contentType", "").lower()
        # Also check Representation-level mimeType
        is_audio = "audio" in mime or "audio" in content_type
        is_video = "video" in mime or "video" in content_type

        for rep in adaptation.iter(f"{ns}Representation"):
            rep_mime = rep.get("mimeType", "").lower()
            rep_is_audio = is_audio or "audio" in rep_mime
            rep_is_video = is_video or "video" in rep_mime

            for base_url_el in rep.iter(f"{ns}BaseURL"):
                url = (base_url_el.text or "").strip()
                if not url:
                    continue
                url = _clean_video_url(url)
                if rep_is_audio and url.startswith("http"):
                    audio_urls.append(url)
                    audio_count += 1
                elif rep_is_video:
                    video_count += 1

    # Also scan for audio-looking URLs in BaseURL elements without AdaptationSet context
    if not audio_urls:
        for base_url_el in root.iter(f"{ns}BaseURL"):
            url = (base_url_el.text or "").strip()
            if url and "audio" in url.lower() and url.startswith("http"):
                audio_urls.append(_clean_video_url(url))

    verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
    if verbose_debug:
        print(f"[DASH DEBUG] MPD parsed: video_representations={video_count} audio_representations={audio_count} audio_urls={len(audio_urls)}")

    return audio_urls


def _extract_dash_audio_urls_deep(text: str) -> Tuple[List[str], int]:
    """Deep extraction of audio URLs from Instagram API responses.

    Uses multiple strategies:
    1. JSON-aware parsing to find video_dash_manifest fields
    2. Regex-based manifest extraction with multi-layer unescaping
    3. Direct audio URL pattern matching

    Returns (audio_urls, manifest_count) for debug logging.
    """
    audio_urls: List[str] = []
    seen: set = set()
    manifest_count = 0

    # --- Strategy 1: Try JSON parsing for nested GraphQL structures ---
    try:
        import json as json_mod
        data = json_mod.loads(text)
        manifests = _find_dash_manifests_in_json(data)
        for raw_mpd in manifests:
            manifest_count += 1
            decoded = _deep_unescape(raw_mpd)
            urls = _extract_mpd_audio_urls(decoded)
            for u in urls:
                if u not in seen:
                    seen.add(u)
                    audio_urls.append(u)
    except (ValueError, TypeError):
        pass  # Not valid JSON — try regex

    # --- Strategy 2: Regex-based manifest extraction ---
    if not audio_urls:
        for pattern in DASH_MANIFEST_PATTERNS:
            for match in pattern.finditer(text):
                raw_mpd = match.group(1)
                manifest_count += 1

                # Multi-pass decoding
                decoded = _deep_unescape(raw_mpd)

                # If it looks like XML, parse it
                if "<MPD" in decoded or "<mpd" in decoded or "<Period" in decoded:
                    urls = _extract_mpd_audio_urls(decoded)
                    for u in urls:
                        if u not in seen:
                            seen.add(u)
                            audio_urls.append(u)

    # --- Strategy 3: Deep unescape the full text and search again ---
    if not audio_urls and manifest_count == 0:
        fully_decoded = _deep_unescape(text)
        # Look for MPD content in the decoded text
        mpd_matches = re.findall(r'<MPD[^>]*>.*?</MPD>', fully_decoded, re.DOTALL | re.IGNORECASE)
        for mpd_xml in mpd_matches:
            manifest_count += 1
            urls = _extract_mpd_audio_urls(mpd_xml)
            for u in urls:
                if u not in seen:
                    seen.add(u)
                    audio_urls.append(u)

    # --- Strategy 4: Direct audio URL pattern matching as last resort ---
    if not audio_urls:
        decoded_text = _deep_unescape(text)
        for match in AUDIO_URL_PATTERN.finditer(decoded_text):
            url = _clean_video_url(match.group(0))
            if url not in seen:
                seen.add(url)
                audio_urls.append(url)

    return audio_urls, manifest_count


def _find_dash_manifests_in_json(obj, depth: int = 0) -> List[str]:
    """Recursively search a parsed JSON object for video_dash_manifest values."""
    manifests: List[str] = []
    if depth > 20:  # prevent infinite recursion
        return manifests

    if isinstance(obj, dict):
        for key, val in obj.items():
            if key == "video_dash_manifest" and isinstance(val, str) and val:
                manifests.append(val)
            elif key == "dash_info" and isinstance(val, dict):
                inner = val.get("video_dash_manifest", "")
                if inner:
                    manifests.append(inner)
            else:
                manifests.extend(_find_dash_manifests_in_json(val, depth + 1))
    elif isinstance(obj, list):
        for item in obj:
            manifests.extend(_find_dash_manifests_in_json(item, depth + 1))

    return manifests


def _find_video_candidates_in_json(obj, depth: int = 0) -> List[Dict[str, Any]]:
    """Recursively search a parsed JSON object for video URLs and their metadata."""
    candidates: List[Dict[str, Any]] = []
    if depth > 20:  # prevent infinite recursion
        return candidates

    if isinstance(obj, dict):
        # 1. Instagram video_versions list
        if "video_versions" in obj and isinstance(obj["video_versions"], list):
            for v in obj["video_versions"]:
                if isinstance(v, dict) and "url" in v and isinstance(v["url"], str):
                    candidates.append({
                        "url": _clean_video_url(v["url"]),
                        "width": int(v["width"]) if v.get("width") is not None else None,
                        "height": int(v["height"]) if v.get("height") is not None else None,
                        "source_type": "video_versions",
                    })
        # 2. Instagram video_url
        if "video_url" in obj and isinstance(obj["video_url"], str) and obj["video_url"]:
            candidates.append({
                "url": _clean_video_url(obj["video_url"]),
                "width": int(obj["width"]) if obj.get("width") is not None else None,
                "height": int(obj["height"]) if obj.get("height") is not None else None,
                "source_type": "video_url",
            })
        # 3. TikTok playAddr
        if "playAddr" in obj and isinstance(obj["playAddr"], str) and obj["playAddr"]:
            candidates.append({
                "url": _clean_video_url(obj["playAddr"]),
                "width": int(obj["width"]) if obj.get("width") is not None else None,
                "height": int(obj["height"]) if obj.get("height") is not None else None,
                "source_type": "playAddr",
            })
        # 4. TikTok downloadAddr
        if "downloadAddr" in obj and isinstance(obj["downloadAddr"], str) and obj["downloadAddr"]:
            candidates.append({
                "url": _clean_video_url(obj["downloadAddr"]),
                "width": int(obj["width"]) if obj.get("width") is not None else None,
                "height": int(obj["height"]) if obj.get("height") is not None else None,
                "source_type": "downloadAddr",
            })

        # 5. Fallback keys for video resources or DASH manifests inside JSON
        for key in ("video_resources", "video_src", "videoUrl", "video_dash_manifest", "dash_info", "dash_manifest"):
            if key in obj and isinstance(obj[key], str) and obj[key]:
                val = obj[key]
                if ".mp4" in val.lower() or "instagram" in val.lower() or "video" in val.lower():
                    if "dash" in key or "<mpd" in val.lower() or "<Period" in val:
                        decoded = _deep_unescape(val)
                        for pattern in CDN_PATTERNS:
                            for match in pattern.finditer(decoded):
                                candidates.append({
                                    "url": _clean_video_url(match.group(0)),
                                    "source_type": "json_dash_parsed",
                                })
                    else:
                        candidates.append({
                            "url": _clean_video_url(val),
                            "source_type": f"json_{key}",
                        })

        # 6. Scan all string fields in dict for direct mp4 urls containing instagram
        for k, v in obj.items():
            if isinstance(v, str) and v.startswith("http") and ".mp4" in v.lower() and "instagram" in v.lower():
                candidates.append({
                    "url": _clean_video_url(v),
                    "source_type": f"json_direct_string_key_{k}",
                })

        for val in obj.values():
            candidates.extend(_find_video_candidates_in_json(val, depth + 1))
    elif isinstance(obj, list):
        for item in obj:
            candidates.extend(_find_video_candidates_in_json(item, depth + 1))

    return candidates


def _normalize_media_url_for_dedup(url: str) -> str:
    """Normalize a media URL for deduplication purposes."""
    path_only = url.split("?")[0]
    filename = path_only.split("/")[-1]
    if filename.lower() in ("video.mp4", "media.mp4", "stream.mp4", "audio.mp4", "video", "audio"):
        return path_only
    if "fbcdn.net" in path_only or "instagram.com" in path_only:
        if filename:
            return filename
    return path_only


def rank_video_candidates(candidates: List[Dict[str, Any]], scrape_meta: Optional[Dict[str, Any]] = None) -> List[str]:
    """Filters, deduplicates, and ranks video candidate URLs.

    Returns a list of unique URL strings in ranked order.
    """
    seen_normalized = set()
    unique_candidates = []

    valid_candidates_count = 0
    for cand in candidates:
        url = cand.get("url")
        if not url:
            continue
        valid_candidates_count += 1

        norm = _normalize_media_url_for_dedup(url)
        if norm in seen_normalized:
            continue
        seen_normalized.add(norm)

        url_lower = url.lower()

        # Avoid obvious audio-only URLs
        if "audio" in url_lower or ".m4a" in url_lower:
            continue

        # Avoid thumbnail image URLs
        if any(img_ext in url_lower for img_ext in (".jpg", ".jpeg", ".png", ".webp", ".gif")):
            continue
        if "/thumbs/" in url_lower or "/thumbnails/" in url_lower:
            continue

        score = 0

        # Prefer candidates from JSON metadata rather than loose regex
        source_type = cand.get("source_type", "regex")
        if source_type in ("video_versions", "video_url", "playAddr", "downloadAddr"):
            score += 10

        # Prefer candidates with width/height metadata
        width = cand.get("width")
        height = cand.get("height")
        if width and height:
            score += 5
            score += (width * height) / 1_000_000.0  # e.g., +2.0 for 1080p

        # Prefer mp4/webm containers
        if ".mp4" in url_lower:
            score += 3
        elif ".webm" in url_lower:
            score += 2

        # Avoid tiny segments/playlists if mp4/webm exist
        if ".m3u8" in url_lower or ".mpd" in url_lower or "segment" in url_lower or "/seg-" in url_lower:
            score -= 10

        cand["score"] = score
        unique_candidates.append(cand)

    # Sort candidates by score descending
    unique_candidates.sort(key=lambda x: x["score"], reverse=True)

    if scrape_meta is not None:
        scrape_meta["candidate_count_before_dedup"] = valid_candidates_count
        scrape_meta["candidate_count_after_dedup"] = len(unique_candidates)
        scrape_meta["deduped_url_count"] = max(0, valid_candidates_count - len(unique_candidates))

    return [c["url"] for c in unique_candidates]




def _debug_log_xhr(url: str, body: str, is_login_url: bool = False) -> Dict[str, bool]:
    """Log what media-related fields are present in an XHR response body."""
    checks = {
        "video_dash_manifest": "video_dash_manifest" in body,
        "dash_info": "dash_info" in body,
        "video_versions": "video_versions" in body,
        "video_url": "video_url" in body,
        "BaseURL": "BaseURL" in body or "baseurl" in body.lower(),
        "audio": False if is_login_url else ("audio" in body.lower()),
        "mimeType_audio": False if is_login_url else ('mimeType="audio' in body or "mimeType\\u0022:\\u0022audio" in body or "audio/mp4" in body),
        "MPD": "<MPD" in body or "\\u003cMPD" in body or "\\u003CMPD" in body,
        "AdaptationSet": "AdaptationSet" in body or "adaptationset" in body.lower(),
    }

    found = [k for k, v in checks.items() if v]
    if found:
        print(
            f"[XHR DEBUG] url={url[:100]} "
            f"body_len={len(body)} "
            f"found=[{', '.join(found)}]",
            flush=True,
        )

    return checks


def _save_debug_xhr(
    body: str, url: str, debug_dir: str, index: int
) -> None:
    """Save sanitized XHR response body for offline analysis."""
    verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
    if not verbose_debug:
        return
    try:
        os.makedirs(debug_dir, exist_ok=True)
        # Sanitize: remove potential sensitive fields
        import json as json_mod
        sanitized = body
        try:
            data = json_mod.loads(body)
            _sanitize_json(data)
            sanitized = json_mod.dumps(data, indent=2, ensure_ascii=False)
        except (ValueError, TypeError):
            pass  # Keep raw text if not JSON

        safe_name = re.sub(r'[^a-zA-Z0-9_-]', '_', url.split('?')[0][-60:])
        fname = f"{index:03d}_{safe_name}.txt"
        fpath = os.path.join(debug_dir, fname)
        with open(fpath, "w", encoding="utf-8", errors="replace") as f:
            f.write(f"URL: {url}\n{'='*80}\n")
            f.write(sanitized[:500_000])  # cap at 500KB
        print(f"[XHR DEBUG] Saved response body -> {fname}")
    except Exception as exc:
        print(f"[XHR DEBUG] Failed to save debug file: {exc}")


def _sanitize_json(obj) -> None:
    """Remove sensitive fields from JSON in-place."""
    SENSITIVE_KEYS = {
        "cookie", "cookies", "authorization", "token", "access_token",
        "session_id", "csrf", "csrftoken", "password", "secret",
        "ds_user_id", "sessionid", "rur", "ig_did", "mid",
    }
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            if key.lower() in SENSITIVE_KEYS:
                obj[key] = "[REDACTED]"
            else:
                _sanitize_json(obj[key])
    elif isinstance(obj, list):
        for item in obj:
            _sanitize_json(item)


def _merge_video_audio(video_path: str, audio_path: str, output_path: str) -> bool:
    """Merge separate video and audio files into a single MP4 using ffmpeg.

    Returns True on success, False on failure.
    """
    if not shutil.which("ffmpeg"):
        print("[MEDIA FIX] ffmpeg not found on PATH — cannot merge audio")
        return False

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c", "copy",        # no re-encoding
        "-movflags", "+faststart",
        "-loglevel", "error",
        output_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0 and os.path.isfile(output_path):
            print(f"[MEDIA FIX] Merged audio into {os.path.basename(output_path)}")
            return True
        else:
            print(f"[MEDIA FIX] ffmpeg merge failed: {result.stderr[:200]}")
            return False
    except Exception as exc:
        print(f"[MEDIA FIX] ffmpeg merge error: {exc}")
        return False


def _compute_file_fingerprint(fpath: str) -> Optional[str]:
    """Compute a stable fingerprint for a file using file size and a partial hash."""
    if not os.path.exists(fpath):
        return None
    try:
        size = os.path.getsize(fpath)
        if size == 0:
            return None
        import hashlib
        h = hashlib.sha256()
        h.update(str(size).encode())
        with open(fpath, "rb") as f:
            # Read first 64KB
            first_chunk = f.read(65536)
            h.update(first_chunk)
            # Read last 64KB if file is larger
            if size > 65536:
                f.seek(max(0, size - 65536))
                last_chunk = f.read(65536)
                h.update(last_chunk)
        return h.hexdigest()
    except Exception:
        return None


def _file_has_audio(file_path: str) -> bool:
    """Quick check using ffprobe whether a file contains an audio stream."""
    if not shutil.which("ffprobe"):
        return True  # assume ok if we can't check
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            file_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return "audio" in result.stdout.lower()
    except Exception:
        return True  # assume ok on error


def _is_valid_video(file_path: str) -> bool:
    """Checks whether the downloaded file is a valid video file using ffprobe and checking file size."""
    if not os.path.exists(file_path):
        return False
    # Enforce minimum size of 100KB
    if os.path.getsize(file_path) < 100 * 1024:
        return False
    if not shutil.which("ffprobe"):
        return True  # assume ok if ffprobe not available
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            file_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if result.returncode != 0:
            return False
        return "video" in result.stdout.lower()
    except Exception:
        return False  # invalid on probe error or timeout


def _download_yt_dlp(url: str, dest_path: str) -> bool:
    """Download a video using yt-dlp fallback. Returns True on success."""
    if not shutil.which("yt-dlp"):
        print("YTDLP_UNAVAILABLE yt-dlp not found on PATH — fallback unavailable", flush=True)
        logger.warning("YTDLP_UNAVAILABLE yt-dlp not found on PATH — fallback unavailable")
        return False
    try:
        cmd = [
            "yt-dlp",
            "-y",
            "-o", dest_path,
            "--no-playlist",
            "--merge-output-format", "mp4",
            "--timeout", "60",
            url
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if result.returncode == 0 and os.path.isfile(dest_path) and os.path.getsize(dest_path) >= 100 * 1024:
            print(f"[yt-dlp fallback] Successfully downloaded to {dest_path}", flush=True)
            return True
        else:
            print(f"[yt-dlp fallback] yt-dlp failed: {result.stderr[:200]}", flush=True)
            return False
    except Exception as exc:
        print(f"[yt-dlp fallback] yt-dlp exception: {exc}", flush=True)
        return False


async def _maybe_call_callback(callback: Optional[Callable], *args: Any, **kwargs: Any) -> Any:
    if callback is None:
        return None
    import inspect
    try:
        sig = inspect.signature(callback)
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_keyword:
            supported_kwargs = kwargs
        else:
            supported_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        supported_kwargs = {}

    result = callback(*args, **supported_kwargs)
    if hasattr(result, "__await__"):
        return await result
    return result




def _profile_url_for_platform(profile_link: str, platform: str) -> str:
    p = platform.strip().lower()
    if p == "instagram":
        if "/reel/" in profile_link.lower() or "/p/" in profile_link.lower():
            return profile_link
        return profile_link.rstrip("/") + "/reels/"
    if p == "snapchat":
        if "story.snapchat.com" in profile_link:
            return profile_link
        match = re.search(r"snapchat\.com/(?:add/)?([^/?#]+)", profile_link)
        if match:
            return f"https://story.snapchat.com/s/{match.group(1)}"
    return profile_link


def _clean_video_url(url: str) -> str:
    """Decode unicode escapes, HTML entities, and strip XML/DASH garbage.

    Instagram embeds video URLs inside JSON responses that are themselves
    inside HTML or DASH manifests. The URLs often contain multiple layers
    of encoding:  ``\\u0026amp;``  (unicode-escaped HTML entity for '&').
    """
    import html as html_mod

    # Decode JSON unicode escapes
    url = url.replace("\\u0026", "&").replace("\\u003c", "<").replace("\\u003e", ">")
    url = url.replace("\\/", "/")
    # Fix escaped ampersands (common in JSON-extracted URLs)
    url = url.replace("\\&", "&")
    # Decode HTML entities (e.g. &amp; → &)
    url = html_mod.unescape(url)
    # Strip everything from first '<' (XML from DASH manifest)
    if "<" in url:
        url = url[: url.index("<")]
    # Trim trailing junk
    url = url.rstrip("\\\"');>,")
    return url


def _extract_video_urls_from_html(html: str, limit: int) -> List[str]:
    """Extract video URLs from HTML/JSON content using regex patterns."""
    urls: List[str] = []
    seen: set = set()

    # First try CDN-specific patterns (higher quality matches)
    for pattern in CDN_PATTERNS:
        for match in pattern.finditer(html):
            url = _clean_video_url(match.group(0))
            if url not in seen:
                seen.add(url)
                urls.append(url)
            if len(urls) >= limit:
                return urls[:limit]

    # Then try JSON-embedded video URLs (API responses)
    for pattern in JSON_VIDEO_PATTERNS:
        for match in pattern.finditer(html):
            url = _clean_video_url(match.group(1))
            if url not in seen:
                seen.add(url)
                urls.append(url)
            if len(urls) >= limit:
                return urls[:limit]

    # Fallback: generic video URL pattern
    if not urls:
        for match in VIDEO_URL_PATTERN.finditer(html):
            url = _clean_video_url(match.group(0))
            if url not in seen:
                seen.add(url)
                urls.append(url)
            if len(urls) >= limit:
                break

    return urls[:limit]


def _instagram_username_from_url(profile_url: str) -> str:
    match = re.search(r"instagram\.com/([^/?#]+)/?", profile_url, re.IGNORECASE)
    if match:
        username = match.group(1).strip()
        if username and username not in {"reels", "p", "tv", "explore", "accounts"}:
            return username
    return ""


PLATFORM_HEADERS = {
    "instagram": {
        "Referer": "https://www.instagram.com/",
        "Origin": "https://www.instagram.com",
        "X-IG-App-ID": "936619743392459",
        "Sec-Fetch-Dest": "video",
        "Sec-Fetch-Mode": "no-cors",
        "Sec-Fetch-Site": "cross-site",
    },
    "tiktok": {
        "Referer": "https://www.tiktok.com/",
        "Origin": "https://www.tiktok.com",
    },
    "snapchat": {
        "Referer": "https://www.snapchat.com/",
        "Origin": "https://www.snapchat.com",
    },
}


def _download_video_sync(url: str, dest_dir: str, platform: str = "") -> str:
    """Blocking download of a video URL to a unique temp file. Returns the file path."""
    ext = ".mp4"
    if ".webm" in url.lower():
        ext = ".webm"

    filename = f"{uuid.uuid4().hex[:12]}{ext}"
    dest_path = os.path.join(dest_dir, filename)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
    }
    # Add platform-specific headers (Referer, Origin, etc.)
    p = platform.strip().lower()
    if p in PLATFORM_HEADERS:
        headers.update(PLATFORM_HEADERS[p])

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as out:
            out.write(resp.read())
    except Exception as exc:
        if os.path.isfile(dest_path):
            os.remove(dest_path)
        raise RuntimeError(f"Failed to download video: {exc}") from exc

    return dest_path


def _get_chrome_aes_key() -> Optional[bytes]:
    """Retrieve and DPAPI-decrypt Chrome's AES cookie-encryption key.

    Returns the raw AES-256 key bytes, or None if pywin32 is unavailable
    or the Local State file cannot be read.
    """
    try:
        import base64
        import json

        import win32crypt  # type: ignore
    except Exception:
        return None

    local_state = os.path.join(CHROME_USER_DATA, "Local State")
    if not os.path.isfile(local_state):
        return None
    try:
        with open(local_state, "r", encoding="utf-8") as fh:
            key_b64 = json.load(fh)["os_crypt"]["encrypted_key"]
        encrypted_key = base64.b64decode(key_b64)[5:]  # strip "DPAPI" prefix
        return win32crypt.CryptUnprotectData(encrypted_key, None, None, None, 0)[1]
    except Exception:
        return None


def _decrypt_chrome_value(encrypted_value: bytes, aes_key: Optional[bytes]) -> str:
    """Decrypt a Chrome cookie ``encrypted_value`` blob to plaintext."""
    if not encrypted_value:
        return ""
    try:
        prefix = encrypted_value[:3]
        if prefix in (b"v10", b"v11") and aes_key is not None:
            from Crypto.Cipher import AES  # type: ignore

            nonce = encrypted_value[3:15]
            ciphertext = encrypted_value[15:-16]
            tag = encrypted_value[-16:]
            cipher = AES.new(aes_key, AES.MODE_GCM, nonce=nonce)
            return cipher.decrypt_and_verify(ciphertext, tag).decode("utf-8", "ignore")
        # Legacy DPAPI-only format
        import win32crypt  # type: ignore

        return win32crypt.CryptUnprotectData(
            encrypted_value, None, None, None, 0
        )[1].decode("utf-8", "ignore")
    except Exception:
        return ""


def _extract_chrome_cookies(domains: List[str], meta: Optional[dict] = None) -> List[dict]:
    """Read Instagram/TikTok/Snapchat cookies from Chrome's cookie DB.

    Opens the SQLite DB in read-only/immutable mode (``file:...?immutable=1``)
    so it does NOT fail with WinError 32 when Chrome is running and holding
    a lock on the file. Cookie values are DPAPI/AES-GCM decrypted when
    pywin32 + pycryptodome are available; otherwise cookies are skipped.

    Returns a list of cookie dicts suitable for Scrapling/Playwright's
    ``cookies`` parameter.
    """
    import sqlite3

    if meta is not None:
        meta["chrome_user_data_path"] = CHROME_USER_DATA or ""
        meta["chrome_profile_detected"] = bool(CHROME_USER_DATA and os.path.isdir(CHROME_USER_DATA))
        meta["cookie_db_locked"] = False
        meta["cookies_extracted_count"] = 0

    if not CHROME_USER_DATA:
        return []

    cookie_paths = [
        os.path.join(CHROME_USER_DATA, "Default", "Network", "Cookies"),
        os.path.join(CHROME_USER_DATA, "Default", "Cookies"),
    ]
    src = None
    for p in cookie_paths:
        if os.path.isfile(p):
            src = p
            break

    if not src:
        print("[scraper] Chrome cookie DB not found")
        return []

    aes_key = _get_chrome_aes_key()
    if aes_key is None:
        print(
            "[scraper] Cannot decrypt Chrome cookies "
            "(install pywin32 + pycryptodome to reuse your login session). "
            "Continuing without cookies."
        )
        return []

    cookies: List[dict] = []
    conn = None
    try:
        # Read-only + immutable: no lock acquired, works while Chrome runs.
        # pathname2url percent-encodes spaces ("User Data") and builds the
        # correct file:/// form for the platform.
        from urllib.request import pathname2url

        uri = f"file:{pathname2url(src)}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True)
        cursor = conn.cursor()
        placeholders = " OR ".join(["host_key LIKE ?"] * len(domains))
        params = [f"%{d}%" for d in domains]
        cursor.execute(
            f"SELECT host_key, name, path, is_secure, expires_utc, encrypted_value "
            f"FROM cookies WHERE {placeholders}",
            params,
        )
        for host, name, path, secure, expires, enc_val in cursor.fetchall():
            value = _decrypt_chrome_value(enc_val, aes_key)
            if not value:
                continue
            cookie = {
                "name": name,
                "value": value,
                "domain": host,
                "path": path or "/",
                "secure": bool(secure),
            }
            # Convert Chrome's microseconds-since-1601 to epoch seconds
            if expires and expires > 0:
                cookie["expires"] = expires / 1_000_000 - 11_644_473_600
            cookies.append(cookie)
        print(f"[scraper] Extracted {len(cookies)} cookies from Chrome for {domains}")
        if meta is not None:
            meta["cookies_extracted_count"] = len(cookies)
    except sqlite3.OperationalError as op_err:
        if meta is not None:
            meta["cookie_db_locked"] = True
            meta["error"] = str(op_err)
        print(
            "[scraper] Chrome is running and holds an exclusive lock on its "
            "cookie DB, so login-session cookies can't be read. Public "
            "profiles still work; to also reach login-gated profiles, fully "
            "close Chrome before starting a batch run."
        )
    except Exception as exc:
        if meta is not None:
            meta["error"] = str(exc)
            meta["cookie_db_locked"] = "lock" in str(exc).lower() or "permission" in str(exc).lower()
        print(f"[scraper] Cookie extraction error: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    return cookies


# Map platform to cookie domains
PLATFORM_COOKIE_DOMAINS = {
    "instagram": ["instagram.com"],
    "tiktok": ["tiktok.com"],
    "snapchat": ["snapchat.com"],
}


@asynccontextmanager
async def scraping_session() -> AsyncIterator:
    """Async context manager that opens a Scrapling stealthy browser session.

    Uses Scrapling's built-in stealth Chromium (not the user's Chrome)
    so there are no profile-lock conflicts. If CHROME_USER_DATA is set,
    cookies are copied from Chrome's database and injected into the
    session — this avoids the lock while still getting login sessions.

    Usage::

        async with scraping_session() as session:
            paths = await scrape_videos(session, url, platform, limit=3)
    """
    from scrapling.fetchers import AsyncStealthySession

    # Extract cookies from Chrome if available (non-blocking copy)
    all_cookies = []
    if CHROME_USER_DATA and os.path.isdir(CHROME_USER_DATA):
        all_domains = []
        for domains in PLATFORM_COOKIE_DOMAINS.values():
            all_domains.extend(domains)
        all_cookies = _extract_chrome_cookies(all_domains)

    session_kwargs = {
        "headless": True,
        "network_idle": True,
        "google_search": True,      # Google referer for better access
        "block_ads": True,           # Block ad/tracker domains
        "capture_xhr": XHR_CAPTURE_PATTERN,  # Intercept video API calls
    }

    # Pass extracted cookies if any
    if all_cookies:
        session_kwargs["cookies"] = all_cookies
        print(f"[scraper] Injecting {len(all_cookies)} cookies from Chrome")
    else:
        print("[scraper] Running without cookies (set CHROME_USER_DATA for Instagram)")

    async with AsyncStealthySession(**session_kwargs) as session:
        yield session


async def scrape_videos(
    session,
    profile_url: str,
    platform: str,
    limit: int = 3,
    dest_dir: Optional[str] = None,
    skip_audio_merge: bool = False,
    on_video_downloaded: Optional[Callable] = None,
    is_early_stopped_cb: Optional[Callable] = None,
    scrape_meta: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Fetch video URLs and download them to local files.

    Uses three extraction layers:
    1. Captured XHR/fetch API responses (video API calls)
    2. DOM video elements (video[src], source[src], og:video)
    3. Regex scan of full HTML for CDN/video URLs

    Parameters
    ----------
    session:
        An active Scrapling AsyncStealthySession (from scraping_session()).
    profile_url:
        The public profile URL.
    platform:
        One of "instagram", "tiktok", "snapchat".
    limit:
        Maximum number of videos to download.
    dest_dir:
        Directory for downloaded video files. Uses system temp if None.
    on_video_downloaded:
        Optional callback invoked after each video is downloaded with
        (file_path, video_index, source_url). Return False to stop downloading
        more videos for the current profile.
    is_early_stopped_cb:
        Optional callback checked before each video download. Return True to
        stop downloading more videos for the current profile.
    scrape_meta:
        Optional mutable dict that will be populated with scrape diagnostic
        metadata (login_redirect, web_profile_info_status, video_candidates_found,
        etc.).  Pass None to skip (backward compatible with full-mode callers).

    Returns
    -------
    List of local video file paths (already downloaded).
    Empty list if no videos were found.
    """
    if dest_dir is None:
        dest_dir = tempfile.mkdtemp(prefix="batch_vid_")
    os.makedirs(dest_dir, exist_ok=True)

    if scrape_meta is not None:
        scrape_meta.setdefault("candidate_count_before_dedup", 0)
        scrape_meta.setdefault("candidate_count_after_dedup", 0)
        scrape_meta.setdefault("deduped_url_count", 0)
        scrape_meta.setdefault("deduped_file_count", 0)
        scrape_meta.setdefault("download_failed_count", 0)
        scrape_meta.setdefault("audio_missing_count", 0)
        scrape_meta.setdefault("ytdlp_available", bool(shutil.which("yt-dlp")))

    target_url = _profile_url_for_platform(profile_url, platform)
    p = platform.strip().lower()
    referer = PLATFORM_HEADERS.get(p, {}).get("Referer", "")

    # ── Warm up: visit platform homepage ONCE per session ───────────────
    # Instagram requires session cookies (csrftoken, ig_did, mid, etc.)
    # just to serve a public page. Without them the server returns a 302
    # redirect to /accounts/login/ before any content is rendered.
    # Visiting the homepage first establishes those cookies in the browser
    # context so subsequent fetches carry them automatically.
    WARMUP_URLS = {
        "instagram": "https://www.instagram.com/",
        "tiktok": "https://www.tiktok.com/",
        "snapchat": "https://www.snapchat.com/",
    }
    if not getattr(session, "_warmed_up", None):
        session._warmed_up = set()
    if p not in session._warmed_up and p in WARMUP_URLS:
        try:
            print(f"[scraper] Warming up session at {WARMUP_URLS[p]} ...")
            await session.fetch(WARMUP_URLS[p], wait=3000, timeout=20000)
            print("[scraper] Session warmed up (cookies established)")
        except Exception as exc:
            print(f"[scraper] Warmup failed: {exc}")
        session._warmed_up.add(p)

    # ── Single-pass: capture responses, extract URLs, download ─────────
    # All in one fetch. page_setup attaches a response handler BEFORE
    # navigation so we capture the /api/v1/clips/user/ XHR that fires
    # during page load. page_action (runs AFTER load) scrolls to trigger
    # lazy content, then extracts video URLs from captured responses and
    # downloads each one through page.request.get() — the SAME browser
    # context that loaded the page (carries cookies + TLS fingerprint).
    # This avoids the 403 that urllib and even a separate page gets.

    local_paths: List[str] = []
    captured_responses: list = []

    async def setup(page):
        """Attach response handler BEFORE navigation to catch load-time XHRs."""
        def _on_response(resp):
            try:
                captured_responses.append(resp)
            except Exception:
                pass
        page.on("response", _on_response)

    async def _wait_for_instagram_xhr(page) -> None:
        """Give Instagram dynamic video API calls time to arrive."""
        patterns = (
            "/api/v1/clips/user/",
            "/api/graphql",
            "/api/v1/users/web_profile_info/",
            "graphql",
        )
        for pattern in patterns:
            try:
                await page.wait_for_response(
                    lambda resp, p=pattern: p in str(getattr(resp, "url", "")),
                    timeout=5000,
                )
            except Exception:
                pass

        last_count = -1
        stable_rounds = 0
        for _ in range(12):
            count = len(captured_responses)
            if count == last_count:
                stable_rounds += 1
                if stable_rounds >= 3:
                    break
            else:
                stable_rounds = 0
                last_count = count
            try:
                await page.wait_for_timeout(500)
            except Exception:
                break

    async def _request_instagram_api_fallback(page) -> None:
        """Request public Instagram API endpoints when the page redirects early."""
        if p != "instagram":
            return
        username = _instagram_username_from_url(profile_url)
        if not username:
            return

        headers = PLATFORM_HEADERS.get("instagram", {}).copy()
        headers["Referer"] = target_url
        headers["Accept"] = "application/json,text/plain,*/*"

        async def fetch_api(url: str):
            try:
                resp = await page.request.get(url, headers=headers, timeout=30000)
                captured_responses.append(resp)
                return resp
            except Exception:
                return None

        feed_url = (
            "https://www.instagram.com/api/v1/feed/user/"
            f"{username}/username/?count=12"
        )
        await fetch_api(feed_url)

        web_url = (
            "https://www.instagram.com/api/v1/users/web_profile_info/"
            f"?username={username}"
        )
        web_resp = await fetch_api(web_url)
        user_id = ""
        if web_resp is not None:
            try:
                import json as json_mod

                body = await web_resp.text()
                data = json_mod.loads(body)
                user_id = str(data.get("data", {}).get("user", {}).get("id", "") or "")
            except Exception:
                user_id = ""

        # Fallback to extract user_id from HTML if web_profile_info failed
        if not user_id:
            try:
                html = await page.content()
                # Find profilePage_<id>
                match_id = re.search(r'"profilePage_(\d+)"', html)
                if match_id:
                    user_id = match_id.group(1)
                else:
                    # Find owner ID pattern
                    match_owner = re.search(r'"owner"\s*:\s*\{\s*"id"\s*:\s*"(\d+)"', html)
                    if match_owner:
                        user_id = match_owner.group(1)
                    else:
                        match_user = re.search(r'"user_id"\s*:\s*"(\d+)"', html)
                        if match_user:
                            user_id = match_user.group(1)
            except Exception:
                pass

        if user_id:
            clips_url = (
                "https://www.instagram.com/api/v1/clips/user/"
                f"?target_user_id={user_id}&page_size=12&include_feed_video=true"
            )
            await fetch_api(clips_url)

    async def action(page):
        """Scroll, extract video URLs, download — all on the live page."""
        seen_fingerprints = set()
        deduped_file_count = 0
        if skip_audio_merge:
            print("[FAST FACE MODE] skipping DASH audio merge", flush=True)

        # Scroll to trigger lazy-loaded reels/videos.
        for _ in range(4):
            try:
                await page.mouse.wheel(0, 1500)
                await page.wait_for_timeout(1200)
            except Exception:
                break

        # ── Extract video URLs from captured network responses ──────────
        await _wait_for_instagram_xhr(page)
        if p == "instagram":
            await _request_instagram_api_fallback(page)

        try:
            cur = str(page.url)
        except Exception:
            cur = ""
        login_redirect = "login" in cur.lower()

        video_urls: List[str] = []
        dash_audio_urls: List[str] = []  # DASH audio streams from manifests
        seen: set = set()
        total_manifests_found = 0
        xhr_debug_index = 0
        inspected_responses = 0
        media_responses_found = 0
        clips_user_seen = False
        graphql_seen = False
        web_profile_info_status = ""
        login_redirect = False

        # Determine debug dir for XHR saving (derived from dest_dir)
        xhr_debug_dir = os.path.join(os.path.dirname(dest_dir), "debug_xhr",
                                      os.path.basename(dest_dir))

        if not skip_audio_merge:
            print(f"[XHR DEBUG] Inspecting {len(captured_responses)} captured responses...", flush=True)

        candidates: List[Dict[str, Any]] = []

        for resp in captured_responses:
            try:
                rurl = str(resp.url)
            except Exception:
                continue
            rurl_lower = rurl.lower()
            
            is_login_url = "login" in rurl_lower
            
            clips_user_seen = clips_user_seen or ("/api/v1/clips/user" in rurl_lower and not is_login_url)
            graphql_seen = graphql_seen or ("graphql" in rurl_lower and not is_login_url)
            if "web_profile_info" in rurl_lower and not is_login_url:
                try:
                    web_profile_info_status = str(getattr(resp, "status", ""))
                except Exception:
                    web_profile_info_status = "seen"

            # Direct video URL in network traffic
            if any(ext in rurl_lower for ext in (".mp4", ".webm", ".m3u8")):
                cleaned = _clean_video_url(rurl)
                candidates.append({
                    "url": cleaned,
                    "source_type": "network_url",
                })
                continue

            # Inspect ALL API/data responses for media content
            is_api_response = (
                "/api/" in rurl_lower
                or "graphql" in rurl_lower
                or "clips" in rurl_lower
                or "web_profile_info" in rurl_lower
                or "reels" in rurl_lower
                or "media" in rurl_lower
            )
            if not is_api_response:
                continue

            try:
                body = await resp.text()
            except Exception:
                continue

            if not body or len(body) < 50:
                continue

            inspected_responses += 1

            # ── Deep XHR debug logging ──────────────────────────────────
            if not skip_audio_merge:
                checks = _debug_log_xhr(rurl, body, is_login_url=is_login_url)
                has_media_content = any(checks.values())

                if has_media_content:
                    media_responses_found += 1
                    # Save response for offline analysis
                    xhr_debug_index += 1
                    _save_debug_xhr(body, rurl, xhr_debug_dir, xhr_debug_index)

            # Skip deep JSON and regex candidate extraction from login page
            if is_login_url:
                continue

            # ── Extract video candidates (JSON and regex fallbacks) ─────
            try:
                import json as json_mod
                data = json_mod.loads(body)
                json_cands = _find_video_candidates_in_json(data)
                candidates.extend(json_cands)
            except Exception:
                pass

            for u in _extract_video_urls_from_html(body, limit * 3):
                candidates.append({
                    "url": u,
                    "source_type": "regex",
                })

            # ── Deep DASH audio extraction (skip in face-only mode) ────
            if not skip_audio_merge:
                audio_from_resp, manifests_in_resp = _extract_dash_audio_urls_deep(body)
                total_manifests_found += manifests_in_resp

                for au in audio_from_resp:
                    if au not in seen:
                        seen.add(au)
                        dash_audio_urls.append(au)
                        verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
                        if verbose_debug:
                            print(f"[DASH DEBUG] Found audio URL: {au[:120]}", flush=True)

        # DOM fallback (rendered <video> elements)
        try:
            dom_urls = await page.eval_on_selector_all(
                "video[src], video source[src]",
                "els => els.map(e => e.src).filter(Boolean)",
            )
            for u in dom_urls or []:
                if u:
                    candidates.append({
                        "url": _clean_video_url(u),
                        "source_type": "dom",
                    })
        except Exception:
            pass

        # HTML fallback after dynamic XHRs have settled.
        try:
            html = await page.content()
            for u in _extract_video_urls_from_html(html or "", limit * 3):
                if u:
                    candidates.append({
                        "url": u,
                        "source_type": "html_regex",
                    })
            # Scan script tags containing JSON
            import json as json_mod
            script_pattern = re.compile(r'<script[^>]*>(.*?)</script>', re.DOTALL | re.IGNORECASE)
            for match in script_pattern.finditer(html or ""):
                script_content = match.group(1).strip()
                if "{" in script_content and "}" in script_content:
                    json_str = ""
                    if "window._sharedData" in script_content:
                        json_match = re.search(r'window\._sharedData\s*=\s*(\{.*?\});', script_content, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(1)
                    elif "window.__additionalDataLoaded" in script_content:
                        json_match = re.search(r'window\.__additionalDataLoaded\s*\([^\,]+\,\s*(\{.*?\})\s*\);', script_content, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(1)
                    elif script_content.startswith('{') and script_content.endswith('}'):
                        json_str = script_content
                    
                    if json_str:
                        try:
                            data = json_mod.loads(json_str)
                            json_cands = _find_video_candidates_in_json(data)
                            candidates.extend(json_cands)
                        except Exception:
                            pass
        except Exception as html_exc:
            print(f"[scraper] Failed to parse embedded HTML JSON: {html_exc}")

        ranked_urls = rank_video_candidates(candidates, scrape_meta=scrape_meta)
        video_urls = ranked_urls[:limit]

        try:
            cur = str(page.url)
        except Exception:
            cur = ""
        
        login_redirect = False
        if "login" in cur.lower() or "/accounts/login/" in cur.lower():
            if not video_urls:
                login_redirect = True

        if skip_audio_merge:
            # Minimal log in fast face-only mode
            debug_mode = os.getenv("FAST_FACE_DEBUG", "false").lower() in ("1", "true", "yes")
            verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
            if debug_mode or verbose_debug:
                print(
                    f"[SCRAPER VIDEO DEBUG] captured_responses={len(captured_responses)}",
                    flush=True,
                )
                print(
                    f"[SCRAPER VIDEO DEBUG] total_candidates_extracted={len(candidates)} ranked_candidates={len(ranked_urls)}",
                    flush=True,
                )
                print(
                    f"[SCRAPER VIDEO DEBUG] video_candidates={len(video_urls)}",
                    flush=True,
                )
                print(
                    f"[SCRAPER VIDEO DEBUG] clips_user_seen={str(clips_user_seen).lower()} "
                    f"graphql_seen={str(graphql_seen).lower()} "
                    f"login_redirect={str(login_redirect).lower()}",
                    flush=True,
                )
            print(
                f"[scraper] Found {len(video_urls)} video URL(s) for {target_url}",
                flush=True,
            )
        else:
            verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
            print(
                f"[scraper] Found {len(video_urls)} video URL(s) for {target_url} | "
                f"inspected={inspected_responses} media_responses={media_responses_found} "
                f"dash_manifests={total_manifests_found}",
                flush=True,
            )
            if verbose_debug:
                print(
                    f"[DASH DEBUG] audio_candidates={len(dash_audio_urls)} "
                    f"video_candidates={len(video_urls)}",
                    flush=True,
                )

        # ── Populate scrape_meta with diagnostics ──────────────────────
        if scrape_meta is not None:
            scrape_meta["login_redirect"] = login_redirect
            scrape_meta["was_login_redirect"] = login_redirect
            scrape_meta["final_url"] = cur
            scrape_meta["web_profile_info_status"] = web_profile_info_status or ""
            scrape_meta["video_candidates_found"] = len(ranked_urls)
            scrape_meta["total_candidates_extracted"] = len(candidates)
            scrape_meta["clips_user_seen"] = clips_user_seen
            scrape_meta["graphql_seen"] = graphql_seen
            scrape_meta["http_401_seen"] = web_profile_info_status == "401"
            scrape_meta["http_429_seen"] = web_profile_info_status == "429"
            scrape_meta["response_count"] = len(captured_responses)
            scrape_meta["dash_manifest_count"] = total_manifests_found
            scrape_meta["mp4_urls_extracted_count"] = len([c for c in candidates if ".mp4" in c.get("url", "").lower()])
            scrape_meta["response_urls_sampled"] = [str(getattr(r, "url", "")) for r in captured_responses[:10]]
            scrape_meta["xhr_counts"] = {
                "clips_user": len([r for r in captured_responses if "/api/v1/clips/user" in str(getattr(r, "url", "")).lower()]),
                "graphql": len([r for r in captured_responses if "graphql" in str(getattr(r, "url", "")).lower()]),
                "web_profile_info": len([r for r in captured_responses if "web_profile_info" in str(getattr(r, "url", "")).lower()]),
                "total_captured": len(captured_responses)
            }

        if not video_urls:
            # Check if login redirect was the cause
            if skip_audio_merge:
                debug_mode = os.getenv("FAST_FACE_DEBUG", "false").lower() in ("1", "true", "yes")
                verbose_debug = os.getenv("FAST_FACE_VERBOSE_SCRAPE_DEBUG", "false").lower() in ("1", "true", "yes")
                if debug_mode or verbose_debug:
                    print(
                        f"[SCRAPER VIDEO DEBUG] no_video_reason "
                        f"clips_user_seen={str(clips_user_seen).lower()} "
                        f"graphql_seen={str(graphql_seen).lower()} "
                        f"web_profile_info_status={web_profile_info_status or 'not_seen'} "
                        f"login_redirect={str(login_redirect).lower()} "
                        f"response_count={len(captured_responses)}",
                        flush=True,
                    )
            if login_redirect:
                print(
                    f"[scraper] Login redirect detected for {target_url}\n"
                    "  TIP: Close Chrome and set CHROME_USER_DATA to reuse login."
                )
            return []


        # ── Download each video THROUGH this page's browser context ─────
        for u in video_urls:
            try:
                if await _maybe_call_callback(is_early_stopped_cb):
                    print(f"[scraper] Early stop requested for {target_url}; skipping remaining downloads", flush=True)
                    break

                ext = ".webm" if ".webm" in u.lower() else ".mp4"
                fpath = os.path.join(dest_dir, f"{uuid.uuid4().hex[:12]}{ext}")

                # 1. Try primary download
                download_success = False
                http_status = None
                content_type = ""
                content_length = 0
                try:
                    hdrs = {}
                    if referer:
                        hdrs["Referer"] = referer
                    r = await page.request.get(u, headers=hdrs, timeout=60000)
                    http_status = getattr(r, "status", None)
                    headers_dict = getattr(r, "headers", {})
                    headers_lower = {k.lower(): v for k, v in headers_dict.items()}
                    content_type = headers_lower.get("content-type", "")
                    content_length_str = headers_lower.get("content-length", None)
                    data = b""
                    try:
                        data = await r.body()
                    except Exception:
                        pass

                    if content_length_str is not None:
                        try:
                            content_length = int(content_length_str)
                        except ValueError:
                            content_length = len(data)
                    else:
                        content_length = len(data)

                    if http_status == 200 and len(data) > 0:
                        with open(fpath, "wb") as fh:
                            fh.write(data)
                        if _is_valid_video(fpath):
                            download_success = True
                            print(f"[scraper] Downloaded {len(data):,} bytes -> {os.path.basename(fpath)} | status={http_status} type={content_type}")
                except Exception as e:
                    print(f"[scraper] Primary browser download exception: {e}", flush=True)

                # 2. Check audio if primary succeeded
                has_audio = None
                if download_success:
                    if skip_audio_merge:
                        has_audio = True
                    else:
                        has_audio = _file_has_audio(fpath)
                        print(f"[MEDIA PROBE] file={os.path.basename(fpath)} has_audio={has_audio}", flush=True)
                        if not has_audio and dash_audio_urls:
                            print(f"[DOWNLOAD WARNING] Video has no audio track — attempting DASH audio merge ({len(dash_audio_urls)} candidate(s))")
                            merge_ok = False
                            for ai, audio_url in enumerate(dash_audio_urls):
                                print(f"[MEDIA FIX] Trying audio candidate {ai+1}/{len(dash_audio_urls)}: {audio_url[:100]}", flush=True)
                                audio_ext = ".m4a"
                                if ".mp4" in audio_url.lower():
                                    audio_ext = ".mp4"
                                audio_path = os.path.join(dest_dir, f"{uuid.uuid4().hex[:12]}_audio{audio_ext}")
                                try:
                                    ar = await page.request.get(audio_url, headers=hdrs, timeout=60000)
                                    if not ar.ok:
                                        print(f"[MEDIA FIX] Audio download HTTP {ar.status}", flush=True)
                                        continue
                                    audio_data = await ar.body()
                                    if not audio_data:
                                        print("[MEDIA FIX] Audio download returned empty body", flush=True)
                                        continue
                                    with open(audio_path, "wb") as af:
                                        af.write(audio_data)
                                    print(f"[MEDIA FIX] Downloaded DASH audio: {len(audio_data):,} bytes", flush=True)

                                    if not _file_has_audio(audio_path):
                                        print(f"[MEDIA FIX] Downloaded audio file has no audio stream — skipping", flush=True)
                                        continue

                                    merged_path = fpath + ".merged.mp4"
                                    if _merge_video_audio(fpath, audio_path, merged_path):
                                        if _file_has_audio(merged_path):
                                            os.replace(merged_path, fpath)
                                            merge_ok = True
                                            print(f"[MEDIA FIX] Successfully merged DASH audio into {os.path.basename(fpath)}", flush=True)
                                            print(f"[MEDIA PROBE] file={os.path.basename(fpath)} has_audio=True (after merge)", flush=True)
                                            break
                                        else:
                                            print(f"[MEDIA FIX] Merged file still has no audio — trying next candidate", flush=True)
                                            if os.path.isfile(merged_path):
                                                os.remove(merged_path)
                                    else:
                                        if os.path.isfile(merged_path):
                                            os.remove(merged_path)
                                except Exception as mexc:
                                    print(f"[MEDIA FIX] Audio download/merge failed: {mexc}")
                                finally:
                                    if os.path.isfile(audio_path):
                                        os.remove(audio_path)

                            if merge_ok:
                                has_audio = True
                            else:
                                print(f"[DOWNLOAD WARNING] Could not merge audio — file remains video-only")

                # 3. If primary download failed, is corrupt, or has no audio, try yt-dlp fallback
                if not download_success or (has_audio is not None and not has_audio):
                    print(f"[scraper] Primary download failed, corrupt, or missing audio -> Trying yt-dlp fallback", flush=True)
                    if os.path.exists(fpath):
                        try:
                            os.remove(fpath)
                        except Exception:
                            pass
                    
                    yt_dlp_success = _download_yt_dlp(u, fpath)
                    if yt_dlp_success and _is_valid_video(fpath):
                        download_success = True
                        if not skip_audio_merge:
                            has_audio = _file_has_audio(fpath)
                            print(f"[yt-dlp fallback] file={os.path.basename(fpath)} has_audio={has_audio}", flush=True)
                        else:
                            has_audio = True
                    else:
                        download_success = False

                # If still not successful, skip this video
                if not download_success:
                    print(f"[scraper] Skipping invalid or corrupt download: {u[:80]}", flush=True)
                    if scrape_meta is not None:
                        scrape_meta["download_failed_count"] = scrape_meta.get("download_failed_count", 0) + 1
                    if os.path.exists(fpath):
                        try:
                            os.remove(fpath)
                        except Exception:
                            pass
                    continue

                elif has_audio is not None and not has_audio:
                    # No audio AND no DASH audio candidates — report fully (full mode only)
                    if scrape_meta is not None:
                        scrape_meta["audio_missing_count"] = scrape_meta.get("audio_missing_count", 0) + 1
                    if not skip_audio_merge:
                        print(
                            f"[DOWNLOAD WARNING] Video has no audio track. No DASH audio candidates found.\n"
                            f"  XHR responses inspected: {inspected_responses}\n"
                            f"  Media-related responses: {media_responses_found}\n"
                            f"  DASH manifests found: {total_manifests_found}\n"
                            f"  Audio URLs extracted: 0\n"
                            f"  Debug XHR bodies saved to: {xhr_debug_dir}\n"
                            f"  Possible causes:\n"
                            f"    - Instagram API did not include video_dash_manifest in response\n"
                            f"    - Login required for full media metadata\n"
                            f"    - DASH manifest format not recognized\n"
                            f"    - Consider yt-dlp fallback if this persists",
                            flush=True,
                        )

                # ── Post-download: stable fingerprint deduplication ──────
                fingerprint = _compute_file_fingerprint(fpath)
                if fingerprint is not None:
                    if fingerprint in seen_fingerprints:
                        print(f"[scraper] Duplicate file detected via fingerprint for {os.path.basename(fpath)}; skipping", flush=True)
                        deduped_file_count += 1
                        if os.path.exists(fpath):
                            try:
                                os.remove(fpath)
                            except Exception:
                                pass
                        continue
                    seen_fingerprints.add(fingerprint)

                local_paths.append(fpath)
                keep_downloading = await _maybe_call_callback(
                    on_video_downloaded,
                    fpath,
                    len(local_paths),
                    u,
                    http_status=http_status,
                    content_type=content_type,
                    content_length=content_length,
                )
                if keep_downloading is False:
                    print(f"[scraper] Download callback stopped {target_url}", flush=True)
                    break
            except Exception as exc:
                print(f"[scraper] Browser download failed for {u[:80]}: {exc}")
                exc_str = str(exc).lower()
                is_context_closed = any(
                    kw in exc_str
                    for kw in [
                        "browsercontext.new_page",
                        "target page, context or browser has been closed",
                        "targetclosederror",
                        "browser has been closed",
                        "context has been closed",
                        "page has been closed",
                        "closed",
                        "connection lost",
                        "disconnected",
                        "target page",
                        "context",
                        "browser",
                    ]
                )
                if is_context_closed:
                    raise exc

        if scrape_meta is not None:
            scrape_meta["deduped_file_count"] = deduped_file_count

    # ── Execute the single-pass fetch ───────────────────────────────────
    try:
        await session.fetch(
            target_url,
            page_setup=setup,
            page_action=action,
            wait=5000,
            timeout=90000,
        )
    except Exception as exc:
        print(f"[scraper] Fetch failed for {target_url}: {exc}")
        exc_str = str(exc).lower()
        is_context_closed = any(
            kw in exc_str
            for kw in [
                "browsercontext.new_page",
                "target page, context or browser has been closed",
                "targetclosederror",
                "browser has been closed",
                "context has been closed",
                "page has been closed",
                "closed",
                "connection lost",
                "disconnected",
                "target page",
                "context",
                "browser",
            ]
        )
        if is_context_closed:
            raise exc
        return []

    print(f"[scraper] Downloaded {len(local_paths)} video(s) for {target_url}")

    # Rate limit: pause before next profile
    await asyncio.sleep(RATE_LIMIT_DELAY)

    return local_paths
