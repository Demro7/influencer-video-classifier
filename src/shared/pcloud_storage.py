"""
pCloud storage integration — download/upload files via digest-authenticated sessions.

Uses the pcloud_client library (login_to_pcloud, listfolder, api_call, uploadfile).
All credentials are read from environment variables.

Supports both cloud-path and folderid-based operations for online-first usage.
"""

import os
import logging
import threading
from typing import Optional, Tuple, List

import requests
from dotenv import load_dotenv

from pcloud_client import login_to_pcloud, listfolder, api_call, uploadfile, userinfo

load_dotenv()

logger = logging.getLogger(__name__)

PCLOUD_USER: str = os.getenv("PCLOUD_USER", "")
PCLOUD_PASS: str = os.getenv("PCLOUD_PASS", "")
PCLOUD_ENDPOINT: str = os.getenv("PCLOUD_ENDPOINT", "https://api.pcloud.com")
PCLOUD_ROOT_FOLDER_ID: Optional[int] = (
    int(os.getenv("PCLOUD_ROOT_FOLDER_ID"))
    if os.getenv("PCLOUD_ROOT_FOLDER_ID")
    else None
)
PCLOUD_ROOT_CLOUD_PATH: str = os.getenv("PCLOUD_ROOT_CLOUD_PATH", "")

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"})

_session_lock = threading.Lock()
_cached_session: Optional[requests.Session] = None
_cached_token: Optional[str] = None


class PCloudError(Exception):
    """Raised for any pCloud operation failure."""


def _get_session() -> Tuple[requests.Session, Optional[str]]:
    """Return a cached authenticated session, creating one if needed.

    Validates the cached session with userinfo() and re-authenticates if expired.
    """
    global _cached_session, _cached_token

    with _session_lock:
        if _cached_session is not None:
            try:
                check = userinfo(_cached_session, _cached_token, endpoint=PCLOUD_ENDPOINT)
                if check.get("result") == 0:
                    return _cached_session, _cached_token
            except Exception:
                pass
            _cached_session = None
            _cached_token = None
            logger.info("pCloud session expired, re-authenticating")

        if not PCLOUD_USER or not PCLOUD_PASS:
            raise PCloudError(
                "PCLOUD_USER and PCLOUD_PASS environment variables are required"
            )

        try:
            session, token = login_to_pcloud(
                username=PCLOUD_USER,
                password=PCLOUD_PASS,
                endpoint=PCLOUD_ENDPOINT,
            )
        except Exception as exc:
            raise PCloudError(f"pCloud authentication failed: {exc}") from exc

        _cached_session = session
        _cached_token = token
        logger.info("pCloud session established for %s", PCLOUD_USER)
        return session, token


def invalidate_session() -> None:
    """Force re-authentication on the next call."""
    global _cached_session, _cached_token
    with _session_lock:
        _cached_session = None
        _cached_token = None


def check_health() -> dict:
    """Validate pCloud session and return safe status (no credentials)."""
    try:
        session, token = _get_session()
        info = userinfo(session, token, endpoint=PCLOUD_ENDPOINT)
        if info.get("result") == 0:
            return {
                "status": "connected",
                "email": info.get("email", ""),
                "premium": info.get("premium", False),
                "quota_gb": round(info.get("quota", 0) / 1024**3, 1),
                "used_gb": round(info.get("usedquota", 0) / 1024**3, 1),
                "endpoint": PCLOUD_ENDPOINT,
                "root_folder_id": PCLOUD_ROOT_FOLDER_ID,
            }
        return {"status": "error", "detail": info.get("error", "unknown")}
    except PCloudError as e:
        return {"status": "error", "detail": str(e)}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


def download_file(pcloud_path: str, local_dir: str) -> str:
    """Download a single file from pCloud to *local_dir*. Returns the local path."""
    session, token = _get_session()

    result = api_call(
        session, token, "getfilelink",
        endpoint=PCLOUD_ENDPOINT,
        path=pcloud_path,
    )
    if result.get("result") != 0:
        raise PCloudError(
            f"getfilelink failed for '{pcloud_path}': "
            f"{result.get('error', 'unknown error')} (code {result.get('result')})"
        )

    hosts = result.get("hosts", [])
    link_path = result.get("path", "")
    if not hosts or not link_path:
        raise PCloudError(f"No download hosts returned for '{pcloud_path}'")

    download_url = f"https://{hosts[0]}{link_path}"
    safe_name = f"{os.urandom(4).hex()}_{os.path.basename(pcloud_path)}"
    local_path = os.path.join(local_dir, safe_name)

    try:
        with requests.get(download_url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
    except requests.RequestException as exc:
        raise PCloudError(f"Download failed for '{pcloud_path}': {exc}") from exc

    logger.info("Downloaded %s → %s", pcloud_path, local_path)
    return local_path


def download_file_by_id(fileid: int, filename: str, local_dir: str) -> str:
    """Download a file by fileid to *local_dir*. Returns the local path."""
    session, token = _get_session()

    result = api_call(
        session, token, "getfilelink",
        endpoint=PCLOUD_ENDPOINT,
        fileid=fileid,
    )
    if result.get("result") != 0:
        raise PCloudError(
            f"getfilelink failed for fileid={fileid}: "
            f"{result.get('error', 'unknown error')} (code {result.get('result')})"
        )

    hosts = result.get("hosts", [])
    link_path = result.get("path", "")
    if not hosts or not link_path:
        raise PCloudError(f"No download hosts returned for fileid={fileid}")

    download_url = f"https://{hosts[0]}{link_path}"
    safe_name = f"{fileid}_{filename}"
    local_path = os.path.join(local_dir, safe_name)

    try:
        with requests.get(download_url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
    except requests.RequestException as exc:
        raise PCloudError(f"Download failed for fileid={fileid}: {exc}") from exc

    logger.info("Downloaded fileid=%d → %s", fileid, local_path)
    return local_path


def list_subfolders(pcloud_path: str) -> List[dict]:
    """List immediate subfolders at *pcloud_path*.

    Returns a list of ``{"name": "...", "path": "/full/path/..."}`` dicts,
    sorted alphabetically by name.  Files are excluded.
    """
    session, token = _get_session()
    result = listfolder(session, token, path=pcloud_path, endpoint=PCLOUD_ENDPOINT)

    if result.get("result") != 0:
        raise PCloudError(
            f"listfolder failed for '{pcloud_path}': "
            f"{result.get('error', 'unknown error')} (code {result.get('result')})"
        )

    contents = result.get("metadata", {}).get("contents", [])
    folders = [
        {"name": item["name"], "path": item["path"]}
        for item in contents
        if item.get("isfolder")
    ]
    folders.sort(key=lambda f: f["name"].lower())
    return folders


def list_subfolders_by_id(folderid: int) -> List[dict]:
    """List immediate subfolders by folderid.

    Returns ``[{"name", "folderid", "cloud_path", "isfolder": True}]``.
    """
    session, token = _get_session()
    result = listfolder(session, token, folderid=folderid, endpoint=PCLOUD_ENDPOINT)

    if result.get("result") != 0:
        raise PCloudError(
            f"listfolder failed for folderid={folderid}: "
            f"{result.get('error', 'unknown error')} (code {result.get('result')})"
        )

    contents = result.get("metadata", {}).get("contents", [])
    folders = [
        {
            "name": item["name"],
            "folderid": item["folderid"],
            "cloud_path": item.get("path", ""),
            "isfolder": True,
        }
        for item in contents
        if item.get("isfolder")
    ]
    folders.sort(key=lambda f: f["name"].lower())
    return folders


def discover_videos_by_id(root_folderid: int) -> List[dict]:
    """Recursively walk a pCloud folder tree by folderid and return video file entries.

    Returns ``[{"fileid", "name", "cloud_path", "size", "influencer", "platform", "source"}]``.
    Metadata (influencer, platform) is extracted from the cloud path segments.

    Path building: the pCloud ``listfolder`` API may or may not return a
    ``path`` field on items when queried by ``folderid``.  To be safe we
    always build the path ourselves by concatenating parent + child name,
    and only use the API ``path`` field as a seed for the root folder.
    """
    session, token = _get_session()
    videos: List[dict] = []

    # Seed: get the root folder's own path from the API so the built paths
    # are fully-qualified (e.g. "/Active Campaigns/…/CampaignX").
    root_result = listfolder(session, token, folderid=root_folderid, endpoint=PCLOUD_ENDPOINT)
    if root_result.get("result") != 0:
        raise PCloudError(f"listfolder failed for root folderid={root_folderid}")

    root_meta = root_result.get("metadata", {})
    root_path = root_meta.get("path", "")
    print(f"[discover] root folderid={root_folderid} api_path={root_path!r} name={root_meta.get('name','')!r}", flush=True)

    # Queue carries (folderid, built_path).  built_path is the full path
    # we constructed ourselves — never empty after the root.
    queue: List[tuple] = [(root_folderid, root_path)]
    visited = {root_folderid}

    while queue:
        fid, current_path = queue.pop()

        # For non-root folders we already have the result from the parent scan,
        # but we need to list THIS folder's contents.  Re-use root_result for root.
        if fid == root_folderid:
            result = root_result
        else:
            result = listfolder(session, token, folderid=fid, endpoint=PCLOUD_ENDPOINT)
            if result.get("result") != 0:
                logger.warning("listfolder failed for folderid=%d: %s", fid, result.get("error"))
                continue

        for item in result["metadata"].get("contents", []):
            # ALWAYS build path from parent — never trust item["path"] alone
            child_path = f"{current_path}/{item['name']}"

            if item.get("isfolder"):
                child_fid = item["folderid"]
                if child_fid not in visited:
                    visited.add(child_fid)
                    queue.append((child_fid, child_path))
                    print(f"[discover]   dir: {child_path!r}", flush=True)
            else:
                ext = os.path.splitext(item["name"])[1].lower()
                if ext in VIDEO_EXTENSIONS:
                    meta = extract_metadata_from_cloud_path(child_path)
                    videos.append({
                        "fileid": item["fileid"],
                        "name": item["name"],
                        "cloud_path": child_path,
                        "size": item.get("size", 0),
                        "influencer": meta["influencer"],
                        "platform": meta["platform"],
                        "content_type": meta["content_type"],
                        "source": "cloud",
                    })

    print(f"[discover] found {len(videos)} videos", flush=True)
    if videos:
        influencers = {v["influencer"] for v in videos}
        print(f"[discover] influencers found: {influencers}", flush=True)
        for v in videos[:5]:
            print(f"  path={v['cloud_path']!r} -> inf={v['influencer']} plat={v['platform']}", flush=True)

    logger.info("discover_videos_by_id(%d): found %d videos", root_folderid, len(videos))
    return videos


def extract_metadata_from_cloud_path(cloud_path: str) -> dict:
    """Extract influencer/platform/content_type from pCloud cloud path segments.

    Primary structure (Coverage-based):
        .../Coverage/{influencer}/{platform}/{content_type}/video.mp4

    Fallback structures:
        .../done/{influencer}/{platform}/{content_type}/published/video.mp4
        .../{influencer}/{platform}/{content_type}/video.mp4
    """
    PLATFORM_KEYWORDS = {
        "instagram", "tiktok", "youtube", "snapchat",
        "twitter", "facebook", "x",
    }
    # Structural folders that are never an influencer name.
    # Includes common misspellings of "coverage".
    WRAPPER_FOLDERS = {
        "coverage", "coverge", "coverages",
        "done", "scraped", "publish", "published",
        "mx9", "pcloud drive",
    }

    parts = cloud_path.replace("\\", "/").strip("/").split("/")
    folder_parts = parts[:-1]  # everything except the filename

    metadata = {
        "influencer": "unknown",
        "platform": "unknown",
        "content_type": "unknown",
    }

    # Strategy 1: Find a wrapper folder (Coverage/done/scraped) and take
    # the folder immediately after it as the influencer.
    for i, part in enumerate(folder_parts):
        if part.lower() in WRAPPER_FOLDERS and i + 1 < len(folder_parts):
            candidate = folder_parts[i + 1]
            if candidate.lower() not in WRAPPER_FOLDERS and candidate.lower() not in PLATFORM_KEYWORDS:
                metadata["influencer"] = candidate
                # Platform is the folder after the influencer
                if i + 2 < len(folder_parts) and folder_parts[i + 2].lower() in PLATFORM_KEYWORDS:
                    metadata["platform"] = folder_parts[i + 2].lower()
                    # Content type is the folder after the platform
                    if i + 3 < len(folder_parts):
                        ct = folder_parts[i + 3]
                        if ct.lower() not in WRAPPER_FOLDERS:
                            metadata["content_type"] = ct
                break

    # Strategy 2 fallback: no wrapper folder found — scan for platform keyword
    # and infer influencer as the folder just before the platform.
    if metadata["influencer"] == "unknown":
        for i, part in enumerate(folder_parts):
            if part.lower() in PLATFORM_KEYWORDS:
                metadata["platform"] = part.lower()
                if i - 1 >= 0 and folder_parts[i - 1].lower() not in WRAPPER_FOLDERS:
                    metadata["influencer"] = folder_parts[i - 1]
                if i + 1 < len(folder_parts) and folder_parts[i + 1].lower() not in WRAPPER_FOLDERS:
                    metadata["content_type"] = folder_parts[i + 1]
                break

    return metadata


def list_videos(pcloud_folder: str) -> List[str]:
    """List all video files inside a pCloud folder (non-recursive). Returns pCloud paths."""
    session, token = _get_session()
    result = listfolder(session, token, path=pcloud_folder, endpoint=PCLOUD_ENDPOINT)

    if result.get("result") != 0:
        raise PCloudError(
            f"listfolder failed for '{pcloud_folder}': "
            f"{result.get('error', 'unknown error')} (code {result.get('result')})"
        )

    contents = result.get("metadata", {}).get("contents", [])
    return [
        item["path"]
        for item in contents
        if not item.get("isfolder")
        and os.path.splitext(item["name"].lower())[1] in VIDEO_EXTENSIONS
    ]


def _list_contents(pcloud_path: str) -> List[dict]:
    """Raw listing of a folder's contents (both files and subfolders).

    Returns pCloud metadata items. Returns an empty list if the folder
    does not exist or is inaccessible, so callers can treat missing folders
    as empty without crashing.
    """
    session, token = _get_session()
    result = listfolder(session, token, path=pcloud_path, endpoint=PCLOUD_ENDPOINT)
    if result.get("result") != 0:
        return []
    return result.get("metadata", {}).get("contents", [])


KNOWN_PLATFORMS_SET = {
    "tiktok", "instagram", "snapchat", "youtube", "x", "twitter", "facebook",
}


def _find_mp4s_recursive(folder_path: str, platform: str) -> List[dict]:
    """Recursively walk *folder_path* and collect every video file found.

    Returns a list of ``{"pcloud_path": "...", "platform": platform}`` dicts.

    If *platform* is ``"unknown"`` and the current folder name matches a
    known platform keyword, it is used as the platform for all videos found
    underneath.  This allows the deep-scan strategy to auto-detect platforms
    inside structures like ``Coverage/{influencer}/{platform}/story/``.
    """
    items = _list_contents(folder_path)
    videos: List[dict] = []
    for item in items:
        if item.get("isfolder"):
            child_platform = platform
            if child_platform == "unknown" and item["name"].lower() in KNOWN_PLATFORMS_SET:
                child_platform = item["name"].lower()
            videos.extend(_find_mp4s_recursive(item["path"], child_platform))
        elif os.path.splitext(item["name"].lower())[1] in VIDEO_EXTENSIONS:
            videos.append({"pcloud_path": item["path"], "platform": platform})
    return videos


def _discover_influencer_videos(
    inf_name: str,
    inf_path: str,
    known_platforms: set,
) -> List[dict]:
    """Find all videos for one influencer folder, trying multiple strategies.

    Checks:
      1. publish/{platform}/...
      2. {platform}/...  (direct platform folders)
      3. Recursive scan of every subfolder (catches Coverage/, FB_Story, etc.)
    """
    # ── 1. Try publish/ (priority) ──────────────────────────────────
    published: List[dict] = []
    pub_platform_folders = _list_contents(f"{inf_path}/publish")
    for plat_item in pub_platform_folders:
        if not plat_item.get("isfolder"):
            continue
        platform = plat_item["name"].lower()
        found = _find_mp4s_recursive(plat_item["path"], platform)
        for v in found:
            published.append({
                "influencer": inf_name,
                "platform": v["platform"],
                "pcloud_path": v["pcloud_path"],
                "source": "published",
            })
    if published:
        return published

    # ── 2. Try direct platform folders at root ─────────────────────
    scraped: List[dict] = []
    root_items = _list_contents(inf_path)
    for item in root_items:
        if not item.get("isfolder"):
            continue
        folder_name = item["name"].lower()
        if folder_name == "publish":
            continue
        if folder_name in known_platforms:
            found = _find_mp4s_recursive(item["path"], folder_name)
            for v in found:
                scraped.append({
                    "influencer": inf_name,
                    "platform": v["platform"],
                    "pcloud_path": v["pcloud_path"],
                    "source": "scraped",
                })
    if scraped:
        return scraped

    # ── 3. Deep scan: walk every subfolder recursively ─────────────
    #    Catches structures like Coverage/{influencer}/{platform}/story/
    deep: List[dict] = []
    found = _find_mp4s_recursive(inf_path, "unknown")
    for v in found:
        deep.append({
            "influencer": inf_name,
            "platform": v["platform"],
            "pcloud_path": v["pcloud_path"],
            "source": "deep-scan",
        })
    return deep


def discover_campaign_videos(campaign_path: str) -> List[dict]:
    """Walk a campaign folder and return every video with its metadata.

    Supports multiple folder structures:

    Structure A (publish-first)::

        campaign/
          {influencer}/
            publish/{platform}/[content_type/]  *.mp4|.mov|…

    Structure B (platform-direct)::

        campaign/
          {influencer}/
            {platform}/[content_type/]  *.mp4|.mov|…

    Structure C (Coverage wrapper — the most common real layout)::

        campaign/
          Coverage/
            {influencer}/
              {platform}/
                {content_type}/  ← story, FB_Story, reels, …
                  *.mp4|.mov|…

    The function detects Coverage/ (and similar wrapper folders) automatically
    and walks inside them to find influencer sub-trees.

    Returns a list of::

        {
            "influencer": str,
            "platform":   str,
            "pcloud_path": str,
            "source":     str,
        }
    """
    KNOWN_PLATFORMS = {
        "tiktok", "instagram", "snapchat", "youtube", "x", "twitter", "facebook",
    }
    WRAPPER_FOLDERS = {"coverage", "coverge", "coverages", "done", "scraped", "mx9"}

    top_folders = list_subfolders(campaign_path)
    if not top_folders:
        raise PCloudError(f"No subfolders found under '{campaign_path}'")

    all_videos: List[dict] = []

    for folder in top_folders:
        folder_name_lower: str = folder["name"].lower()

        # ── Wrapper folder (Coverage/, done/, etc.) → influencers inside ──
        if folder_name_lower in WRAPPER_FOLDERS:
            logger.info("Campaign discovery: entering wrapper '%s'", folder["name"])
            print(f"[campaign] Entering wrapper folder: {folder['name']}")
            inner_folders = list_subfolders(folder["path"])
            for inf in inner_folders:
                vids = _discover_influencer_videos(
                    inf["name"], inf["path"], KNOWN_PLATFORMS,
                )
                if vids:
                    all_videos.extend(vids)
                    logger.info(
                        "Campaign discovery: %s/%s → %d video(s)",
                        folder["name"], inf["name"], len(vids),
                    )
                    print(f"[campaign]   {inf['name']} → {len(vids)} video(s)")
                else:
                    logger.warning(
                        "Campaign discovery: %s/%s → no videos found",
                        folder["name"], inf["name"],
                    )
                    print(f"[campaign]   {inf['name']} → no videos found")
            continue

        # ── Direct influencer folder ──────────────────────────────────────
        vids = _discover_influencer_videos(
            folder["name"], folder["path"], KNOWN_PLATFORMS,
        )
        if vids:
            all_videos.extend(vids)
            logger.info(
                "Campaign discovery: %s → %d video(s)", folder["name"], len(vids),
            )
            print(f"[campaign] {folder['name']} → {len(vids)} video(s)")
        else:
            logger.warning("Campaign discovery: %s → no videos found", folder["name"])
            print(f"[campaign] {folder['name']} → no videos found")

    return all_videos


def upload_result(local_path: str, pcloud_folder: str) -> dict:
    """Upload a local file (e.g. JSON results) to a pCloud folder."""
    session, token = _get_session()

    with open(local_path, "rb") as f:
        result = uploadfile(
            session, token,
            files={"file": (os.path.basename(local_path), f, "application/octet-stream")},
            path=pcloud_folder,
            endpoint=PCLOUD_ENDPOINT,
        )

    if result.get("result") != 0:
        raise PCloudError(
            f"Upload failed for '{local_path}': "
            f"{result.get('error', 'unknown error')} (code {result.get('result')})"
        )

    logger.info("Uploaded %s → %s", local_path, pcloud_folder)
    return result
