"""Local filesystem video scanner with Windows path support."""

import os
import logging
from pathlib import Path
from typing import List, Dict
from collections import defaultdict

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"})


def normalize_local_path(path: str) -> str:
    """Normalize a local filesystem path preserving drive letters and special chars.

    Strips surrounding quotes, normalises slashes, and uppercases the drive letter.
    Does NOT add the long-path \\?\ prefix here — callers that need it use
    _to_long_path() internally.
    """
    path = path.strip().strip('"').strip("'")
    path = path.replace("/", os.sep)
    if len(path) >= 2 and path[1] == ":":
        path = path[0].upper() + path[1:]
    return os.path.normpath(path)


def _to_long_path(path: str) -> str:
    """Return a Windows extended-length path (\\?\ prefix) to lift the 260-char limit.

    Only applied on Windows; no-op on other platforms.
    Already-prefixed paths are returned unchanged.
    """
    if os.name != "nt":
        return path
    if path.startswith("\\\\?\\"):
        return path
    # UNC paths need \\?\UNC\ prefix
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path[2:]
    return "\\\\?\\" + path


def is_video_file(filename: str) -> bool:
    """Return True if *filename* has a recognised video extension."""
    return Path(filename).suffix.lower() in VIDEO_EXTENSIONS


def find_videos_recursively(root_path: str) -> List[str]:
    """Recursively find every video file under *root_path*.

    - No folder names are used as filters.
    - Every subdirectory is entered regardless of its name.
    - All six video extensions are matched.
    - Uses the Windows long-path prefix (\\?\\) to avoid the 260-char limit.

    Debug output is written at DEBUG level via the module logger and also
    printed to stdout so it is always visible in the FastAPI console.
    """
    root = normalize_local_path(root_path)

    # Guard: root must exist
    if not os.path.exists(root):
        msg = f"[scanner] Root path does not exist: {root!r}"
        print(msg)
        logger.warning(msg)
        return []

    if not os.path.isdir(root):
        # Single file passed directly
        if is_video_file(root):
            print(f"[scanner] Single video file: {root!r}")
            return [root]
        msg = f"[scanner] Path is not a directory and not a video file: {root!r}"
        print(msg)
        logger.warning(msg)
        return []

    # Use the long-path prefix for os.walk so deep trees work on Windows
    walk_root = _to_long_path(root)

    print(f"[scanner] Starting scan under: {root!r}")
    logger.debug("[scanner] Starting scan under: %s", root)

    videos: List[str] = []
    dir_count = 0
    file_count = 0

    for dirpath, dirnames, filenames in os.walk(walk_root):
        # Strip the \\?\ prefix for readable log output
        readable_dir = dirpath.replace("\\\\?\\", "").replace("\\\\?\\UNC\\", "\\\\")
        dir_count += 1
        print(f"[scanner] Visiting dir  ({dir_count}): {readable_dir!r}")
        logger.debug("[scanner] dir: %s", readable_dir)

        for fname in filenames:
            file_count += 1
            ext = Path(fname).suffix.lower()
            full_path = os.path.join(readable_dir, fname)
            print(f"[scanner]   file: {fname!r}  ext={ext!r}")
            logger.debug("[scanner]   file: %s  ext=%s", fname, ext)

            if ext in VIDEO_EXTENSIONS:
                videos.append(full_path)
                print(f"[scanner]   *** VIDEO FOUND: {full_path!r}")
                logger.info("[scanner] VIDEO: %s", full_path)

    print(
        f"[scanner] Scan complete. "
        f"Dirs visited: {dir_count}, Files seen: {file_count}, Videos found: {len(videos)}"
    )
    logger.info(
        "[scanner] Scan complete. dirs=%d files=%d videos=%d",
        dir_count, file_count, len(videos),
    )
    return sorted(videos)


def extract_metadata_from_path(video_path: str, root_path: str) -> Dict[str, str]:
    """Extract influencer / platform / content_type from the folder hierarchy.

    Structure expected under root_path:
        Coverage/
            {influencer}/
                {platform}/
                    {content_type}/     ← optional, e.g. story, FB_Story, reels
                        video.ext

    Falls back gracefully when the structure doesn't match exactly.
    """
    root = normalize_local_path(root_path)
    rel = os.path.relpath(video_path, root)
    parts = Path(rel).parts          # excludes root, includes filename as last element
    folder_parts = parts[:-1]        # everything except the filename

    PLATFORM_KEYWORDS = {
        "instagram", "tiktok", "youtube", "snapchat",
        "twitter", "facebook", "x",
    }
    # Folders that are structural scaffolding, not influencer names
    SKIP_FOLDERS = {
        "coverage", "coverge", "coverages",
        "done", "scraped", "publish", "published",
        "mx9",
    }

    metadata: Dict[str, str] = {
        "influencer":   "unknown",
        "platform":     "unknown",
        "content_type": "unknown",
        "campaign":     "unknown",
    }

    # Identify platform by keyword match (case-insensitive)
    for part in folder_parts:
        if part.lower() in PLATFORM_KEYWORDS:
            metadata["platform"] = part.lower()
            break

    # Influencer: first folder that is not a skip word and not a platform
    for part in folder_parts:
        lower = part.lower()
        if lower not in SKIP_FOLDERS and lower not in PLATFORM_KEYWORDS:
            metadata["influencer"] = part
            break

    # Content type: folder immediately after the platform folder, or last folder before file
    if metadata["platform"] != "unknown":
        for i, part in enumerate(folder_parts):
            if part.lower() == metadata["platform"]:
                if i + 1 < len(folder_parts):
                    metadata["content_type"] = folder_parts[i + 1]
                break
    else:
        # No platform found — use the last folder before the file as content type
        if folder_parts:
            metadata["content_type"] = folder_parts[-1]

    # Campaign: from root folder name
    metadata["campaign"] = Path(root).name

    return metadata


def scan_campaign_folder(root_path: str) -> List[Dict]:
    """Scan *root_path* recursively and return one entry per influencer.

    Returns:
        [
            {
                "influencer": str,
                "platform":   str,
                "campaign":   str,
                "videos":     [absolute_path, …],
                "source":     "local",
                "company":    "local",
                "brand":      "local",
            },
            …
        ]
    """
    root = normalize_local_path(root_path)
    videos = find_videos_recursively(root)

    if not videos:
        return []

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for vpath in videos:
        meta = extract_metadata_from_path(vpath, root)
        grouped[meta["influencer"]].append({
            "path":         vpath,
            "platform":     meta["platform"],
            "content_type": meta["content_type"],
            "campaign":     meta["campaign"],
        })

    results = []
    for influencer, vids in grouped.items():
        results.append({
            "influencer": influencer,
            "platform":   vids[0]["platform"],
            "campaign":   vids[0]["campaign"],
            "videos":     [v["path"] for v in vids],
            "source":     "local",
            "company":    "local",
            "brand":      "local",
        })

    return results
