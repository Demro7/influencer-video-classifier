"""
batch/scraper/snapchat.py
=========================
Scrape the last N public videos from a Snapchat public profile / Spotlight.

Strategy
--------
1. Fetch the public profile page (story.snapchat.com/<username>).
2. capture_xhr intercepts JSON API responses that contain video segment URLs.
3. Parse segment URLs from captured XHR bodies or from <video> tags.

Note: Snapchat's public story content is more accessible than Instagram/TikTok,
but video segments may be in HLS (.m3u8) format requiring further parsing.
"""

from __future__ import annotations

import json
import re
from typing import List

from .base import BlockedError, fetch_page

_SNAP_CDN_PATTERN = r".*(cf-st\.sc-cdn|snap-video|snapchat.*media).*\.(mp4|m3u8|webm).*"
_SNAP_STORY_BASE = "https://story.snapchat.com/"


def get_video_urls(profile_url: str, limit: int = 6, proxies_file: str = "proxies.txt") -> List[str]:
    """Return up to `limit` video URLs from a Snapchat public profile.

    Parameters
    ----------
    profile_url:
        Full Snapchat profile URL, e.g. https://www.snapchat.com/add/username
        OR https://story.snapchat.com/s/username
    limit:
        Maximum number of video URLs to return.
    proxies_file:
        Path to proxies.txt.

    Returns
    -------
    List of direct video CDN or HLS playlist URLs.

    Raises
    ------
    BlockedError
        If the page cannot be fetched after all retries.
    """
    # Normalise to story.snapchat.com URL
    story_url = _to_story_url(profile_url)

    response = fetch_page(
        story_url,
        proxies_file=proxies_file,
        capture_xhr=_SNAP_CDN_PATTERN,
        headless=True,
    )

    urls: List[str] = []
    seen: set = set()

    # --- Method 1: captured XHR CDN requests ---
    captured = getattr(response, "captured_xhr", []) or []
    for xhr in captured:
        url = getattr(xhr, "url", None) or str(xhr)
        if url and _is_video_url(url) and url not in seen:
            seen.add(url)
            urls.append(url)
        if len(urls) >= limit:
            return urls[:limit]

    # --- Method 2: parse JSON bodies from XHR responses ---
    if not urls:
        for xhr in captured:
            body = getattr(xhr, "body", b"") or b""
            if not body:
                continue
            try:
                data = json.loads(body)
                _extract_urls_from_json(data, seen, urls, limit)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
            if len(urls) >= limit:
                break

    # --- Method 3: <video> tags in rendered page ---
    if not urls:
        video_srcs = response.css("video source::attr(src)").getall()
        video_srcs += response.css("video::attr(src)").getall()
        for v in video_srcs:
            if v and _is_video_url(v) and v not in seen:
                seen.add(v)
                urls.append(v)
            if len(urls) >= limit:
                break

    return urls[:limit]


def _to_story_url(profile_url: str) -> str:
    """Convert any snapchat profile URL to story.snapchat.com format."""
    if "story.snapchat.com" in profile_url:
        return profile_url
    # Extract username from snapchat.com/add/username or snapchat.com/username
    match = re.search(r"snapchat\.com/(?:add/)?([^/?#]+)", profile_url)
    if match:
        username = match.group(1)
        return f"{_SNAP_STORY_BASE}s/{username}"
    return profile_url


def _extract_urls_from_json(data, seen: set, urls: List[str], limit: int) -> None:
    """Recursively walk a JSON structure looking for video URLs."""
    if isinstance(data, str):
        if _is_video_url(data) and data not in seen:
            seen.add(data)
            urls.append(data)
    elif isinstance(data, dict):
        for v in data.values():
            _extract_urls_from_json(v, seen, urls, limit)
            if len(urls) >= limit:
                return
    elif isinstance(data, list):
        for item in data:
            _extract_urls_from_json(item, seen, urls, limit)
            if len(urls) >= limit:
                return


def _is_video_url(url: str) -> bool:
    return bool(re.search(r"\.(mp4|webm|m3u8)", url, re.IGNORECASE))
