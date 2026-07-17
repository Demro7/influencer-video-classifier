"""
batch/scraper/instagram.py
==========================
Scrape the last N public videos from an Instagram profile.

Strategy
--------
1. Fetch the /reels/ page with StealthyFetcher + capture_xhr to intercept
   video CDN requests (cdninstagram.com).
2. Fall back to og:video meta tag if XHR capture yields nothing.
3. Return up to `limit` unique video URLs.

Note: Instagram is heavily protected. Residential proxies and a valid
session cookie (stored in user_data_dir) greatly improve success rates.
"""

from __future__ import annotations

import re
from typing import List

from .base import VIDEO_XHR_PATTERN, BlockedError, fetch_page

# Instagram video CDN pattern for XHR capture
_IG_CDN_PATTERN = r".*cdninstagram\.com.*\.(mp4|webm).*"


def get_video_urls(profile_url: str, limit: int = 6, proxies_file: str = "proxies.txt") -> List[str]:
    """Return up to `limit` video URLs from an Instagram profile.

    Parameters
    ----------
    profile_url:
        Full Instagram profile URL, e.g. https://www.instagram.com/username
    limit:
        Maximum number of video URLs to return.
    proxies_file:
        Path to proxies.txt.

    Returns
    -------
    List of direct video CDN URLs (may be fewer than `limit` if the
    profile has fewer public videos).

    Raises
    ------
    BlockedError
        If the page cannot be fetched after all retries.
    """
    reels_url = profile_url.rstrip("/") + "/reels/"

    response = fetch_page(
        reels_url,
        proxies_file=proxies_file,
        capture_xhr=_IG_CDN_PATTERN,
        headless=True,
    )

    urls: List[str] = []

    # --- Method 1: captured XHR CDN requests ---
    captured = getattr(response, "captured_xhr", []) or []
    for xhr in captured:
        url = getattr(xhr, "url", None) or str(xhr)
        if url and _is_video_url(url):
            urls.append(url)
        if len(urls) >= limit:
            return urls[:limit]

    # --- Method 2: og:video meta tags ---
    if not urls:
        og_videos = response.css('meta[property="og:video"]::attr(content)').getall()
        for v in og_videos:
            if v and _is_video_url(v):
                urls.append(v)
            if len(urls) >= limit:
                break

    # --- Method 3: <video src> in page HTML ---
    if not urls:
        video_srcs = response.css("video source::attr(src)").getall()
        video_srcs += response.css("video::attr(src)").getall()
        for v in video_srcs:
            if v and _is_video_url(v):
                urls.append(v)
            if len(urls) >= limit:
                break

    return urls[:limit]


def _is_video_url(url: str) -> bool:
    return bool(re.search(r"\.(mp4|webm|m3u8)", url, re.IGNORECASE))
