"""
batch/scraper/tiktok.py
=======================
Scrape the last N public videos from a TikTok profile.

Strategy
--------
1. Fetch the profile page with StealthyFetcher + capture_xhr to intercept
   TikTok CDN video requests (tiktokcdn.com / tiktokv.com).
2. Deduplicate and return up to `limit` unique video URLs.

Note: TikTok has one of the most aggressive anti-bot systems. Mobile
user-agents + residential proxies are strongly recommended.
"""

from __future__ import annotations

import re
from typing import List

from .base import BlockedError, fetch_page

_TIKTOK_CDN_PATTERN = r".*(tiktokcdn|tiktokv|tiktok-cdn|v19-webapp).*\.(mp4|webm|m3u8).*"


def get_video_urls(profile_url: str, limit: int = 6, proxies_file: str = "proxies.txt") -> List[str]:
    """Return up to `limit` video URLs from a TikTok profile.

    Parameters
    ----------
    profile_url:
        Full TikTok profile URL, e.g. https://www.tiktok.com/@username
    limit:
        Maximum number of video URLs to return.
    proxies_file:
        Path to proxies.txt.

    Returns
    -------
    List of direct video CDN URLs.

    Raises
    ------
    BlockedError
        If the page cannot be fetched after all retries.
    """
    response = fetch_page(
        profile_url,
        proxies_file=proxies_file,
        capture_xhr=_TIKTOK_CDN_PATTERN,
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

    # --- Method 2: video tags in rendered HTML ---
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


def _is_video_url(url: str) -> bool:
    return bool(re.search(r"\.(mp4|webm|m3u8)", url, re.IGNORECASE))
