"""
batch/scraper/base.py
=====================
Shared scraper infrastructure:
  - ProxyRotator loaded from proxies.txt
  - StealthyFetcher configured with anti-detection settings
  - Temp video download helper (download → path, caller deletes when done)
  - BlockedError raised when all proxy retries are exhausted
"""

from __future__ import annotations

import os
import tempfile
import urllib.request
from typing import List, Optional

VIDEO_XHR_PATTERN = r".*\.(mp4|m3u8|webm).*"

# How many times to retry with a fresh proxy before giving up
MAX_RETRIES = 3


class BlockedError(Exception):
    """Raised when the scraper cannot access a page after all retries."""


def _load_proxies(proxies_file: str) -> List[str]:
    if not os.path.isfile(proxies_file):
        return []
    with open(proxies_file, encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]


def _build_fetcher(proxy: Optional[str] = None):
    """Return a configured StealthyFetcher-like callable.

    Import is deferred so the rest of the project works even if scrapling
    is not installed (unit tests, CI without browsers, etc.).
    """
    from scrapling.fetchers import StealthyFetcher  # type: ignore

    kwargs = dict(
        block_webrtc=True,
        network_idle=True,
    )
    if proxy:
        kwargs["proxy"] = proxy

    class _Fetcher:
        def fetch(self, url: str, **extra):
            return StealthyFetcher.fetch(url, **kwargs, **extra)

    return _Fetcher()


def fetch_page(url: str, proxies_file: str = "proxies.txt", **fetch_kwargs):
    """Fetch a page with automatic proxy rotation on block.

    Parameters
    ----------
    url:
        The page URL to fetch.
    proxies_file:
        Path to proxies.txt (one proxy per line).
    **fetch_kwargs:
        Extra keyword arguments forwarded to StealthyFetcher.fetch()
        (e.g. capture_xhr, page_action, headless).

    Returns
    -------
    scrapling Response object.

    Raises
    ------
    BlockedError
        If all proxies fail or no proxies are available and the direct
        request also fails.
    """
    from scrapling.fetchers import StealthyFetcher  # type: ignore

    proxies = _load_proxies(proxies_file)

    # Build candidate list: [None (direct), proxy1, proxy2, ...]
    candidates: List[Optional[str]] = [None] + proxies

    last_exc: Optional[Exception] = None
    for attempt, proxy in enumerate(candidates[:MAX_RETRIES + 1]):
        try:
            fetch_kw = dict(
                block_webrtc=True,
                network_idle=True,
                **fetch_kwargs,
            )
            if proxy:
                fetch_kw["proxy"] = proxy

            response = StealthyFetcher.fetch(url, **fetch_kw)

            # Treat HTTP 4xx/5xx as a block (scrapling doesn't always raise)
            status = getattr(response, "status", 200)
            if status in (401, 403, 407, 429, 444) or status >= 500:
                raise BlockedError(f"HTTP {status} from {url}")

            return response

        except BlockedError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                print(f"[Scraper] Attempt {attempt + 1} failed ({exc}), retrying"
                      f"{' with proxy ' + proxy if proxy else ''}…")

    raise BlockedError(
        f"All {MAX_RETRIES + 1} attempts failed for {url}. Last error: {last_exc}"
    )


def download_video(url: str, dest_path: str, timeout: int = 60) -> None:
    """Download a video URL to dest_path.

    Uses urllib for simplicity — works for direct mp4/webm CDN links.
    For signed or cookie-gated URLs the caller must pass appropriate headers.
    """
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest_path, "wb") as out:
        out.write(resp.read())


def make_temp_video_path(suffix: str = ".mp4") -> str:
    """Return a path inside the system temp dir for a single video file."""
    from src.shared.runtime_paths import get_temp_dir
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="influencer_vid_", dir=get_temp_dir())
    os.close(fd)
    return path
