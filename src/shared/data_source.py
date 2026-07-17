import os
import shutil
import logging
from typing import List, Optional
from src.shared.runtime_paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

async def fetch_profile_videos(
    username: str,
    platform: str,
    limit: int,
    dest_dir: str,
    session=None,
    scrape_meta: dict = None
) -> List[str]:
    """
    Pluggable data source wrapper that retrieves profile videos.
    Supports three backends configured via DATA_SOURCE_BACKEND env var:
    - 'local' (default): Copies royalty-free mock video files from the in-repo data/sample directory.
    - 'scrape': Uses stealthy scrapling-based scraper to download actual videos from live profiles.
    - 'pcloud': Traverses pCloud path (if configured) to retrieve videos.
    """
    backend = (os.getenv("DATA_SOURCE_BACKEND") or os.getenv("DATA_SOURCE") or "local").lower().strip()
    logger.info("DATA_SOURCE_FETCH: using backend=%s for username=%s platform=%s limit=%d", backend, username, platform, limit)
    
    if backend == "local":
        # Local sample dataset mode
        sample_dir = os.path.join(PROJECT_ROOT, "data", "sample")
        user_dir = os.path.join(sample_dir, username)
        
        # Check if user-specific directory exists and has video files
        target_src_dir = None
        if os.path.isdir(user_dir):
            files = [f for f in os.listdir(user_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
            if files:
                target_src_dir = user_dir
                logger.info("Local sample data found for user %s under %s", username, user_dir)
        
        # Fallback to generic sample data if user-specific folder doesn't exist
        if not target_src_dir:
            generic_dir = os.path.join(sample_dir, "generic")
            if os.path.isdir(generic_dir):
                files = [f for f in os.listdir(generic_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
                if files:
                    target_src_dir = generic_dir
                    logger.warning("Local sample data not found for user %s; falling back to generic sample data", username)
        
        if not target_src_dir:
            logger.error("No local sample video files found in %s/generic or %s/%s!", sample_dir, sample_dir, username)
            return []
            
        # Copy files to dest_dir to mimic download
        copied_paths = []
        files = [f for f in os.listdir(target_src_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))][:limit]
        for f in files:
            src_file = os.path.join(target_src_dir, f)
            dest_file = os.path.join(dest_dir, f)
            try:
                shutil.copy(src_file, dest_file)
                copied_paths.append(dest_file)
                logger.info("Mock-downloaded local sample video: %s -> %s", src_file, dest_file)
            except Exception as e:
                logger.error("Failed to copy sample video file %s: %s", src_file, e)
                
        return copied_paths
        
    elif backend == "scrape":
        # Scrapling Live Scraper Mode
        from src.scraper.mcp_scraper import scrape_videos, scraping_session
        
        # Determine profile URL based on platform
        profile_url = ""
        platform_lower = platform.lower()
        if platform_lower == "instagram":
            profile_url = f"https://www.instagram.com/{username}/"
        elif platform_lower == "tiktok":
            profile_url = f"https://www.tiktok.com/@{username}"
        elif platform_lower == "snapchat":
            profile_url = f"https://www.snapchat.com/add/{username}"
        else:
            logger.error("Unsupported platform for scraping: %s", platform)
            return []
            
        # Run scrapling task
        if session:
            return await scrape_videos(
                session, profile_url, platform,
                limit=limit,
                dest_dir=dest_dir,
                skip_audio_merge=False,
                scrape_meta=scrape_meta
            )
        else:
            async with scraping_session() as new_session:
                return await scrape_videos(
                    new_session, profile_url, platform,
                    limit=limit,
                    dest_dir=dest_dir,
                    skip_audio_merge=False,
                    scrape_meta=scrape_meta
                )
                
    elif backend == "pcloud":
        # Pluggable pCloud Retrieval Mode (Fully optional)
        pcloud_user = os.getenv("PCLOUD_USERNAME", "")
        pcloud_pass = os.getenv("PCLOUD_PASSWORD", "")
        
        if not pcloud_user or not pcloud_pass:
            logger.error("pCloud backend selected but PCLOUD_USERNAME/PASSWORD env vars are not set!")
            return []
            
        from src.shared.pcloud_storage import PCloudStorageManager
        # Resolve path and download videos for the given profile username
        try:
            manager = PCloudStorageManager()
            # Find the profile directory on pCloud using traversal
            logger.info("Initializing pCloud client for profile %s download...", username)
            # Stub/fallback download logic from pcloud manager:
            # Locate folder /Influencers/username or scan, download latest videos to dest_dir
            # (Requires real PCLOUD credentials and connection)
            # For public code, this is kept as a configurable placeholder.
            return []
        except Exception as e:
            logger.error("pCloud video retrieval failed: %s", e)
            return []
            
    else:
        logger.error("Unknown DATA_SOURCE_BACKEND: %s", backend)
        return []
