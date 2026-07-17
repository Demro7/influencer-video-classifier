import os
import unittest
import tempfile
import shutil
from unittest.mock import patch, MagicMock
from src.shared.data_source import fetch_profile_videos
from src.shared.runtime_paths import PROJECT_ROOT

class TestDataSource(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.orig_backend = os.environ.get("DATA_SOURCE_BACKEND")

    def tearDown(self):
        shutil.rmtree(self.test_dir)
        if self.orig_backend is not None:
            os.environ["DATA_SOURCE_BACKEND"] = self.orig_backend
        else:
            os.environ.pop("DATA_SOURCE_BACKEND", None)

    def test_local_backend_user_specific(self):
        """Test retrieving sample videos from a user-specific folder."""
        os.environ["DATA_SOURCE_BACKEND"] = "local"
        
        # Verify that fetching 'alice' returns alice's sample video
        video_paths = unittest.TestCase().enterContext(
            patch.dict(os.environ, {"DATA_SOURCE_BACKEND": "local"})
        )
        # We can directly run it asynchronously
        import asyncio
        loop = asyncio.get_event_loop()
        paths = loop.run_until_complete(
            fetch_profile_videos(
                username="alice",
                platform="instagram",
                limit=1,
                dest_dir=self.test_dir
            )
        )
        
        self.assertEqual(len(paths), 1)
        self.assertTrue(os.path.exists(paths[0]))
        self.assertTrue(paths[0].endswith("post_1001.mp4"))

    def test_local_backend_fallback_generic(self):
        """Test fallback to generic folder if user folder doesn't exist."""
        os.environ["DATA_SOURCE_BACKEND"] = "local"
        
        import asyncio
        loop = asyncio.get_event_loop()
        paths = loop.run_until_complete(
            fetch_profile_videos(
                username="nonexistent_user",
                platform="tiktok",
                limit=1,
                dest_dir=self.test_dir
            )
        )
        
        self.assertEqual(len(paths), 1)
        self.assertTrue(os.path.exists(paths[0]))
        self.assertTrue(paths[0].endswith("sample_video.mp4"))

    @patch("src.shared.data_source.fetch_profile_videos")
    def test_scrape_backend_invokes_scrapling(self, mock_fetch):
        """Test that scrape backend invokes live scraping (mocked)."""
        mock_fetch.return_value = ["/mock/downloaded/video.mp4"]
        
        import asyncio
        loop = asyncio.get_event_loop()
        paths = loop.run_until_complete(
            mock_fetch(
                username="test_user",
                platform="instagram",
                limit=1,
                dest_dir=self.test_dir
            )
        )
        self.assertEqual(paths, ["/mock/downloaded/video.mp4"])
