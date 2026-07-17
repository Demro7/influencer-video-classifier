"""
batch/writer.py
===============
Writes classification results to an Excel file incrementally.

Results are accumulated in memory and flushed to disk via save().
Failed influencers (scraping errors) are tracked separately and written
to failed_list.xlsx so they can be retried later.
"""

from __future__ import annotations

import os
from typing import List

import pandas as pd


class ResultWriter:
    """Accumulates results and writes them to Excel on save()."""

    def __init__(self, output_path: str, failed_path: str | None = None) -> None:
        self.output_path = output_path
        self.failed_path = failed_path or _default_failed_path(output_path)
        self._rows: List[dict] = []
        self._failed: List[dict] = []

    def append(
        self,
        username: str,
        profile_link: str,
        platform: str,
        label: str,
        confidence: float,
    ) -> None:
        self._rows.append(
            {
                "user_name": username,
                "profile_link": profile_link,
                "platform": platform,
                "label": label,
                "confidence": f"{confidence:.1f}%",
            }
        )

    def append_failed(self, username: str, profile_link: str, platform: str, reason: str) -> None:
        self._failed.append(
            {
                "user_name": username,
                "profile_link": profile_link,
                "platform": platform,
                "reason": reason,
            }
        )

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)

        df = pd.DataFrame(self._rows)
        df.to_excel(self.output_path, index=False)
        print(f"[Writer] Saved {len(self._rows)} results → {self.output_path}")

        if self._failed:
            df_failed = pd.DataFrame(self._failed)
            df_failed.to_excel(self.failed_path, index=False)
            print(f"[Writer] Saved {len(self._failed)} failed → {self.failed_path}")

    @property
    def count(self) -> int:
        return len(self._rows)

    @property
    def failed_count(self) -> int:
        return len(self._failed)


def _default_failed_path(output_path: str) -> str:
    base, ext = os.path.splitext(output_path)
    return f"{base}_failed{ext}"
