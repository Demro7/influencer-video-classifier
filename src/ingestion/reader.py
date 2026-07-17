"""
batch/reader.py
===============
Reads the input file — supports both:
  * Excel (.xlsx/.xls) with 3 sheets (Instagram, TikTok, Snapchat)
  * CSV (.csv) — single platform, detected from filename or defaults to "Instagram"

Each sheet/file must have columns: user_name, profile_link.
"""

from __future__ import annotations

import os
import re
from typing import List, TypedDict

import pandas as pd


class InfluencerRow(TypedDict):
    username: str
    profile_link: str
    platform: str


def load(file_path: str) -> List[InfluencerRow]:
    """Read influencers from an Excel (multi-sheet) or CSV (single-sheet) file.

    Parameters
    ----------
    file_path:
        Path to .xlsx/.xls (3 sheets) or .csv (single platform).

    Returns
    -------
    List of dicts with keys: username, profile_link, platform.
    """
    from src.ingestion.classification_task import normalize_classification_input
    
    normalized = normalize_classification_input(file_path)
    rows = []
    for r in normalized:
        # Legacy scraper receives user_name/profile_link,
        # but batch_run/api expect username/profile_link/platform.
        # We supply both canonical and legacy keys for absolute safety.
        rows.append({
            "username": r["username"],
            "user_name": r["username"],
            "profile_link": r["profile_url"],
            "profile_url": r["profile_url"],
            "platform": r["platform"]
        })
    return rows


def _detect_platform_from_filename(filename: str) -> str:
    name = filename.lower()
    if "instagram" in name:
        return "Instagram"
    if "tiktok" in name:
        return "TikTok"
    if "snapchat" in name or "snap" in name:
        return "Snapchat"
    return "Instagram"


def _load_csv(csv_path: str) -> List[InfluencerRow]:
    platform = _detect_platform_from_filename(os.path.basename(csv_path))
    df = pd.read_csv(csv_path)
    return _parse_df(df, platform)


def _load_excel(excel_path: str) -> List[InfluencerRow]:
    sheets: dict = pd.read_excel(excel_path, sheet_name=None)
    rows: List[InfluencerRow] = []
    for sheet_name, df in sheets.items():
        platform = sheet_name.strip()
        rows.extend(_parse_df(df, platform))
    return rows


def _parse_df(df: pd.DataFrame, platform: str) -> List[InfluencerRow]:
    df.columns = [c.strip().lower() for c in df.columns]

    if "user_name" not in df.columns or "profile_link" not in df.columns:
        raise ValueError(
            f"Missing required columns 'user_name' or 'profile_link'. "
            f"Found: {list(df.columns)}"
        )

    rows: List[InfluencerRow] = []
    for _, row in df.iterrows():
        username = str(row["user_name"]).strip()
        profile_link = str(row["profile_link"]).strip()
        if not username or username == "nan":
            continue
        rows.append(
            InfluencerRow(
                username=username,
                profile_link=profile_link,
                platform=platform,
            )
        )
    return rows
