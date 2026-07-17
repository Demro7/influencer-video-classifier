"""
batch/aggregator.py
===================
Weighted-confidence aggregation across multiple video classification results.

Given N (category, confidence) pairs — one per video — the final label is the
category whose per-video confidences sum to the highest total.  The reported
confidence percentage is that sum divided by the total across all videos.
"""

from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple

from src.shared.models import Category

CATEGORY_LABELS = {
    Category.CATEGORY_1: "Talking Head",
    Category.CATEGORY_2: "Face + Voice-Over",
    Category.CATEGORY_3: "Face + Music",
    Category.CATEGORY_4: "Voice-Over Only",
    Category.CATEGORY_5: "Music Only",
}


def aggregate(
    results: List[Tuple[Category, float]],
) -> Tuple[str, float]:
    """Return (label, confidence_pct) from per-video (category, confidence) pairs.

    Parameters
    ----------
    results:
        List of (Category, confidence_score) — one tuple per video.
        confidence_score must be in [0.0, 1.0].

    Returns
    -------
    label : str
        Human-readable category name of the winning category.
    confidence_pct : float
        Percentage of total confidence mass belonging to the winner (0–100).

    Notes
    -----
    If results is empty, returns ("Unknown", 0.0).
    If all confidences are zero, falls back to majority vote.
    """
    if not results:
        return "Unknown", 0.0

    # Sum confidence per category
    weight_by_cat: dict[Category, float] = defaultdict(float)
    for cat, conf in results:
        weight_by_cat[cat] += max(0.0, conf)

    total = sum(weight_by_cat.values())

    if total == 0.0:
        # Fallback: majority vote when all confidences are zero
        count_by_cat: dict[Category, int] = defaultdict(int)
        for cat, _ in results:
            count_by_cat[cat] += 1
        winner = max(count_by_cat, key=lambda c: count_by_cat[c])
        pct = round(count_by_cat[winner] / len(results) * 100, 1)
        return CATEGORY_LABELS[winner], pct

    winner = max(weight_by_cat, key=lambda c: weight_by_cat[c])
    pct = round(weight_by_cat[winner] / total * 100, 1)
    return CATEGORY_LABELS[winner], pct
