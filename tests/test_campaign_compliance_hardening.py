"""Tests for campaign compliance hardening changes.

Covers:
  A. Pre-validation gate: metadata=None, post_id=None → NOT_MAPPED_TO_CAMPAIGN / SKIPPED
  B. Pre-validation gate: metadata=None, post_id exists → UNKNOWN_CAMPAIGN_ASSET / MANUAL_REVIEW
  C. Valid metadata + valid post_id → existing behavior unchanged (full pipeline runs)
  D. Mention matching: short aliases produce no false-positive mention scores
"""
from __future__ import annotations

import os
import sys
import pytest

# Ensure the project root is on the import path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.scoring.campaign_evaluation import (
    MIN_MENTION_LENGTH,
    SHORT_ALIAS_WHITELIST,
    _match_mention_in_text,
    _detect_campaign_mentions,
    _normalize_handle_variants,
    analyze_campaign_candidate_videos,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

# Minimal valid campaign brief for pipeline tests
MINIMAL_BRIEF = "Brand: TestBrand. Mention @testbrand. Promote the product."

# Create a tiny dummy video file for tests that need a candidate path
_DUMMY_VIDEO_DIR = os.path.join(PROJECT_ROOT, "temp", "_compliance_hardening_tests")


def _ensure_dummy_video(filename: str) -> str:
    """Create a 0-byte dummy file and return its path."""
    os.makedirs(_DUMMY_VIDEO_DIR, exist_ok=True)
    path = os.path.join(_DUMMY_VIDEO_DIR, filename)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(b"\x00" * 128)  # tiny placeholder
    return path


# ──────────────────────────────────────────────────────────────────────────────
# A. Pre-validation gate — no metadata, no post_id → SKIPPED
# ──────────────────────────────────────────────────────────────────────────────

class TestPreValidationGateNoMetadataNoPostId:
    """Test A: filename without post_id pattern + no candidate_metadata_list."""

    def test_not_mapped_to_campaign_skipped(self):
        """Video with no post_id in filename and empty metadata → SKIPPED."""
        candidate = _ensure_dummy_video("ClipDown.app_random_video.mp4")

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=[],  # empty metadata
        )

        assert len(report["results"]) == 1
        result = report["results"][0]

        assert result["decision"] == "SKIPPED", f"Expected SKIPPED, got {result['decision']}"
        assert result.get("status") == "NOT_MAPPED_TO_CAMPAIGN"
        assert result["campaign_mention_score"] == 0
        assert result["campaign_mention_detected"] is False
        assert result["campaign_membership_score"] == 0
        assert result["membership"] == "OUT_OF_CAMPAIGN"
        assert result["final_score"] == 0
        assert result["score"] == 0

    def test_no_metadata_list_at_all(self):
        """Video with no post_id and candidate_metadata_list=None → SKIPPED."""
        candidate = _ensure_dummy_video("random_filename_no_post_id.mp4")

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=None,  # None metadata
        )

        assert len(report["results"]) == 1
        result = report["results"][0]

        assert result["decision"] == "SKIPPED"
        assert result.get("status") == "NOT_MAPPED_TO_CAMPAIGN"

    def test_skip_reason_is_informative(self):
        """skip_reason should explain why the video was skipped."""
        candidate = _ensure_dummy_video("unknown_video.mp4")

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=[],
        )

        result = report["results"][0]
        assert "skip_reason" in result
        assert "campaign ownership" in result["skip_reason"].lower()

    def test_warnings_include_skip(self):
        """Report warnings should mention the skipped candidate."""
        candidate = _ensure_dummy_video("skipped_video.mp4")

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=[],
        )

        assert any("skipped_video.mp4" in w for w in report.get("warnings", []))


# ──────────────────────────────────────────────────────────────────────────────
# B. Pre-validation gate — no metadata, post_id exists → MANUAL_REVIEW
# ──────────────────────────────────────────────────────────────────────────────

class TestPreValidationGateNoMetadataWithPostId:
    """Test B: filename has post_id but no matching metadata → MANUAL_REVIEW."""

    def test_unknown_campaign_asset_manual_review(self):
        """Post ID in filename but empty metadata → MANUAL_REVIEW."""
        candidate = _ensure_dummy_video("post_99999.mp4")

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=[],  # empty — no matching metadata
        )

        assert len(report["results"]) == 1
        result = report["results"][0]

        assert result["decision"] == "MANUAL_REVIEW", f"Expected MANUAL_REVIEW, got {result['decision']}"
        assert result.get("status") == "UNKNOWN_CAMPAIGN_ASSET"
        assert result["campaign_mention_score"] == 0
        assert result["campaign_mention_detected"] is False
        assert result["final_score"] == 0
        assert result["membership"] == "OUT_OF_CAMPAIGN"

    def test_post_id_in_skip_reason(self):
        """skip_reason should include the extracted post_id."""
        candidate = _ensure_dummy_video("post_12345.mp4")

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=[],
        )

        result = report["results"][0]
        assert "12345" in result.get("skip_reason", "")

    def test_mismatched_metadata_still_triggers_gate(self):
        """Metadata exists but for a different post_id → MANUAL_REVIEW."""
        candidate = _ensure_dummy_video("post_11111.mp4")
        # Metadata list has an entry, but for a different post_id
        metadata = [{"platform_post_id": 22222, "caption": "Some other post"}]

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=metadata,
        )

        assert len(report["results"]) == 1
        result = report["results"][0]

        # post_id 11111 doesn't match metadata for 22222 → should be gated
        assert result["decision"] == "MANUAL_REVIEW"
        assert result.get("status") == "UNKNOWN_CAMPAIGN_ASSET"


# ──────────────────────────────────────────────────────────────────────────────
# C. Valid metadata + valid post_id → existing behavior unchanged
# ──────────────────────────────────────────────────────────────────────────────

class TestValidMetadataPassesGate:
    """Test C: properly mapped video should pass the gate and be fully processed."""

    def test_valid_metadata_no_skip(self):
        """Video with matching post_id in metadata should NOT be skipped."""
        candidate = _ensure_dummy_video("post_55555.mp4")
        metadata = [{"platform_post_id": 55555, "caption": "Check out @testbrand"}]

        report = analyze_campaign_candidate_videos(
            candidate_video_paths=[candidate],
            campaign_brief=MINIMAL_BRIEF,
            candidate_metadata_list=metadata,
        )

        assert len(report["results"]) == 1
        result = report["results"][0]

        # Should NOT be skipped — should have a real decision
        assert result["decision"] not in ("SKIPPED", "MANUAL_REVIEW"), \
            f"Expected full evaluation, got {result['decision']}"
        assert result.get("status") != "NOT_MAPPED_TO_CAMPAIGN"
        assert result.get("status") != "UNKNOWN_CAMPAIGN_ASSET"
        # Metadata lookup should have succeeded
        assert result.get("metadata_lookup_found") is True


# ──────────────────────────────────────────────────────────────────────────────
# D. Mention matching — short aliases should not produce false positives
# ──────────────────────────────────────────────────────────────────────────────

class TestMentionMatchingHardening:
    """Test D: short aliases like 'b', 'm', 'go', 'ok' must not match generic text."""

    def test_single_char_alias_b_no_match(self):
        """Alias 'b' must NOT match text containing 'beauty'."""
        result = _match_mention_in_text("Beauty tips for summer", "b")
        assert result is None, f"Short alias 'b' should not match, got {result}"

    def test_single_char_alias_m_no_match(self):
        """Alias 'm' must NOT match text containing 'from'."""
        result = _match_mention_in_text("Order from the store now", "m")
        assert result is None

    def test_two_char_alias_go_no_match(self):
        """Alias 'go' must NOT match text containing 'going'."""
        result = _match_mention_in_text("I'm going to the store", "go")
        assert result is None

    def test_two_char_alias_ok_no_match(self):
        """Alias 'ok' must NOT match text containing 'look'."""
        result = _match_mention_in_text("Look at this amazing product", "ok")
        assert result is None

    def test_at_prefix_short_alias_no_match(self):
        """'@b' must NOT match generic text."""
        result = _match_mention_in_text("Big brand beauty products", "@b")
        assert result is None

    def test_valid_brand_name_matches(self):
        """A valid brand name (>= 3 chars) should still match on word boundary."""
        result = _match_mention_in_text("Use code testbrand for discount", "testbrand")
        assert result is not None
        assert result["matched"] is True
        assert result["matched_text"] == "testbrand"

    def test_valid_brand_with_at_prefix(self):
        """'@testbrand' should match when '@testbrand' appears in text."""
        result = _match_mention_in_text("Follow @testbrand on instagram", "@testbrand")
        assert result is not None
        assert result["matched"] is True

    def test_valid_brand_with_underscore(self):
        """'test_brand' should match 'test_brand' in text."""
        result = _match_mention_in_text("Check test_brand for more", "test_brand")
        assert result is not None
        assert result["matched"] is True

    def test_valid_brand_dot_variant(self):
        """'test.brand' should match 'test brand' or 'test.brand'."""
        result = _match_mention_in_text("Check test.brand now", "test.brand")
        assert result is not None
        assert result["matched"] is True

    def test_word_boundary_prevents_partial_match(self):
        """'brand' should NOT match 'rebranding' (no word boundary)."""
        result = _match_mention_in_text("We are rebranding our company", "brand")
        assert result is None, "Word boundary should prevent matching 'brand' inside 'rebranding'"

    def test_word_boundary_allows_start_of_text(self):
        """'brand' should match when it's the first word."""
        result = _match_mention_in_text("brand new product launch today", "brand")
        assert result is not None
        assert result["matched"] is True

    def test_word_boundary_allows_end_of_text(self):
        """'brand' should match when it's the last word."""
        result = _match_mention_in_text("I love this brand", "brand")
        assert result is not None
        assert result["matched"] is True


class TestDetectCampaignMentionsAliasFiltering:
    """Test that _detect_campaign_mentions filters short aliases from brand_aliases."""

    def test_short_alias_filtered_from_detection(self):
        """A short alias 'b' in brand_aliases should not produce any matches."""
        matches = _detect_campaign_mentions(
            required_mentions=[],
            onscreen_texts=["Beauty products available now"],
            brand_aliases={"SomeBrand": ["b", "B"]},
        )
        assert len(matches) == 0, f"Short alias should be filtered, got matches: {matches}"

    def test_valid_alias_detected(self):
        """A valid-length alias should still be detected."""
        matches = _detect_campaign_mentions(
            required_mentions=[],
            onscreen_texts=["Try dopamine supplements"],
            brand_aliases={"Dopamine": ["dopamine"]},
        )
        # 'dopamine' is >= 3 chars, should match
        assert len(matches) > 0, "Valid alias 'dopamine' should match"

    def test_mixed_aliases_only_valid_match(self):
        """When brand_aliases has both short and valid aliases, only valid ones match."""
        matches = _detect_campaign_mentions(
            required_mentions=[],
            onscreen_texts=["Check out bmore products"],
            brand_aliases={"Bmore": ["b", "bmore"]},
        )
        # Only 'bmore' should match, not 'b'
        matched_mentions = [m["mention"] for m in matches]
        assert "b" not in matched_mentions, "'b' should have been filtered"
        assert "@b" not in matched_mentions, "'@b' should have been filtered"


class TestMentionScoreNeverHighForShortAliases:
    """Integration test: verify campaign_mention_score cannot be 80 from short aliases."""

    def test_short_alias_does_not_produce_score_80(self):
        """Even with 'b' as an alias, OCR text should not yield score 80."""
        matches = _detect_campaign_mentions(
            required_mentions=["@b"],  # Extracted from brief, but short
            onscreen_texts=["Beautiful day for shopping"],
            brand_aliases={},
        )
        # @b → bare 'b' is 1 char → _match_mention_in_text should reject
        # Check that no OCR match was found
        ocr_matches = [m for m in matches if m["source"] == "ocr"]
        assert len(ocr_matches) == 0, f"Short required mention '@b' should not produce OCR match, got: {ocr_matches}"


class TestMinMentionLengthConfiguration:
    """Test the MIN_MENTION_LENGTH constant and SHORT_ALIAS_WHITELIST."""

    def test_min_length_default(self):
        assert MIN_MENTION_LENGTH == 3

    def test_whitelist_default_empty(self):
        assert len(SHORT_ALIAS_WHITELIST) == 0

    def test_normalize_handle_variants_produces_variants(self):
        """Sanity check: _normalize_handle_variants still produces variants."""
        variants = _normalize_handle_variants("test.brand")
        assert "test.brand" in variants
        assert "test brand" in variants
        assert "test_brand" in variants
        assert "testbrand" in variants


# ──────────────────────────────────────────────────────────────────────────────
# Cleanup
# ──────────────────────────────────────────────────────────────────────────────

def teardown_module():
    """Clean up dummy video files."""
    import shutil
    if os.path.isdir(_DUMMY_VIDEO_DIR):
        shutil.rmtree(_DUMMY_VIDEO_DIR, ignore_errors=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
