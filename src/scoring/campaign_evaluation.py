from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np


CTA_PATTERNS = (
    # English CTAs
    "shop now",
    "use code",
    "order now",
    "link in bio",
    "visit",
    "buy now",
    "available at",
    # Arabic CTAs
    "اطلب الآن",
    "اطلبي الآن",
    "تسوقي الآن",
    "جربيه",
    "استخدمي الكود",
    "الرابط في البايو",
    "اطلبوه من",
    "متوفر في",
    "اطلبوها",
    "اطلبيها",
    "تلاقونها",
    "تلقونها",
    "الرابط بالبايو",
    "متوفره",
    "متوفرة",
    "على الموقع",
    "من الموقع",
    "استخدموا كود",
    "كود الخصم",
    # General English CTAs
    "learn more",
    "sign up",
    "subscribe",
    "download",
    "click",
    "swipe",
    "get yours",
)
OFFER_PATTERNS = (
    r"\b\d+\s?%\s?off\b",
    r"\bdiscount\b",
    r"\boffer\b",
    r"\bpromo\b",
    r"\bcode\b",
    r"\bcoupon\b",
    r"\bprice\b",
    r"\bfree\b",
    r"\bsale\b",
)
# Minimum character length for a mention/alias to be used in substring/word-boundary
# matching.  Aliases shorter than this are silently ignored unless they appear in
# SHORT_ALIAS_WHITELIST.  The guard prevents single-character or two-character
# terms (e.g. "b", "m", "go") from matching virtually any OCR/transcript text.
MIN_MENTION_LENGTH = 3

# Whitelist of legitimate short brand aliases that should bypass the minimum-
# length filter.  Add entries here if a real campaign brand has a 1–2 character
# official handle or alias.
SHORT_ALIAS_WHITELIST: set[str] = set()

STOP_WORDS = {
    "about",
    "after",
    "again",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "brief",
    "but",
    "campaign",
    "for",
    "from",
    "has",
    "have",
    "into",
    "its",
    "more",
    "must",
    "not",
    "our",
    "should",
    "that",
    "the",
    "this",
    "through",
    "with",
    "your",
}


SYNONYM_GROUPS = {
    "sugar_free": {
        "label": "Sugar free",
        "category": "ingredients",
        "keywords": [
            "بدون سكر", "من غير سكر", "خالي من السكر",
            "sugar free", "no sugar"
        ]
    },
    "hair_nails": {
        "label": "Hair and nails",
        "category": "benefits",
        "keywords": [
            "الشعر والأظافر", "الشعر والاظافر", "للشعر والأظافر", "للشعر والاظافر", "شعر واظافر",
            "hair and nails", "hair & nail", "hair nails"
        ]
    },
    "skin_glow": {
        "label": "Skin / glow",
        "category": "benefits",
        "keywords": [
            "البشرة", "نضارة", "إشراقة", "بشرة",
            "glow", "skin", "beauty"
        ]
    },
    "collagen_vit_c": {
        "label": "Collagen / Vitamin C",
        "category": "ingredients",
        "keywords": [
            "كولاجين", "الكولاجين", "collagen",
            "فيتامين سي", "vitamin c", "vit c"
        ]
    },
    "matcha_energy_focus": {
        "label": "Matcha / energy / focus",
        "category": "benefits",
        "keywords": [
            "ماتشا", "الماتشا", "matcha",
            "طاقة", "نشاط", "تركيز",
            "energy", "focus"
        ]
    },
    "apple_cider_digestion": {
        "label": "Apple cider / digestion",
        "category": "benefits",
        "keywords": [
            "خل التفاح", "ابل سايدر", "apple cider",
            "الهضم", "المعدة", "يساعد المعدة", "يدعم الهضم",
            "digestion", "digestive"
        ]
    },
    "made_in_canada": {
        "label": "Made in Canada",
        "category": "origin/country",
        "keywords": [
            "كندا", "كندي", "براند كندي", "صنع في كندا",
            "made in canada", "canadian"
        ]
    },
    "easy_daily_use": {
        "label": "Easy daily use",
        "category": "usage instructions",
        "keywords": [
            "سهل الاستخدام", "يومي", "روتين",
            "daily", "easy to use", "routine"
        ]
    },
    "gummies": {
        "label": "Gummies",
        "category": "product names",
        "keywords": [
            "جميز", "gummies", "gummy", "حلوى", "candy"
        ]
    },
    "cta": {
        "label": "CTA",
        "category": "CTA",
        "keywords": list(CTA_PATTERNS)
    }
}

_EMBEDDING_MODEL = None

CACHE_DIR = os.path.join("output", "campaign_evaluations", "cache")

def _get_video_cache_key(video_path: str) -> str:
    try:
        stat = os.stat(video_path)
        mtime = stat.st_mtime
        size = stat.st_size
        import hashlib
        h = hashlib.md5()
        h.update(f"{video_path}_{mtime}_{size}".encode("utf-8"))
        return h.hexdigest()
    except Exception:
        import hashlib
        h = hashlib.md5()
        h.update(video_path.encode("utf-8"))
        return h.hexdigest()

def _load_cache(key: str, suffix: str) -> Optional[Dict[str, Any]]:
    cache_path = os.path.join(CACHE_DIR, f"{key}_{suffix}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None

def _save_cache(key: str, suffix: str, data: Dict[str, Any]) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        cache_path = os.path.join(CACHE_DIR, f"{key}_{suffix}.json")
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


@dataclass
class TranscriptResult:
    transcript_status: str
    transcript_source: str
    transcript_text: str = ""
    language: str = ""
    segments: List[dict] = field(default_factory=list)
    error: str = ""
    
    # New quality/preprocessing fields
    whisper_model_used: str = ""
    transcription_language_forced: bool = False
    audio_preprocessing_status: str = "disabled"
    audio_preprocessing_error: str = ""
    whisper_initial_prompt_used: bool = False
    transcript_text_raw: str = ""
    transcript_quality_score: int = 0
    transcript_quality_notes: str = ""
    campaign_brief_hash: str = ""


@dataclass
class OCRResult:
    ocr_status: str
    onscreen_texts: List[str] = field(default_factory=list)
    sampled_frame_count: int = 0
    error: str = ""
    ocr_engine_used: str = "easyocr"
    ocr_languages_used: str = "en"
    arabic_ocr_enabled: bool = False
    arabic_ocr_available: bool = False
    ocr_fallback_used: bool = False
    ocr_preprocessing_used: bool = False
    ocr_variants_per_frame: int = 1
    ocr_text_count_before_filter: int = 0
    ocr_text_count_after_filter: int = 0
    ocr_error: str = ""
    ocr_engine_warning: str = ""
    python_executable: str = ""
    ocr_engine_import_path: str = ""



def _clamp_score(value: float) -> int:
    if math.isnan(value) or math.isinf(value):
        return 0
    return int(round(max(0.0, min(100.0, value))))


def _read_text_value(value: Optional[str]) -> str:
    if not value:
        return ""
    normalized = os.path.normpath(value)
    if os.path.isfile(normalized):
        return Path(normalized).read_text(encoding="utf-8", errors="replace")
    return value


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _tokens(text: str) -> List[str]:
    return [
        token
        for token in re.findall(r"[a-zA-Z0-9#][a-zA-Z0-9#_-]{2,}", _normalize_text(text))
        if token not in STOP_WORDS
    ]


def _keyword_list(text: str, limit: int = 20) -> List[str]:
    counts = Counter(_tokens(text))
    return [word for word, _ in counts.most_common(limit)]


def _extract_hashtags(text: str) -> List[str]:
    return sorted(set(re.findall(r"#[\w-]+", text or "", flags=re.IGNORECASE)), key=str.lower)


def _extract_required_points(brief: str) -> List[str]:
    if not brief:
        return []
        
    # 1. Structured Brief Check
    if "Required Talking Points:" in brief:
        points = []
        lines = brief.split("\n")
        in_section = False
        for line in lines:
            line_strip = line.strip()
            if not line_strip:
                continue
            if line_strip.startswith("Required Talking Points:"):
                in_section = True
                continue
            if in_section:
                if any(line_strip.startswith(h) for h in ["Forbidden / Do Not Mention:", "Publishing Channels:", "CTA:", "Visual Style Instructions:", "Campaign Type:", "Campaign Rules:"]):
                    break
                bullet_match = re.match(r'^\s*[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•]\s*(.*)', line_strip)
                if bullet_match:
                    pt = bullet_match.group(1).strip()
                    if pt:
                        points.append(pt)
        return points[:12]
        
    # 2. Raw Brief Check
    points: List[str] = []
    for raw in brief.splitlines():
        line = raw.strip(" \t-*0123456789.)")
        if not line:
            continue
        lower = line.lower()
        # Skip if the line is actually a structured rule
        if any(rule_key in lower for rule_key in ["face required", "cta required", "product-only", "brand visibility", "reference driven", "strictness"]):
            continue
        if any(marker in lower for marker in ("required", "must mention", "talking point", "key message")):
            parts = re.split(r":|-", line, maxsplit=1)
            points.append(parts[-1].strip() if parts else line)
    return points[:12]


def _extract_forbidden_claims(brief: str) -> List[str]:
    if not brief:
        return []
    
    # 1. Structured Brief Check
    if "Forbidden / Do Not Mention:" in brief:
        points = []
        lines = brief.split("\n")
        in_section = False
        for line in lines:
            line_strip = line.strip()
            if not line_strip:
                continue
            if line_strip.startswith("Forbidden / Do Not Mention:"):
                in_section = True
                continue
            if in_section:
                if any(line_strip.startswith(h) for h in ["Publishing Channels:", "CTA:", "Visual Style Instructions:", "Required Talking Points:", "Campaign Type:", "Campaign Rules:"]):
                    break
                bullet_match = re.match(r'^\s*[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•]\s*(.*)', line_strip)
                if bullet_match:
                    pt = bullet_match.group(1).strip()
                    if pt:
                        points.append(pt)
        # Normalize and clean points
        cleaned_points = []
        for pt in points:
            pt_clean = pt.strip().strip('"\' ')
            # Iteratively strip forbidden prefixes (e.g. "عدم ذكر انه" → strip "عدم ذكر" then "انه")
            prev = None
            while pt_clean != prev:
                prev = pt_clean
                pt_clean = re.sub(r'^(?:لا تذكر|عدم ذكر|ممنوع ذكر|تجنب ذكر|ممنوع|تجنب|انه|أنه|ان|أن)\s+', '', pt_clean).strip()
            # Split on "او"/"أو" (or) and commas to get individual terms
            parts = re.split(r'\s+(?:او|أو)\s+|[,\u060c]\s*', pt_clean)
            for part in parts:
                part = part.strip()
                if part == "دعوه":
                    part = "دعوة"
                elif part == "ضيافه":
                    part = "ضيافة"
                if part and any(c.isalnum() for c in part) and part not in cleaned_points:
                    if _is_valid_forbidden_claim(part):
                        cleaned_points.append(part)
        return cleaned_points[:12]
        
    # 2. Raw Brief Check
    claims: List[str] = []
    forbidden_markers = ["forbidden", "do not", "don't", "avoid", "must not", "عدم ذكر", "ممنوع ذكر", "تجنب ذكر", "لا تذكر"]
    required_markers = ["required", "must mention", "talking point", "key message", "يرجى ذكر", "يرجي ذكر", "لازم تذكر"]
    
    for raw in brief.splitlines():
        line = raw.strip()
        if not line:
            continue
        line_lower = line.lower()
        # Skip structured rule lines
        if any(rule_key in line_lower for rule_key in ["face required", "cta required", "product-only", "brand visibility", "reference driven", "strictness"]):
            continue
        # Skip if actually a required point line
        if any(rm in line_lower for rm in required_markers):
            continue
            
        if any(marker in line_lower for marker in forbidden_markers):
            matched_marker = None
            for marker in forbidden_markers:
                if marker in line_lower:
                    matched_marker = marker
                    break
            
            if matched_marker:
                idx = line_lower.find(matched_marker)
                content = line[idx + len(matched_marker):].strip()
                content = re.sub(r'^[:\-=]+', '', content).strip()
                boundary_match = re.split(r'[\.!\?;\u061f]+', content, maxsplit=1)
                forbidden_part = boundary_match[0].strip()
                
                if forbidden_part:
                    parts = re.split(r'\s+(?:او|أو)\s+|[,\u060c]\s*', forbidden_part)
                    for part in parts:
                        cleaned = part.strip().strip('"\' ')
                        cleaned = re.sub(r'^(?:لا تذكر|عدم ذكر|ممنوع ذكر|تجنب ذكر|ممنوع|تجنب|انه|أنه|ان|أن)\s+', '', cleaned).strip()
                        if cleaned == "دعوه":
                            cleaned = "دعوة"
                        elif cleaned == "ضيافه":
                            cleaned = "ضيافة"
                        if cleaned and any(c.isalnum() for c in cleaned) and not re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•,\s\.]+$', cleaned):
                            if cleaned not in claims and _is_valid_forbidden_claim(cleaned):
                                claims.append(cleaned)
    return claims[:12]


def _is_visual_requirement(text: str) -> bool:
    if not text:
        return False
    text_lower = text.lower()
    
    # Arabic visual / filming / display keywords
    arabic_visual_keywords = [
        "تصوير",      # filming/shooting
        "تغطية",      # coverage/covering
        "إظهار",      # showing/displaying
        "إبراز",      # highlighting/accentuating
        "جمال",       # beauty of/decor of
        "تفاصيل",     # details of
        "أجواء",      # atmosphere/vibes
        "الأجواء",
        "النهار",     # daytime
        "نهار",
        "تحضير",      # preparation/preparing
        "ديكور",      # decor
        "الديكور",
        "شعار",       # logo
        "الشعار",
        "تفاعل",      # interaction
        "التفاعل",
        "إضاءة",      # lighting
        "الإضاءة",
        "لقطات",      # shots
        "لقطه",       # shot
        "لقطة",
        "مكان",       # place/location
        "المكان",
        "فرع",        # branch
        "الفرع",
        "فيديو",      # video
        "صوت",        # audio/sound
        "لقطات تفصيلية",
        "لقطات متنوعة",
        "منوع",
        "تنوع"
    ]
    
    # English visual keywords
    english_visual_keywords = [
        "show", "visual", "scene", "decor", "atmosphere", "lighting", "filming",
        "shooting", "angle", "details", "detail shots", "display", "aesthetic",
        "vibe", "daytime", "preparing", "preparation", "variety", "interaction",
        "inside", "shot", "shots", "video", "clip", "pacing", "composition",
        "branch", "cafe", "restaurant", "menu"
    ]
    
    for kw in arabic_visual_keywords:
        if kw in text_lower:
            return True
            
    for kw in english_visual_keywords:
        if kw in text_lower:
            return True
            
    return False


def _is_section_header(text: str) -> bool:
    if not text:
        return False
    text_clean = text.strip().strip("-*•: ").lower()
    
    # List of bad headers
    bad_headers = [
        "المطلوب",
        "المطلوب (unboxing فيديو)",
        "المطلوب( unboxing فيديو)",
        "brief",
        "بريف مختصر",
        "suggested / recommended",
        "visual requirements",
        "visual style instructions",
        "suggested",
        "recommended",
        "المطلوب:"
    ]
    
    for bh in bad_headers:
        bh_clean = bh.strip().strip("-*•: ").lower()
        if text_clean == bh_clean or text_clean.startswith(bh_clean + ":") or text_clean.startswith(bh_clean):
            if len(text_clean) <= 45:
                return True
    return False



def _is_valid_forbidden_claim(pt: str) -> bool:
    if not pt:
        return False
    pt_norm = _normalize_arabic_text(pt).lower()
    allowed = [
        "دعوة", "دعوه", "ضيافة", "ضيافه", "تمت دعوتي", "تم دعوتي", 
        "ضيافة من", "ضيافه من", "زيارة مدفوعة", "زياره مدفوعه", 
        "زيارة مجانية", "زياره مجانيه", "مدفوع", "مجاني", "إعلان", "اعلان", "اعلان مدفوع",
        "invite", "invitation", "hospitality", "paid", "free", "sponsored", "ad", "promotion"
    ]
    return any(_normalize_arabic_text(term).lower() in pt_norm for term in allowed)


def _normalize_arabic_text(text: str) -> str:
    """Normalize Arabic letter variants and strip diacritics/zero-width chars."""
    if not text:
        return text
    # Strip Arabic diacritics (tashkeel: fathah, dammah, kasrah, sukun, shadda, tanwin)
    text = re.sub(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7-\u06E8\u06EA-\u06ED]', '', text)
    # Strip zero-width chars
    text = re.sub(r'[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]', '', text)
    # Normalize alef variants → ا
    text = re.sub(r'[\u0622\u0623\u0625\u0671]', '\u0627', text)  # آأإٱ → ا
    # Normalize teh marbuta → heh
    text = text.replace('\u0629', '\u0647')  # ة → ه
    # Normalize alef maksura → yeh
    text = text.replace('\u0649', '\u064A')  # ى → ي
    # Normalize waw with hamza
    text = text.replace('\u0624', '\u0648')  # ؤ → و
    # Normalize yeh with hamza
    text = text.replace('\u0626', '\u064A')  # ئ → ي
    return text


def _normalize_brand_token(token: str) -> str:
    """Normalize a brand token: strip punctuation, lowercase, normalize Arabic."""
    if not token:
        return ""
    # Strip common OCR noise characters
    token = re.sub(r'^[\[\](){}.,;:!?\'"\-_/\\@#$%^&*+=<>|~`]+', '', token)
    token = re.sub(r'[\[\](){}.,;:!?\'"\-_/\\@#$%^&*+=<>|~`]+$', '', token)
    token = _normalize_arabic_text(token)
    return token.lower().strip()


def _parse_brand_aliases_from_brief(brief: str) -> Dict[str, List[str]]:
    """Parse brand aliases directly from the campaign brief text."""
    if not brief:
        return {}
    
    brand_candidates = _extract_brand_candidates(brief)
    canonical_brand = brand_candidates[0] if brand_candidates else ""
    if not canonical_brand:
        return {}
        
    aliases = _parse_aliases_from_raw_text(brief)
    
    # Filter out canonical brand itself (case-sensitive)
    filtered_aliases = []
    for alias in aliases:
        if alias != canonical_brand and alias not in filtered_aliases:
            filtered_aliases.append(alias)
            
    if not filtered_aliases:
        return {}
    return {canonical_brand: filtered_aliases}


def _is_reference_driven_campaign(
    brief: str,
    brand_aliases: Optional[Dict[str, List[str]]] = None,
    reference_video_path: Optional[str] = None,
) -> bool:
    """Detect if this is a reference-driven campaign where visual similarity
    is the primary matching criterion, rather than explicit brand mentions.
    
    A campaign is reference-driven when:
    - A reference video is provided, AND
    - The brief has no clear extractable brand name, OR
    - The brief explicitly states reference-driven matching
    """
    if not reference_video_path:
        return False
    
    if not brief:
        return True  # No brief + reference video = reference-driven
        
    # Check visual/Arabic experience keywords
    keywords = ["زيارة", "تجربة", "فرع", "أجواء", "تصوير", "تغطية", "ديكور", "إضاءة", "قهوة", "حلويات"]
    if any(k in brief for k in keywords):
        return True
    
    # Check if brief explicitly states reference-driven
    brief_lower = _normalize_text(brief)
    ref_driven_patterns = [
        "reference driven", "reference-driven", "match reference",
        "similar to reference", "like the reference", "مثل المرجع",
        "مطابقة المرجع", "يشبه المرجع"
    ]
    for pat in ref_driven_patterns:
        if _normalize_text(pat) in brief_lower:
            return True
    
    # Check if brief has extractable brand candidates
    brand_candidates = _extract_brand_candidates(brief, brand_aliases)
    # Filter out generic words that aren't real brands
    real_brands = [b for b in brand_candidates 
                   if b.lower() not in {"campaign", "brief", "required", "brand", "product", "video"}]
    
    if not real_brands and len(brief.strip()) < 200:
        return True  # Short brief with no brand = reference-driven
    
    return False


def _normalize_for_comparison(text: str) -> str:
    if not text:
        return ""
    text = _normalize_arabic_text(text)
    text = text.lower().replace("@", " ")
    text = re.sub(r"[.,;:!?_\-+*()\[\]{}'\"/\\#]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _generate_brand_variants(brand: str, extra_aliases: List[str] = None) -> List[str]:
    variants = set()
    if not brand:
        return []
    
    variants.add(brand)
    variants.add(brand.lower())
    
    brand_stripped = brand.strip("@ ")
    variants.add(brand_stripped)
    variants.add(brand_stripped.lower())
    
    no_spaces = brand_stripped.replace(" ", "")
    variants.add(no_spaces)
    variants.add(no_spaces.lower())
    
    no_hyphen = brand_stripped.replace("-", "").replace("_", "")
    variants.add(no_hyphen)
    variants.add(no_hyphen.lower())
    variants.add(no_hyphen.replace(" ", ""))
    variants.add(no_hyphen.replace(" ", "").lower())
    
    with_space = brand_stripped.replace("-", " ").replace("_", " ")
    variants.add(with_space)
    variants.add(with_space.lower())
    variants.add(re.sub(r"\s+", " ", with_space).strip().lower())
    
    variants.add(f"@{no_spaces.lower()}")
    
    for text in [brand_stripped.lower(), no_spaces.lower()]:
        variants.add(text.replace('i', '1').replace('l', '1'))
        variants.add(text.replace('1', 'i'))
        variants.add(text.replace('o', '0'))
        variants.add(text.replace('0', 'o'))
        
    if extra_aliases:
        for alias in extra_aliases:
            variants.add(alias)
            variants.add(alias.lower())
            variants.add(alias.strip("@ ").lower())
            variants.add(alias.replace(" ", "").lower())
            
    return sorted(list(variants), key=len, reverse=True)


def _normalize_brand_aliases_in_text(text: str, brand_candidates: List[str], brand_aliases: Dict[str, List[str]] = None) -> str:
    if not text:
        return ""
    
    for brand in brand_candidates:
        aliases = None
        if brand_aliases:
            for k, v in brand_aliases.items():
                if k.lower() == brand.lower() or _normalize_for_comparison(k) == _normalize_for_comparison(brand):
                    aliases = v
                    break
                    
        variants = _generate_brand_variants(brand, aliases)
        for variant in sorted(variants, key=len, reverse=True):
            if variant.lower() == brand.lower():
                continue
            pattern = r'(?i)\b' + re.escape(variant) + r'\b'
            if variant.startswith("@"):
                pattern = r'(?i)(?:^|(?<=\s))' + re.escape(variant) + r'\b'
            text = re.sub(pattern, brand, text)
    return text


def _find_brand_in_text(text: str, brand: str, aliases: List[str] = None) -> Optional[Dict[str, Any]]:
    if not text or not brand:
        return None
    
    norm_text = _normalize_for_comparison(text)
    norm_brand = _normalize_for_comparison(brand)
    
    primary_variants = _generate_brand_variants(brand)
    alias_variants = []
    if aliases:
        for alias in aliases:
            alias_variants.extend(_generate_brand_variants(alias))
    alias_variants = [v for v in alias_variants if v not in primary_variants]
    
    for variant in primary_variants:
        norm_v = _normalize_for_comparison(variant)
        if not norm_v:
            continue
        pattern = r'(?:^|(?<=\s))' + re.escape(norm_v) + r'(?=$|(?=\s))'
        if re.search(pattern, norm_text):
            return {
                "matched": True,
                "matched_brand": brand,
                "matched_brand_aliases": [],
                "confidence": 100,
                "method": "exact"
            }
            
    for variant in alias_variants:
        norm_v = _normalize_for_comparison(variant)
        if not norm_v:
            continue
        pattern = r'(?:^|(?<=\s))' + re.escape(norm_v) + r'(?=$|(?=\s))'
        if re.search(pattern, norm_text):
            return {
                "matched": True,
                "matched_brand": brand,
                "matched_brand_aliases": [variant],
                "confidence": 95,
                "method": "alias"
            }
            
    # Substring match inside noisy token check (Arabic len >= 4, general len >= 5)
    is_arabic_brand = any('\u0600' <= char <= '\u06FF' for char in brand)
    if (is_arabic_brand and len(brand) >= 4) or (len(brand) >= 5):
        if norm_brand in norm_text:
            for token in norm_text.split():
                if norm_brand in token:
                    return {
                        "matched": True,
                        "matched_brand": brand,
                        "matched_brand_aliases": [],
                        "confidence": 90,
                        "method": "substring"
                    }
        for alias in aliases or []:
            norm_a = _normalize_for_comparison(alias)
            if not norm_a:
                continue
            is_arabic_alias = any('\u0600' <= char <= '\u06FF' for char in alias)
            if (is_arabic_alias and len(alias) >= 4) or (len(alias) >= 5):
                if norm_a in norm_text:
                    for token in norm_text.split():
                        if norm_a in token:
                            return {
                                "matched": True,
                                "matched_brand": brand,
                                "matched_brand_aliases": [alias],
                                "confidence": 85,
                                "method": "substring_alias"
                            }
                            
    if len(norm_brand) <= 3:
        return None
        
    tokens = norm_text.split()
    if not tokens:
        return None
        
    best_ratio = 0.0
    matched_sub = ""
    
    brand_word_count = len(norm_brand.split())
    min_w = max(1, brand_word_count - 1)
    max_w = brand_word_count + 1
    
    for w in range(min_w, max_w + 1):
        for i in range(len(tokens) - w + 1):
            window_str = " ".join(tokens[i : i + w])
            ratio = SequenceMatcher(None, window_str, norm_brand).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                matched_sub = window_str
                
            for alias in aliases or []:
                norm_a = _normalize_for_comparison(alias)
                if not norm_a:
                    continue
                ratio_a = SequenceMatcher(None, window_str, norm_a).ratio()
                if ratio_a > best_ratio:
                    best_ratio = ratio_a
                    matched_sub = window_str
                    
    threshold = 0.85 if len(norm_brand) <= 5 else 0.80
    if best_ratio >= threshold:
        confidence = int(best_ratio * 100)
        return {
            "matched": True,
            "matched_brand": brand,
            "matched_brand_aliases": [matched_sub] if matched_sub != norm_brand else [],
            "confidence": confidence,
            "method": "fuzzy"
        }
        
    return None


def _get_allowed_tokens_for_campaign(
    campaign_brief: str,
    reference_transcript: Optional[str] = None,
    brand_aliases: Optional[Dict[str, List[str]]] = None
) -> set[str]:
    allowed = set()
    
    brands = _extract_brand_candidates(campaign_brief, brand_aliases)
    if reference_transcript:
        brands = list(dict.fromkeys(brands + _extract_brand_candidates(reference_transcript, brand_aliases)))
    for b in brands:
        for token in _normalize_for_comparison(b).split():
            allowed.add(token)
            
    if brand_aliases:
        for alias_list in brand_aliases.values():
            for alias in alias_list:
                for token in _normalize_for_comparison(alias).split():
                    allowed.add(token)
                    
    keywords = _keyword_list(campaign_brief)
    for kw in keywords:
        for token in _normalize_for_comparison(kw).split():
            allowed.add(token)
            
    for cta in CTA_PATTERNS:
        for token in _normalize_for_comparison(cta).split():
            allowed.add(token)
            
    for pattern in OFFER_PATTERNS:
        for token in re.findall(r'[a-zA-Z0-9]+', pattern):
            allowed.add(token.lower())
            
    return allowed


def _clean_ocr_text(
    text: str,
    brand_candidates: List[str] = None,
    brand_aliases: Dict[str, List[str]] = None,
    allowed_tokens: set[str] = None
) -> str:
    if brand_candidates:
        text = _normalize_brand_aliases_in_text(text, brand_candidates, brand_aliases)
        
    tokens = text.split()
    cleaned_tokens = []
    
    for token in tokens:
        stripped = token.strip(".,;:!?@#$-_+*()[]{}'\"")
        if not stripped:
            continue
            
        stripped_lower = stripped.lower()
        if (len(stripped) >= 3 or 
            stripped.isdigit() or 
            (allowed_tokens and stripped_lower in allowed_tokens)):
            cleaned_tokens.append(token)
            
    return " ".join(cleaned_tokens)


def clean_ocr_texts(
    texts: Iterable[str],
    brand_candidates: List[str] = None,
    brand_aliases: Dict[str, List[str]] = None,
    allowed_tokens: set[str] = None
) -> List[str]:
    cleaned_list = []
    for text in texts:
        cleaned = _clean_ocr_text(text, brand_candidates, brand_aliases, allowed_tokens)
        if cleaned:
            cleaned_list.append(cleaned)
    return _dedupe_texts(cleaned_list)


TARGET_METADATA_TEXT_KEYS = {
    "caption", "title", "description", "text", "content", "shortcode", 
    "story_code", "username", "influencer_name", "link", "hashtags", "mentions"
}

def _extract_metadata_text_fields(d: Any, target_keys: set[str] = TARGET_METADATA_TEXT_KEYS) -> Dict[str, str]:
    """Recursively search dictionary/list for text-like fields and return key-value mapping."""
    extracted = {}
    if isinstance(d, dict):
        for k, v in d.items():
            k_lower = str(k).lower()
            if k_lower in target_keys:
                if isinstance(v, (str, int, float)):
                    extracted[str(k)] = str(v)
                elif isinstance(v, (list, tuple, set)):
                    str_elements = [str(x) for x in v if isinstance(x, (str, int, float))]
                    if str_elements:
                        extracted[str(k)] = "\n".join(str_elements)
            if isinstance(v, dict):
                extracted.update(_extract_metadata_text_fields(v, target_keys))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, (dict, list)):
                        extracted.update(_extract_metadata_text_fields(item, target_keys))
    elif isinstance(d, list):
        for item in d:
            if isinstance(item, (dict, list)):
                extracted.update(_extract_metadata_text_fields(item, target_keys))
    return extracted


def _extract_brief_mentions_and_hashtags(brief: str) -> tuple[List[str], List[str]]:
    """Find all explicit @handles and #hashtags, and extract handles in sections like 'المنشن:'."""
    import re
    if not brief:
        return [], []
        
    explicit_mentions = re.findall(r"@[A-Za-z0-9_.-]+", brief)
    explicit_hashtags = re.findall(r"#[A-Za-z0-9_أ-ي.-]+", brief)
    
    headers = [r"المنشن", r"منشن", r"instagram", r"tiktok", r"حساب"]
    extra_mentions = []
    for h in headers:
        pattern = re.compile(rf"{h}\s*[:：\-–]?\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
        for match in pattern.finditer(brief):
            val = match.group(1).strip()
            if val and not val.startswith("@") and not val.startswith("#"):
                val = val.rstrip(".")
                if val:
                    extra_mentions.append(f"@{val}")
                    
    all_mentions = []
    seen = set()
    for m in explicit_mentions + extra_mentions:
        m_lower = m.lower()
        if m_lower not in seen:
            seen.add(m_lower)
            all_mentions.append(m)
            
    all_hashtags = []
    seen_hash = set()
    for h in explicit_hashtags:
        h_lower = h.lower()
        if h_lower not in seen_hash:
            seen_hash.add(h_lower)
            all_hashtags.append(h)
            
    return all_mentions, all_hashtags


def _normalize_handle_variants(handle: str) -> List[str]:
    """Generate various normalized forms of a handle for flexible mention matching."""
    h = handle.lower().strip()
    if h.startswith("@"):
        h = h[1:]
    
    variants = [h]
    v_space = h.replace("_", " ").replace(".", " ")
    variants.append(v_space)
    variants.append(h.replace(".", "_"))
    variants.append(h.replace("_", "."))
    variants.append(h.replace("_", "").replace(".", ""))
    
    if "resturant" in h:
        variants.append(h.replace("resturant", "restaurant"))
        variants.append(v_space.replace("resturant", "restaurant"))
    if "restaurant" in h:
        variants.append(h.replace("restaurant", "resturant"))
        variants.append(v_space.replace("restaurant", "resturant"))

    deduped = []
    seen = set()
    for v in variants:
        v_clean = v.strip()
        if v_clean and v_clean not in seen:
            seen.add(v_clean)
            deduped.append(v_clean)
    return deduped


def _match_mention_in_text(text: str, mention: str) -> Optional[Dict[str, Any]]:
    """Match a mention handle in text using word-boundary matching.
    
    Uses regex word boundaries instead of simple substring containment to
    prevent short aliases (e.g. "b") from matching any text that contains
    that character.  Variants shorter than MIN_MENTION_LENGTH are skipped
    unless the original mention is in SHORT_ALIAS_WHITELIST.
    """
    if not text or not mention:
        return None
        
    variants = _normalize_handle_variants(mention)
    
    # Determine the "bare" form (without @ prefix) for length checking
    bare_mention = mention.lstrip("@").lstrip("#").strip()
    is_whitelisted = bare_mention.lower() in {w.lower() for w in SHORT_ALIAS_WHITELIST}
    
    # Filter out variants that are too short to match safely
    if not is_whitelisted:
        variants = [v for v in variants if len(v) >= MIN_MENTION_LENGTH]
    if not variants:
        return None
        
    text_lower = text.lower()
    text_spaced = text_lower.replace("_", " ").replace(".", " ")
    
    for variant in variants:
        # Build a word-boundary pattern.  We allow @/# as left-boundary
        # anchors and common punctuation as right-boundary terminators.
        escaped = re.escape(variant)
        pattern = rf'(?:^|(?<=\s)|(?<=@)|(?<=#)){escaped}(?=$|\s|[.,!?;:\)\]"\'>])'
        
        m = re.search(pattern, text_lower)
        if not m:
            m = re.search(pattern, text_spaced)
        
        if m:
            # Recover the matched text from the original (un-lowered) text
            matched_text = text[m.start():m.end()]
            return {
                "matched": True,
                "mention": mention,
                "matched_text": matched_text,
                "confidence": 1.0
            }
            
    return None


def _detect_campaign_mentions(
    required_mentions: List[str],
    *,
    onscreen_texts: Sequence[str] = (),
    raw_onscreen_texts: Sequence[str] = (),
    transcript_text: str = "",
    transcript_text_raw: str = "",
    caption: str = "",
    candidate_metadata: Optional[Dict[str, Any]] = None,
    raw_post: Optional[Dict[str, Any]] = None,
    filename: str = "",
    brand_aliases: Optional[Dict[str, List[str]]] = None,
) -> List[Dict[str, Any]]:
    """Detect official campaign mentions across all sources."""
    matches = []
    seen = set()
    
    sources_text = [
        ("ocr", "\n".join(list(onscreen_texts or []) + list(raw_onscreen_texts or []))),
        ("transcript", f"{transcript_text or ''}\n{transcript_text_raw or ''}"),
        ("caption", caption or ""),
        ("filename", filename or ""),
    ]
    
    metadata_strs = []
    if candidate_metadata:
        meta_fields = _extract_metadata_text_fields(candidate_metadata)
        metadata_strs.extend(meta_fields.values())
        
    if raw_post:
        post_fields = _extract_metadata_text_fields(raw_post)
        metadata_strs.extend(post_fields.values())
        
    if metadata_strs:
        sources_text.append(("metadata", "\n".join(metadata_strs)))
        
    # Build list of all target terms to match: required_mentions + aliases
    all_target_terms = list(required_mentions)
    if brand_aliases:
        for aliases in brand_aliases.values():
            for alias in aliases:
                # Skip aliases shorter than MIN_MENTION_LENGTH unless whitelisted
                bare = alias.lstrip("@").lstrip("#").strip()
                if len(bare) < MIN_MENTION_LENGTH and bare.lower() not in {w.lower() for w in SHORT_ALIAS_WHITELIST}:
                    continue
                all_target_terms.append(alias)
                if not alias.startswith("@"):
                    all_target_terms.append(f"@{alias}")
                    
    # Unique target terms preserving order
    unique_target_terms = []
    seen_terms = set()
    for t in all_target_terms:
        t_low = t.lower()
        if t_low not in seen_terms:
            seen_terms.add(t_low)
            unique_target_terms.append(t)
            
    for term in unique_target_terms:
        for src_name, src_val in sources_text:
            if not src_val:
                continue
            match_res = _match_mention_in_text(src_val, term)
            if match_res:
                key = (term.lower(), src_name)
                if key not in seen:
                    seen.add(key)
                    if src_name in ("ocr", "transcript"):
                        confidence = 1.0
                        mapped_src = src_name
                    elif src_name in ("caption", "metadata"):
                        confidence = 0.7
                        mapped_src = "metadata"
                    else: # filename
                        confidence = 0.3
                        mapped_src = src_name
                    matches.append({
                        "mention": term,
                        "matched_text": match_res["matched_text"],
                        "source": mapped_src,
                        "confidence": confidence
                    })
                    
    return matches


def _detect_campaign_hashtags(
    required_hashtags: List[str],
    *,
    onscreen_texts: Sequence[str] = (),
    raw_onscreen_texts: Sequence[str] = (),
    transcript_text: str = "",
    transcript_text_raw: str = "",
    caption: str = "",
    candidate_metadata: Optional[Dict[str, Any]] = None,
    raw_post: Optional[Dict[str, Any]] = None,
    filename: str = "",
) -> List[Dict[str, Any]]:
    """Detect official campaign hashtags across all sources."""
    matches = []
    seen = set()
    
    sources_text = [
        ("ocr", "\n".join(list(onscreen_texts or []) + list(raw_onscreen_texts or []))),
        ("transcript", f"{transcript_text or ''}\n{transcript_text_raw or ''}"),
        ("caption", caption or ""),
        ("filename", filename or ""),
    ]
    
    metadata_strs = []
    if candidate_metadata:
        meta_fields = _extract_metadata_text_fields(candidate_metadata)
        metadata_strs.extend(meta_fields.values())
        
    if raw_post:
        post_fields = _extract_metadata_text_fields(raw_post)
        metadata_strs.extend(post_fields.values())
        
    if metadata_strs:
        sources_text.append(("metadata", "\n".join(metadata_strs)))
        
    for hashtag in required_hashtags:
        h_norm = hashtag.lower().strip()
        h_no_hash = h_norm[1:] if h_norm.startswith("#") else h_norm
        
        for src_name, src_val in sources_text:
            if not src_val:
                continue
            src_lower = src_val.lower()
            if h_norm in src_lower or (h_no_hash and h_no_hash in src_lower):
                key = (hashtag.lower(), src_name)
                if key not in seen:
                    seen.add(key)
                    if src_name in ("ocr", "transcript"):
                        confidence = 1.0
                        mapped_src = src_name
                    elif src_name in ("caption", "metadata"):
                        confidence = 0.7
                        mapped_src = "metadata"
                    else: # filename
                        confidence = 0.3
                        mapped_src = src_name
                    matches.append({
                        "hashtag": hashtag,
                        "matched_text": hashtag,
                        "source": mapped_src,
                        "confidence": confidence
                    })
                    
    return matches


def _extract_brand_candidates(brief: str, brand_aliases: Optional[Dict[str, List[str]]] = None) -> List[str]:
    candidates: List[str] = []
    for pattern in (
        r"\bbrand\s*(?:name)?\s*[:=-]\s*([^\n,.;]+)",
        r"\bclient\s*[:=-]\s*([^\n,.;]+)",
        r"\bproduct\s*[:=-]\s*([^\n,.;]+)",
    ):
        candidates.extend(match.group(1).strip() for match in re.finditer(pattern, brief or "", flags=re.IGNORECASE))
    title_words = re.findall(r"\b[A-Z][A-Za-z0-9&'-]*(?:\s+[A-Z][A-Za-z0-9&'-]*){0,3}\b", brief or "")
    candidates.extend(title_words[:5])
    cleaned = []
    for candidate in candidates:
        value = candidate.strip(" -:,.")
        if brand_aliases:
            normalized_val = _normalize_for_comparison(value)
            for canonical, aliases in brand_aliases.items():
                canon_norm = _normalize_for_comparison(canonical)
                alias_norms = [_normalize_for_comparison(a) for a in aliases]
                if normalized_val == canon_norm or normalized_val in alias_norms:
                    value = canonical
                    break
        if value and value.lower() not in {"campaign", "brief", "required", "brand"}:
            cleaned.append(value)
    return list(dict.fromkeys(cleaned))


def _extract_top_ocr_campaign_terms(
    onscreen_texts: Sequence[str],
    brand_candidates: List[str],
    brand_aliases: Optional[Dict[str, List[str]]],
    brief_keywords: List[str],
    cta_patterns: Sequence[str],
    offer_patterns: Sequence[str],
) -> List[str]:
    top_terms = []
    for line in onscreen_texts:
        matched_brand_found = False
        for brand in brand_candidates:
            aliases = None
            if brand_aliases:
                for k, v in brand_aliases.items():
                    if k.lower() == brand.lower() or _normalize_for_comparison(k) == _normalize_for_comparison(brand):
                        aliases = v
                        break
            if _find_brand_in_text(line, brand, aliases):
                matched_brand_found = True
                break
                
        keyword_found = False
        for kw in brief_keywords:
            if _contains_phrase(line, kw):
                keyword_found = True
                break
                
        cta_found = False
        for cta in cta_patterns:
            if _contains_phrase(line, cta):
                cta_found = True
                break
                
        offer_found = False
        for pattern in offer_patterns:
            if re.search(pattern, line, flags=re.IGNORECASE):
                offer_found = True
                break
                
        if matched_brand_found or keyword_found or cta_found or offer_found:
            top_terms.append(line)
            
    return _dedupe_texts(top_terms)


def _contains_phrase(haystack: str, phrase: str) -> bool:
    phrase = phrase.strip()
    if not phrase:
        return False
    return _normalize_text(phrase) in _normalize_text(haystack)


def _get_embedding_model() -> Optional[Any]:
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL

    enable_env = os.getenv("CAMPAIGN_ENABLE_SEMANTIC_EMBEDDINGS", "false").lower() in ("true", "1", "yes")
    if not enable_env:
        return None

    try:
        from sentence_transformers import SentenceTransformer
        _EMBEDDING_MODEL = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        return _EMBEDDING_MODEL
    except ImportError:
        return None
    except Exception as exc:
        print(f"Failed to load sentence-transformers model: {exc}")
        return None


def _slugify(text: str) -> str:
    text = text.lower().replace("@", " ")
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[-\s]+", "_", text).strip("_")


def _extract_campaign_talking_points(campaign_brief: str, brand_aliases: Optional[Dict[str, List[str]]] = None) -> List[Dict[str, Any]]:
    talking_points = []
    seen_ids = set()

    # 1. Brand mentions (brand_mention)
    brands = _extract_brand_candidates(campaign_brief, brand_aliases)
    for brand in brands:
        tp_id = "brand_mention"
        if tp_id not in seen_ids:
            seen_ids.add(tp_id)
            talking_points.append({
                "id": tp_id,
                "label": "Brand mention",
                "source_text": brand,
                "category": "brand mention"
            })

    # 2. Predefined Synonym Groups
    brief_lower = _normalize_for_comparison(campaign_brief)
    for group_id, group_info in SYNONYM_GROUPS.items():
        if group_id == "cta":
            continue
        for kw in group_info["keywords"]:
            norm_kw = _normalize_for_comparison(kw)
            if not norm_kw:
                continue
            pattern = r'(?:^|(?<=\s))' + re.escape(norm_kw) + r'(?=$|(?=\s))'
            if re.search(pattern, brief_lower):
                if group_id not in seen_ids:
                    seen_ids.add(group_id)
                    talking_points.append({
                        "id": group_id,
                        "label": group_info["label"],
                        "source_text": kw,
                        "category": group_info["category"]
                    })
                break

    # 3. Required points from brief
    req_points = _extract_required_points(campaign_brief)
    req_points = _clean_required_talking_points(req_points)
    for req in req_points:
        norm_req = _normalize_for_comparison(req)
        already_covered = False
        for tp in talking_points:
            norm_tp = _normalize_for_comparison(tp["source_text"])
            if norm_tp in norm_req or norm_req in norm_tp:
                already_covered = True
                break
        
        if not already_covered:
            slug = _slugify(req)
            if slug and slug != "no":
                tp_id = "req_" + slug[:30]
                if tp_id not in seen_ids and tp_id != "req_no" and tp_id != "req_":
                    seen_ids.add(tp_id)
                    category = "benefits"
                    req_lower = req.lower()
                    if any(x in req_lower for x in ("ingredient", "collagen", "vitamin", "matcha", "acid")):
                        category = "ingredients"
                    elif any(x in req_lower for x in ("use", "usage", "direction", "daily", "routine", "how to")):
                        category = "usage instructions"
                    elif any(x in req_lower for x in ("made in", "canada", "canadian", "origin", "country")):
                        category = "origin/country"
                    elif any(x in req_lower for x in ("product", "gummy", "gummies", "candy")):
                        category = "product names"
                    elif any(x in req_lower for x in ("offer", "discount", "code", "coupon", "price", "sale", "free")):
                        category = "offer/code/price"

                    talking_points.append({
                        "id": tp_id,
                        "label": req,
                        "source_text": req,
                        "category": category
                    })

    # 4. CTA
    has_cta_in_brief = False
    for cta_phrase in CTA_PATTERNS:
        norm_cta = _normalize_for_comparison(cta_phrase)
        pattern = r'(?:^|(?<=\s))' + re.escape(norm_cta) + r'(?=$|(?=\s))'
        if re.search(pattern, brief_lower):
            has_cta_in_brief = True
            break
    if has_cta_in_brief or "cta" in brief_lower or "call to action" in brief_lower:
        tp_id = "cta"
        if tp_id not in seen_ids:
            seen_ids.add(tp_id)
            talking_points.append({
                "id": tp_id,
                "label": "CTA",
                "source_text": "Call to Action",
                "category": "CTA"
            })

    # 5. Forbidden / off-brief claims
    forb_claims = _extract_forbidden_claims(campaign_brief)
    cleaned_forb = []
    for f in forb_claims:
        f_strip = f.strip()
        if not f_strip:
            continue
        if f_strip.lower() in ["no", "yes", "none", "null", "true", "false", "لا", "نعم"]:
            continue
        if re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•,\s\.]+$', f_strip):
            continue
        if f_strip not in cleaned_forb:
            cleaned_forb.append(f_strip)
    forb_claims = cleaned_forb

    for forb in forb_claims:
        slug = _slugify(forb)
        if slug:
            tp_id = "forb_" + slug[:30]
            if tp_id not in seen_ids and tp_id != "forb_":
                seen_ids.add(tp_id)
                talking_points.append({
                    "id": tp_id,
                    "label": forb,
                    "source_text": forb,
                    "category": "forbidden/off-brief claims"
                })

    return talking_points


def _check_point_coverage(
    text: str,
    tp: Dict[str, Any],
    brand_candidates: List[str] = None,
    brand_aliases: Dict[str, List[str]] = None,
    embedding_model: Any = None
) -> Dict[str, Any]:
    if not text:
        return {"status": "missing", "score": 0, "match_type": "none", "matched_text": ""}

    norm_text = _normalize_for_comparison(text)
    norm_source = _normalize_for_comparison(tp["source_text"])

    # 1. Brand mention special case
    if tp["id"] == "brand_mention":
        for brand in brand_candidates or []:
            aliases = brand_aliases.get(brand) if brand_aliases else None
            brand_match = _find_brand_in_text(text, brand, aliases)
            if brand_match:
                m_type = "exact" if brand_match["method"] == "exact" else ("synonym" if brand_match["method"] == "alias" else "fuzzy")
                matched_str = brand_match["matched_brand"]
                if brand_match.get("matched_brand_aliases"):
                    matched_str = brand_match["matched_brand_aliases"][0]
                return {
                    "status": "covered",
                    "score": brand_match["confidence"],
                    "match_type": m_type,
                    "matched_text": matched_str
                }
        return {"status": "missing", "score": 0, "match_type": "none", "matched_text": ""}

    # 2. CTA special case
    if tp["id"] == "cta":
        for cta_phrase in CTA_PATTERNS:
            norm_cta = _normalize_for_comparison(cta_phrase)
            if norm_cta and re.search(r'(?:^|(?<=\s))' + re.escape(norm_cta) + r'(?=$|(?=\s))', norm_text):
                matched_seg = cta_phrase
                match = re.search(r'(?i)\b' + re.escape(cta_phrase) + r'\b', text)
                if match:
                    matched_seg = match.group(0)
                return {"status": "covered", "score": 100, "match_type": "synonym", "matched_text": matched_seg}
        return {"status": "missing", "score": 0, "match_type": "none", "matched_text": ""}

    # 3. Exact match
    if norm_source and re.search(r'(?:^|(?<=\s))' + re.escape(norm_source) + r'(?=$|(?=\s))', norm_text):
        matched_str = tp["source_text"]
        match = re.search(r'(?i)\b' + re.escape(tp["source_text"]) + r'\b', text)
        if match:
            matched_str = match.group(0)
        return {"status": "covered", "score": 100, "match_type": "exact", "matched_text": matched_str}

    # 4. Synonym match
    if tp["id"] in SYNONYM_GROUPS:
        for kw in SYNONYM_GROUPS[tp["id"]]["keywords"]:
            norm_kw = _normalize_for_comparison(kw)
            if norm_kw and re.search(r'(?:^|(?<=\s))' + re.escape(norm_kw) + r'(?=$|(?=\s))', norm_text):
                matched_seg = kw
                match = re.search(r'(?i)\b' + re.escape(kw) + r'\b', text)
                if match:
                    matched_seg = match.group(0)
                return {"status": "covered", "score": 100, "match_type": "synonym", "matched_text": matched_seg}

    # 5. Semantic Match (Sentence Transformers)
    chunks = [c.strip() for c in re.split(r'[.!?\n]+', text) if len(c.strip()) > 5]
    if embedding_model and chunks:
        try:
            tp_emb = embedding_model.encode(tp["source_text"])
            chunk_embs = embedding_model.encode(chunks)
            tp_emb_norm = tp_emb / np.linalg.norm(tp_emb)
            best_sim = -1.0
            best_chunk = ""
            for chunk, emb in zip(chunks, chunk_embs):
                emb_norm = emb / np.linalg.norm(emb)
                sim = float(np.dot(tp_emb_norm, emb_norm))
                if sim > best_sim:
                    best_sim = sim
                    best_chunk = chunk
            if best_sim >= 0.75:
                return {"status": "covered", "score": int(round(best_sim * 100)), "match_type": "semantic", "matched_text": best_chunk}
            elif best_sim >= 0.62:
                return {"status": "partial", "score": int(round(best_sim * 100)), "match_type": "semantic", "matched_text": best_chunk}
        except Exception as semantic_exc:
            print(f"Error during semantic matching: {semantic_exc}")

    # 6. Fuzzy SequenceMatcher sliding window
    words = norm_text.split()
    norm_source_words = norm_source.split()
    n_source = len(norm_source_words)
    if n_source > 0 and len(words) >= n_source:
        best_ratio = 0.0
        best_window = ""
        min_w = max(1, n_source - 1)
        max_w = n_source + 1
        for w in range(min_w, max_w + 1):
            for i in range(len(words) - w + 1):
                window_str = " ".join(words[i : i + w])
                ratio = SequenceMatcher(None, window_str, norm_source).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_window = window_str
        threshold_covered = 0.85 if len(norm_source) <= 5 else 0.80
        threshold_partial = 0.65 if len(norm_source) <= 5 else 0.60
        if best_ratio >= threshold_covered:
            return {"status": "covered", "score": int(best_ratio * 100), "match_type": "fuzzy", "matched_text": best_window}
        elif best_ratio >= threshold_partial:
            return {"status": "partial", "score": int(best_ratio * 100), "match_type": "fuzzy", "matched_text": best_window}

    # 7. Token overlap matching
    tp_tokens = _tokens(tp["source_text"])
    candidate_tokens = _tokens(text)
    if tp_tokens and candidate_tokens:
        overlap = set(tp_tokens) & set(candidate_tokens)
        if len(overlap) == len(tp_tokens):
            return {"status": "covered", "score": 90, "match_type": "fuzzy", "matched_text": " ".join(overlap)}
        elif len(overlap) >= 2 or (len(tp_tokens) == 1 and overlap):
            overlap_ratio = len(overlap) / len(tp_tokens)
            if overlap_ratio >= 0.5:
                return {"status": "partial", "score": int(overlap_ratio * 100), "match_type": "fuzzy", "matched_text": " ".join(overlap)}

    return {"status": "missing", "score": 0, "match_type": "none", "matched_text": ""}


def _text_similarity(a: str, b: str) -> int:
    a_norm = _normalize_text(a)
    b_norm = _normalize_text(b)
    if not a_norm or not b_norm:
        return 0
    a_tokens = set(_tokens(a_norm))
    b_tokens = set(_tokens(b_norm))
    overlap = len(a_tokens & b_tokens) / len(a_tokens | b_tokens) if a_tokens and b_tokens else 0.0
    sequence = SequenceMatcher(None, a_norm[:4000], b_norm[:4000]).ratio()
    return _clamp_score(overlap * 70.0 + sequence * 30.0)


def _dedupe_texts(texts: Iterable[str]) -> List[str]:
    unique: List[str] = []
    seen: set[str] = set()
    for text in texts:
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        if len(cleaned) < 2:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


def _check_face_is_required(brief: str) -> bool:
    if not brief:
        return False
    # Check structured format first
    brief_lower = brief.lower()
    m_face = re.search(r'face required\s*:\s*(\w+)', brief_lower)
    if m_face:
        val = m_face.group(1).strip()
        if val == "yes":
            return True
        if val == "no":
            return False
            
    if "face required: yes" in brief_lower:
        return True
    if "face required: no" in brief_lower:
        return False
        
    brief_norm = _normalize_text(brief)
    patterns = [
        "must show face",
        "influencer must appear",
        "face must be visible",
        "لازم يظهر الوجه",
        "لازم يظهر المؤثر",
        "ظهور المؤثر مطلوب",
        "يظهر بوجهه",
        "يتكلم للكاميرا"
    ]
    for pat in patterns:
        pat_norm = _normalize_text(pat)
        if pat_norm in brief_norm:
            return True
    return False


def _brief_requires_cta(brief: str) -> bool:
    """Return True if the campaign brief explicitly requires a CTA."""
    if not brief:
        return False
    # Check structured format first
    brief_lower = brief.lower()
    m_cta = re.search(r'cta required\s*:\s*(\w+)', brief_lower)
    if m_cta:
        val = m_cta.group(1).strip()
        if val == "yes":
            return True
        if val == "no":
            return False
            
    if "cta required: yes" in brief_lower:
        return True
    if "cta required: no" in brief_lower:
        return False
        
    brief_norm = _normalize_text(brief)
    cta_markers = [
        "cta required", "required cta", "call to action required", "must include cta", "must have cta",
        "cta is required", "required: cta", "required: call to action", "لازم cta", "يجب ذكر cta",
        "استخدموا الكود", "الرابط في البايو", "اطلبوا", "اشتري", "تسوق", "لازم تذكر الرابط", "يجب ذكر الكود"
    ]
    for marker in cta_markers:
        if _normalize_text(marker) in brief_norm:
            return True
    return False


TRANSCRIPT_CORRECTIONS = {
    "بي مورجميز": "بي مور جميز",
    "تبي مور": "بي مور",
    "كولجين": "كولاجين",
    "كولوجين": "كولاجين",
    "ويتم نسي": "فيتامين سي",
    "في تمينسي": "فيتامين سي",
    "المأتشة": "الماتشا",
    "المات شعا": "الماتشا",
    "خلت تفاح": "خل التفاح",
    "الاضافر": "الأظافر",
    "الأضافر": "الأظافر",
    "فيتامين c": "فيتامين سي",
}


def _preprocess_audio(video_path: str) -> tuple[str, str, str]:
    enabled = os.getenv("CAMPAIGN_AUDIO_PREPROCESS", "true").lower() == "true"
    if not enabled:
        return video_path, "disabled", ""
        
    import shutil
    import subprocess
    import tempfile
    
    if shutil.which("ffmpeg") is None:
        return video_path, "not_available", "ffmpeg executable not found in PATH"
        
    try:
        from src.shared.runtime_paths import get_temp_dir
        temp_dir = get_temp_dir()
        temp_wav = os.path.join(temp_dir, f"preprocess_{os.path.basename(video_path)}.wav")
        
        # Build command: mono, 16kHz, loudness norm, highpass and lowpass filters
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-ac", "1", "-ar", "16000",
            "-af", "loudnorm,highpass=f=80,lowpass=f=8000",
            temp_wav
        ]
        
        # Run ffmpeg command with 120s timeout
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        
        if result.returncode == 0 and os.path.exists(temp_wav) and os.path.getsize(temp_wav) > 0:
            return temp_wav, "success", ""
        else:
            err = result.stderr or f"ffmpeg return code {result.returncode}"
            return video_path, "failed", err
            
    except Exception as exc:
        return video_path, "failed", str(exc)


def _build_whisper_initial_prompt(campaign_brief: str, brand_aliases: Optional[Dict[str, List[str]]] = None) -> str:
    if not campaign_brief:
        return ""
        
    vocab = []
    
    # 1. Brands & brand aliases
    brands = _extract_brand_candidates(campaign_brief, brand_aliases)
    for brand in brands:
        vocab.append(brand)
        if brand_aliases:
            for canonical, aliases in brand_aliases.items():
                if _normalize_for_comparison(canonical) == _normalize_for_comparison(brand):
                    vocab.extend(aliases)
    
    # 2. Key keywords/synonyms from SYNONYM_GROUPS
    for group_id, group_info in SYNONYM_GROUPS.items():
        if group_id == "cta":
            continue
        vocab.extend(group_info["keywords"])

    # 3. Required points (we can parse words/phrases from them)
    req_points = _extract_required_points(campaign_brief)
    for req in req_points:
        words = re.findall(r"\b[A-Za-z0-9\u0621-\u064a_]{3,}\b", req)
        vocab.extend(words)

    # 4. Standard product terms (gummies, collagen, vitamin c, matcha, apple cider, no sugar, hair and nails, skin, digestion, etc.)
    additional_terms = [
        "BMORE", "بي مور", "جميز", "gummies", "كولاجين", "collagen", 
        "فيتامين سي", "فيتامين C", "vitamin c", "ماتشا", "matcha", 
        "خل التفاح", "apple cider", "بدون سكر", "sugar free", 
        "الشعر والأظافر", "hair and nails", "البشرة", "skin", 
        "الهضم", "digestion", "فيتامينات"
    ]
    vocab.extend(additional_terms)

    # Clean up vocabulary (deduplicate, strip, filter short/empty)
    unique_vocab = []
    seen = set()
    for item in vocab:
        cleaned_item = item.strip(",. -/\\")
        if not cleaned_item:
            continue
        item_lower = cleaned_item.lower()
        if item_lower not in seen:
            seen.add(item_lower)
            unique_vocab.append(cleaned_item)
            
    # Format initial prompt
    prompt = "هذا فيديو إعلان عربي عن " + ", ".join(unique_vocab[:45]) + "."
    return prompt


def normalize_transcript(
    text: str,
    brand_aliases: Optional[Dict[str, List[str]]] = None,
    custom_corrections: Optional[Dict[str, str]] = None
) -> str:
    if not text:
        return ""
        
    normalized = text
    
    # 1. Apply predefined static corrections (common typos/transcription mistakes)
    corrections = dict(TRANSCRIPT_CORRECTIONS)
    if custom_corrections:
        corrections.update(custom_corrections)
        
    for typo, correction in corrections.items():
        pattern = r'(?<![A-Za-z0-9\u0621-\u064a_])' + re.escape(typo) + r'(?![A-Za-z0-9\u0621-\u064a_])'
        normalized = re.sub(pattern, correction, normalized, flags=re.IGNORECASE)
        
    # 2. Use brand aliases
    if brand_aliases:
        for canonical, aliases in brand_aliases.items():
            for alias in aliases:
                if alias.lower() != canonical.lower():
                    pattern = r'(?<![A-Za-z0-9\u0621-\u064a_])' + re.escape(alias) + r'(?![A-Za-z0-9\u0621-\u064a_])'
                    normalized = re.sub(pattern, canonical, normalized, flags=re.IGNORECASE)
                    
    return normalized


def _compute_transcript_quality(
    transcript_text: str,
    language: str,
    campaign_keywords: List[str],
    audio_prep_status: str
) -> tuple[int, str]:
    if not transcript_text:
        return 0, "No transcript text available. Recommend providing a manual transcript."

    score = 0
    notes = []
    
    # 1. Length evaluation (max 30 points)
    length = len(transcript_text.strip())
    if length >= 150:
        score += 30
    elif length >= 50:
        score += 15
        notes.append("Short transcript length.")
    elif length >= 10:
        score += 5
        notes.append("Very short transcript length.")
    else:
        score += 0
        notes.append("Transcript is too short to be useful.")
        
    # 2. Audio Preprocessing (max 30 points)
    if audio_prep_status == "success":
        score += 30
    elif audio_prep_status in ("disabled", "not_available"):
        score += 15
        notes.append("Audio preprocessing was not run.")
    else:
        score += 0
        notes.append("Audio preprocessing failed, using raw audio.")

    # 3. Campaign Vocabulary/Keywords presence (max 40 points)
    detected_count = 0
    text_lower = transcript_text.lower()
    for kw in campaign_keywords:
        if kw.lower() in text_lower:
            detected_count += 1
    if detected_count >= 2:
        score += 40
    elif detected_count == 1:
        score += 20
        notes.append("Only one campaign keyword detected in transcript.")
    else:
        score += 0
        notes.append("No campaign keywords detected in transcript.")

    # 4. Hallucination / Repetitive text check (penalty)
    words = re.findall(r"\w+", text_lower)
    if len(words) >= 5:
        # Count frequencies
        word_counts = {}
        for w in words:
            word_counts[w] = word_counts.get(w, 0) + 1
        max_freq = max(word_counts.values())
        freq_ratio = max_freq / len(words)
        if freq_ratio > 0.40:
            penalty = 30
            score = max(0, score - penalty)
            notes.append("High word repetition detected (potential Whisper hallucination).")

    # Final recommendations
    if score < 45:
        notes.append("Quality is low. Recommend providing a manual transcript.")
    elif score < 75:
        notes.append("Quality is moderate.")
    else:
        notes.append("Quality is high.")
        
    return score, " ".join(notes)


def _extract_campaign_rules(brief: str, reference_video_path: Optional[str] = None) -> Dict[str, str]:
    # Try structured parse first
    struct_rules = _parse_rules_from_structured_brief(brief)
    if struct_rules:
        rules = {
            "face_required": "no",
            "cta_required": "no",
            "product_only_allowed": "yes",
            "minimum_brand_visibility": "recommended",
            "reference_style_strictness": "medium",
        }
        if "face_required" in struct_rules:
            rules["face_required"] = struct_rules["face_required"]
        if "cta_required" in struct_rules:
            rules["cta_required"] = struct_rules["cta_required"]
        if "product_only_allowed" in struct_rules:
            rules["product_only_allowed"] = struct_rules["product_only_allowed"]
        if "brand_visibility" in struct_rules:
            rules["minimum_brand_visibility"] = struct_rules["brand_visibility"]
        elif "product_logo_visibility" in struct_rules:
            rules["minimum_brand_visibility"] = struct_rules["product_logo_visibility"]
        if "reference_style_strictness" in struct_rules:
            rules["reference_style_strictness"] = struct_rules["reference_style_strictness"]
            
        if rules["face_required"] == "yes":
            rules["product_only_allowed"] = "no"
        return rules

    rules = {
        "face_required": "no",
        "cta_required": "no",
        "product_only_allowed": "yes",
        "minimum_brand_visibility": "recommended",
        "reference_style_strictness": "medium",
    }
    if not brief:
        return rules
        
    brief_lower = _normalize_text(brief)
    
    if _check_face_is_required(brief):
        rules["face_required"] = "yes"
        
    if _brief_requires_cta(brief):
        rules["cta_required"] = "yes"
        
    if rules["face_required"] == "yes":
        rules["product_only_allowed"] = "no"
        
    prod_allowed_patterns = [
        "product only allowed", "product-only allowed", "no face needed", 
        "no face required", "product only", "only product", "بدون وجه", "منتج فقط"
    ]
    if any(pat in brief_lower for pat in prod_allowed_patterns):
        rules["product_only_allowed"] = "yes"
        
    visibility_req_patterns = [
        "brand visibility required", "must show brand", "must show logo", 
        "brand presence", "شعار", "براند", "ظهور الشعار", "ظهور البراند",
        "logo required", "logo is required", "logo visibility required"
    ]
    if any(pat in brief_lower for pat in visibility_req_patterns):
        rules["minimum_brand_visibility"] = "required"
    elif "optional brand" in brief_lower or "brand optional" in brief_lower:
        rules["minimum_brand_visibility"] = "optional"
        
    high_patterns = [
        "strict", "exact match", "high similarity", "style strictness: high", 
        "strict similarity", "شديد", "مطابقة تامة", "دقيق جدا"
    ]
    low_patterns = [
        "low strictness", "flexible", "مرن", "تقريبي", "غير ملزم", "reference similarity: low"
    ]
    
    if any(pat in brief_lower for pat in high_patterns):
        rules["reference_style_strictness"] = "high"
    elif any(pat in brief_lower for pat in low_patterns):
        rules["reference_style_strictness"] = "low"
        
    return rules


def _compute_decision_reasons(
    compliance: Dict[str, Any],
    product_or_logo_visibility_score: int,
    transcript: TranscriptResult,
    has_reference_transcript: bool,
    membership: str,
    scoring_profile: Optional[str] = None,
    reference_similarity: Optional[Dict[str, Any]] = None,
    campaign_rules: Optional[Dict[str, str]] = None,
    campaign_mention_detected: bool = False,
    mention_match_sources: Optional[List[str]] = None,
    ocr_unavailable: bool = False,
    whisper_unavailable: bool = False,
    decision: Optional[str] = None,
) -> List[Dict[str, str]]:
    reasons = []
    
    ocr_mention_found = campaign_mention_detected and "ocr" in (mention_match_sources or [])
    transcript_mention_found = campaign_mention_detected and "transcript" in (mention_match_sources or [])
    metadata_mention_found = campaign_mention_detected and any(src in (mention_match_sources or []) for src in ("caption", "metadata"))
    filename_mention_found = campaign_mention_detected and "filename" in (mention_match_sources or [])

    if compliance.get("brand_mention_detected") or ocr_mention_found or transcript_mention_found:
        reasons.append({
            "type": "positive",
            "code": "brand_detected",
            "label": "Brand detected"
        })
        if compliance.get("brand_match_type") == "ocr_arabic" or ocr_mention_found:
            reasons.append({
                "type": "positive",
                "code": "BRAND_ARABIC_OCR_DETECTED",
                "label": "Brand detected in Arabic via OCR"
            })
            reasons.append({
                "type": "positive",
                "code": "LOGO_OR_BRAND_TEXT_DETECTED_ARABIC",
                "label": "Logo or brand text detected in Arabic"
            })
            reasons.append({
                "type": "positive",
                "code": "PRODUCT_SIGNAGE_BRAND_VISIBLE",
                "label": "Product or signage brand visible"
            })
    else:
        if ocr_unavailable:
            reasons.append({
                "type": "warning",
                "code": "brand_status_uncertain",
                "label": "OCR unavailable; unable to verify on-screen mention."
            })
            reasons.append({
                "type": "warning",
                "code": "brand_not_verified_ocr",
                "label": "Brand mention not verified due to OCR unavailable."
            })
        else:
            reasons.append({
                "type": "negative",
                "code": "brand_missing",
                "label": "Brand missing"
            })
        
    vis_rule = (campaign_rules or {}).get("product_logo_visibility", "recommended")
    vis_style_match = reference_similarity.get("visual_style_match", 0) if reference_similarity else 0
    suppress_weak_vis = (
        vis_rule in ("recommended", "optional")
        and vis_style_match >= 70
        and membership == "IN_CAMPAIGN"
    )
    
    if product_or_logo_visibility_score >= 50:
        reasons.append({
            "type": "positive",
            "code": "visibility_strong",
            "label": "Product/logo visibility strong"
        })
    elif not suppress_weak_vis:
        reasons.append({
            "type": "negative",
            "code": "visibility_weak",
            "label": "Product/logo visibility weak"
        })
        
    if scoring_profile == "reference_driven_visual_campaign" and reference_similarity:
        ref_sim_score = reference_similarity.get("reference_similarity_score", 0)
        vis_style = reference_similarity.get("visual_style_match", 0)
        if ref_sim_score >= 75:
            reasons.append({
                "type": "positive",
                "code": "visual_similarity_strong",
                "label": "Strong visual similarity to reference"
            })
        if vis_style >= 70:
            reasons.append({
                "type": "positive",
                "code": "visual_style_strong",
                "label": "Strong visual style match to reference"
            })
            
    cta_is_required = compliance.get("cta_is_required", False)
    if compliance.get("cta_detected"):
        reasons.append({
            "type": "positive",
            "code": "cta_detected",
            "label": "CTA detected"
        })
    else:
        if cta_is_required:
            reasons.append({
                "type": "negative",
                "code": "cta_missing_required",
                "label": "CTA missing (Required)"
            })
        else:
            reasons.append({
                "type": "info",
                "code": "cta_missing_optional",
                "label": "CTA missing (Optional)"
            })
            
    t_status = getattr(transcript, "transcript_status", "")
    t_quality = getattr(transcript, "transcript_quality_score", 0)
    if t_status == "available" and t_quality >= 60:
        reasons.append({
            "type": "positive",
            "code": "transcript_quality_high",
            "label": "Transcript quality high"
        })
    else:
        reasons.append({
            "type": "warning",
            "code": "transcript_quality_low",
            "label": "Transcript quality low"
        })
        
    if not has_reference_transcript:
        reasons.append({
            "type": "info",
            "code": "ref_transcript_missing",
            "label": "Reference transcript missing"
        })
        
    if ocr_mention_found:
        reasons.append({
            "type": "positive",
            "code": "campaign_mention_onscreen",
            "label": "Official campaign mention detected on-screen"
        })
    if transcript_mention_found:
        reasons.append({
            "type": "positive",
            "code": "campaign_mention_transcript",
            "label": "Official campaign mention detected in transcript"
        })
    if metadata_mention_found:
        reasons.append({
            "type": "info",
            "code": "campaign_mention_metadata",
            "label": "Campaign mention detected in metadata"
        })

    if ocr_unavailable or whisper_unavailable:
        reasons.append({
            "type": "warning",
            "code": "ocr_transcript_unavailable",
            "label": "OCR/transcript unavailable; unable to verify on-screen mention"
        })

    if membership == "IN_CAMPAIGN":
        reasons.append({
            "type": "positive",
            "code": "membership_in",
            "label": "Campaign membership IN"
        })
    elif membership == "POSSIBLY_IN_CAMPAIGN":
        reasons.append({
            "type": "warning",
            "code": "membership_possibly",
            "label": "Campaign membership POSSIBLY"
        })
    else:
        reasons.append({
            "type": "negative",
            "code": "membership_out",
            "label": "Campaign membership OUT"
        })

    if ocr_mention_found and decision == "APPROVED_REVIEW":
        reasons.append({
            "type": "warning",
            "code": "campaign_mention_needs_review",
            "label": "Official campaign mention detected, but some talking points still need review."
        })

    if ocr_mention_found:
        reasons = [r for r in reasons if r["code"] not in ("brand_missing", "membership_out", "brand_status_uncertain", "ocr_transcript_unavailable")]
        
    return reasons


def _compute_decision_confidence(
    membership: str,
    product_visibility: int,
    has_ref_transcript: bool
) -> str:
    if membership == "IN_CAMPAIGN":
        if has_ref_transcript and product_visibility >= 70:
            return "HIGH"
        elif product_visibility >= 50 or has_ref_transcript:
            return "MEDIUM"
        else:
            return "LOW"
    elif membership == "OUT_OF_CAMPAIGN":
        if product_visibility < 30:
            return "HIGH"
        else:
            return "MEDIUM"
    else:
        if product_visibility >= 50:
            return "MEDIUM"
        else:
            return "LOW"


def _is_faster_whisper_available() -> bool:
    try:
        from faster_whisper import WhisperModel
        return True
    except ImportError:
        return False


def _is_standard_whisper_available() -> bool:
    try:
        import whisper
        return True
    except ImportError:
        return False


def transcribe_video(
    video_path: str,
    provided_transcript: Optional[str] = None,
    campaign_brief: Optional[str] = None,
    brand_aliases: Optional[Dict[str, List[str]]] = None,
) -> TranscriptResult:
    transcript_text = _read_text_value(provided_transcript)
    if transcript_text:
        return TranscriptResult(
            transcript_status="available",
            transcript_source="provided",
            transcript_text=transcript_text,
            transcript_text_raw=transcript_text,
            whisper_model_used="none",
            transcription_language_forced=False,
            audio_preprocessing_status="disabled",
            audio_preprocessing_error="",
            whisper_initial_prompt_used=False,
            transcript_quality_score=100,
            transcript_quality_notes="Manual transcript provided by user.",
        )

    key = _get_video_cache_key(video_path)
    cached = _load_cache(key, "transcript")
    if cached:
        model_name = os.getenv("CAMPAIGN_WHISPER_MODEL", "base")
        forced_lang = os.getenv("CAMPAIGN_TRANSCRIBE_LANGUAGE", "").strip()
        forced = bool(forced_lang)
        
        import hashlib
        brief_hash = hashlib.md5(campaign_brief.encode("utf-8")).hexdigest() if campaign_brief else ""
        
        cached_model = cached.get("whisper_model_used", "")
        cached_forced = cached.get("transcription_language_forced", False)
        cached_lang = cached.get("language", "")
        cached_brief_hash = cached.get("campaign_brief_hash", "")
        
        settings_match = (
            cached_model == model_name and
            cached_forced == forced and
            (not forced or cached_lang == forced_lang) and
            cached_brief_hash == brief_hash
        )
        if settings_match:
            try:
                return TranscriptResult(
                    transcript_status=cached.get("transcript_status", "failed"),
                    transcript_source=cached.get("transcript_source", "whisper"),
                    transcript_text=cached.get("transcript_text", ""),
                    language=cached_lang,
                    segments=cached.get("segments", []),
                    error=cached.get("error", ""),
                    whisper_model_used=cached_model,
                    transcription_language_forced=cached_forced,
                    audio_preprocessing_status=cached.get("audio_preprocessing_status", "disabled"),
                    audio_preprocessing_error=cached.get("audio_preprocessing_error", ""),
                    whisper_initial_prompt_used=cached.get("whisper_initial_prompt_used", False),
                    transcript_text_raw=cached.get("transcript_text_raw", ""),
                    transcript_quality_score=cached.get("transcript_quality_score", 0),
                    transcript_quality_notes=cached.get("transcript_quality_notes", ""),
                )
            except Exception:
                pass

    faster_whisper_available = _is_faster_whisper_available()
    standard_whisper_available = _is_standard_whisper_available()

    # 1. Audio Preprocessing
    audio_path = video_path
    prep_status = "disabled"
    prep_error = ""
    audio_path, prep_status, prep_error = _preprocess_audio(video_path)

    # 2. Whisper Model configurations
    model_name = os.getenv("CAMPAIGN_WHISPER_MODEL", "base")
    forced_lang = os.getenv("CAMPAIGN_TRANSCRIBE_LANGUAGE", "").strip()
    forced = bool(forced_lang)
    lang_to_use = forced_lang if forced else "ar"

    # 3. Whisper Initial Prompt (Campaign Vocabulary)
    initial_prompt = ""
    prompt_used = False
    if campaign_brief:
        initial_prompt = _build_whisper_initial_prompt(campaign_brief, brand_aliases)
        if initial_prompt:
            prompt_used = True

    try:
        if not faster_whisper_available and not standard_whisper_available:
            from src.shared.safe_logger import get_safe_logger
            logger = get_safe_logger("campaign_evaluation")
            logger.warning("No transcription engine (faster-whisper or openai-whisper) is available.")
            return TranscriptResult(
                transcript_status="not_available",
                transcript_source="not_available",
                error="No transcription engine available (faster-whisper and openai-whisper are both missing).",
            )

        if faster_whisper_available:
            try:
                from faster_whisper import WhisperModel
                model = WhisperModel(
                    "large-v3-turbo",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                    num_workers=1
                )
                
                transcribe_kwargs = {
                    "language": lang_to_use,
                    "beam_size": 5,
                    "vad_filter": True,
                    "vad_parameters": {"min_silence_duration_ms": 500}
                }
                if initial_prompt:
                    transcribe_kwargs["initial_prompt"] = initial_prompt
                    
                segments_gen, info = model.transcribe(audio_path, **transcribe_kwargs)
                segments_list = list(segments_gen)
                raw_text = " ".join([seg.text for seg in segments_list]).strip()
                detected_lang = info.language
                
                normalized_text = normalize_transcript(raw_text, brand_aliases)
                
                campaign_keywords = []
                if campaign_brief:
                    campaign_keywords = _extract_brand_candidates(campaign_brief, brand_aliases)
                    for group_id, group_info in SYNONYM_GROUPS.items():
                        if group_id != "cta":
                            campaign_keywords.extend(group_info["keywords"])
                            
                quality_score, quality_notes = _compute_transcript_quality(
                    normalized_text,
                    detected_lang,
                    campaign_keywords,
                    prep_status
                )
                
                segments = [
                    {
                        "start": seg.start,
                        "end": seg.end,
                        "text": seg.text,
                    }
                    for seg in segments_list
                ]
                
                import hashlib
                brief_hash = hashlib.md5(campaign_brief.encode("utf-8")).hexdigest() if campaign_brief else ""

                import dataclasses
                t_res = TranscriptResult(
                    transcript_status="available",
                    transcript_source="whisper",
                    transcript_text=normalized_text,
                    language=detected_lang,
                    segments=segments,
                    whisper_model_used="large-v3-turbo",
                    transcription_language_forced=forced,
                    audio_preprocessing_status=prep_status,
                    audio_preprocessing_error=prep_error,
                    whisper_initial_prompt_used=prompt_used,
                    transcript_text_raw=raw_text,
                    transcript_quality_score=quality_score,
                    transcript_quality_notes=quality_notes,
                    campaign_brief_hash=brief_hash,
                )
                _save_cache(key, "transcript", dataclasses.asdict(t_res))
                return t_res
            except Exception as exc:
                from src.shared.safe_logger import get_safe_logger
                from src.shared.safe_logger import sanitize
                logger = get_safe_logger("campaign_evaluation")
                sanitized_err = sanitize(str(exc))
                logger.warning(f"faster-whisper transcription failed, falling back to standard whisper: {sanitized_err}")
                if not standard_whisper_available:
                    return TranscriptResult(
                        transcript_status="failed",
                        transcript_source="whisper",
                        error=f"faster-whisper failed: {sanitized_err} and standard whisper is unavailable.",
                        whisper_model_used="large-v3-turbo",
                        transcription_language_forced=forced,
                        audio_preprocessing_status=prep_status,
                        audio_preprocessing_error=prep_error,
                        whisper_initial_prompt_used=prompt_used,
                    )

        if standard_whisper_available:
            try:
                import whisper
                model = whisper.load_model(model_name)
                kwargs = {}
                if forced:
                    kwargs["language"] = forced_lang
                if initial_prompt:
                    kwargs["initial_prompt"] = initial_prompt
                    
                result = model.transcribe(audio_path, **kwargs)
                raw_text = result.get("text", "")
                normalized_text = normalize_transcript(raw_text, brand_aliases)
                
                campaign_keywords = []
                if campaign_brief:
                    campaign_keywords = _extract_brand_candidates(campaign_brief, brand_aliases)
                    for group_id, group_info in SYNONYM_GROUPS.items():
                        if group_id != "cta":
                            campaign_keywords.extend(group_info["keywords"])
                
                quality_score, quality_notes = _compute_transcript_quality(
                    normalized_text,
                    result.get("language", ""),
                    campaign_keywords,
                    prep_status
                )
                
                segments = [
                    {
                        "start": segment.get("start"),
                        "end": segment.get("end"),
                        "text": segment.get("text", ""),
                    }
                    for segment in result.get("segments", [])
                ]
                
                import hashlib
                brief_hash = hashlib.md5(campaign_brief.encode("utf-8")).hexdigest() if campaign_brief else ""

                import dataclasses
                t_res = TranscriptResult(
                    transcript_status="available",
                    transcript_source="whisper",
                    transcript_text=normalized_text,
                    language=result.get("language", ""),
                    segments=segments,
                    whisper_model_used=model_name,
                    transcription_language_forced=forced,
                    audio_preprocessing_status=prep_status,
                    audio_preprocessing_error=prep_error,
                    whisper_initial_prompt_used=prompt_used,
                    transcript_text_raw=raw_text,
                    transcript_quality_score=quality_score,
                    transcript_quality_notes=quality_notes,
                    campaign_brief_hash=brief_hash,
                )
                _save_cache(key, "transcript", dataclasses.asdict(t_res))
                return t_res
            except Exception as exc:
                from src.shared.safe_logger import sanitize
                sanitized_exc = sanitize(str(exc))
                if prep_status == "success" and audio_path != video_path:
                    try:
                        kwargs = {}
                        if forced:
                            kwargs["language"] = forced_lang
                        if initial_prompt:
                            kwargs["initial_prompt"] = initial_prompt
                            
                        import whisper
                        model = whisper.load_model(model_name)
                        result = model.transcribe(video_path, **kwargs)
                        raw_text = result.get("text", "")
                        normalized_text = normalize_transcript(raw_text, brand_aliases)
                        
                        campaign_keywords = []
                        if campaign_brief:
                            campaign_keywords = _extract_brand_candidates(campaign_brief, brand_aliases)
                            for group_id, group_info in SYNONYM_GROUPS.items():
                                if group_id != "cta":
                                    campaign_keywords.extend(group_info["keywords"])
                        
                        quality_score, quality_notes = _compute_transcript_quality(
                            normalized_text,
                            result.get("language", ""),
                            campaign_keywords,
                            "failed"
                        )
                        
                        segments = [
                            {
                                "start": segment.get("start"),
                                "end": segment.get("end"),
                                "text": segment.get("text", ""),
                            }
                            for segment in result.get("segments", [])
                        ]
                        import dataclasses
                        t_res = TranscriptResult(
                            transcript_status="available",
                            transcript_source="whisper",
                            transcript_text=normalized_text,
                            language=result.get("language", ""),
                            segments=segments,
                            whisper_model_used=model_name,
                            transcription_language_forced=forced,
                            audio_preprocessing_status="failed",
                            audio_preprocessing_error=f"Preprocessing transcribe failed, fell back: {sanitized_exc}",
                            whisper_initial_prompt_used=prompt_used,
                            transcript_text_raw=raw_text,
                            transcript_quality_score=quality_score,
                            transcript_quality_notes=quality_notes + " (Fell back to direct video transcription)",
                        )
                        _save_cache(key, "transcript", dataclasses.asdict(t_res))
                        return t_res
                    except Exception as fallback_exc:
                        sanitized_fallback_exc = sanitize(str(fallback_exc))
                        return TranscriptResult(
                            transcript_status="failed",
                            transcript_source="whisper",
                            error=f"Direct video transcription fallback failed: {sanitized_fallback_exc}",
                            whisper_model_used=model_name,
                            transcription_language_forced=forced,
                            audio_preprocessing_status="failed",
                            audio_preprocessing_error=f"Preprocessing failed: {sanitized_exc}",
                            whisper_initial_prompt_used=prompt_used,
                        )
                
                return TranscriptResult(
                    transcript_status="failed",
                    transcript_source="whisper",
                    error=sanitized_exc,
                    whisper_model_used=model_name,
                    transcription_language_forced=forced,
                    audio_preprocessing_status=prep_status,
                    audio_preprocessing_error=prep_error,
                    whisper_initial_prompt_used=prompt_used,
                )
    finally:
        if prep_status == "success" and audio_path != video_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except Exception:
                pass



def _sample_video_frames(video_path: str, max_frames: int = 12, eval_mode: str = "default") -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []
            
        base_indices = np.linspace(0, max(total_frames - 1, 0), num=min(max_frames, total_frames), dtype=int).tolist()
        indices = set(base_indices)
        
        # Heuristic scene change detection under quality mode
        if eval_mode == "quality" and total_frames > max_frames:
            try:
                # Downsample temporal checks to keep it fast
                step = max(1, total_frames // 100)
                diffs = []
                prev_gray = None
                for f_idx in range(0, total_frames, step):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray_small = cv2.resize(gray, (32, 32))
                    if prev_gray is not None:
                        diff = float(np.mean(np.abs(gray_small.astype(float) - prev_gray.astype(float))))
                        diffs.append((f_idx, diff))
                    prev_gray = gray_small
                
                if diffs:
                    diff_vals = [d[1] for d in diffs]
                    mean_diff = np.mean(diff_vals)
                    std_diff = np.std(diff_vals)
                    threshold = mean_diff + 1.8 * std_diff
                    scene_candidates = [d[0] for d in diffs if d[1] > threshold]
                    
                    for sc in scene_candidates:
                        indices.add(sc)
                        if sc + step < total_frames:
                            indices.add(sc + step)
                        if sc - step >= 0:
                            indices.add(sc - step)
            except Exception:
                pass
                
        sorted_indices = sorted(list(indices))
        if len(sorted_indices) > max_frames * 2:
            sel_idx = np.linspace(0, len(sorted_indices) - 1, num=max_frames * 2, dtype=int)
            sorted_indices = [sorted_indices[i] for i in sel_idx]
            
        frames: List[np.ndarray] = []
        for frame_index in sorted_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        return frames
    finally:
        cap.release()


def run_ocr(
    video_path: str,
    max_frames: int = 10,
    required_mentions: Optional[List[str]] = None,
    brand_aliases: Optional[Dict[str, List[str]]] = None,
    cache_key_prefix: Optional[str] = None,
) -> OCRResult:
    key = cache_key_prefix if cache_key_prefix else _get_video_cache_key(video_path)
    cached = _load_cache(key, "ocr")
    if cached:
        try:
            return OCRResult(
                ocr_status=cached.get("ocr_status", "failed"),
                onscreen_texts=cached.get("onscreen_texts", []),
                sampled_frame_count=cached.get("sampled_frame_count", 0),
                error=cached.get("error", ""),
                ocr_engine_used=cached.get("ocr_engine_used", "easyocr"),
                ocr_languages_used=cached.get("ocr_languages_used", "en"),
                arabic_ocr_enabled=cached.get("arabic_ocr_enabled", False),
                arabic_ocr_available=cached.get("arabic_ocr_available", False),
                ocr_fallback_used=cached.get("ocr_fallback_used", False),
                ocr_preprocessing_used=cached.get("ocr_preprocessing_used", False),
                ocr_variants_per_frame=cached.get("ocr_variants_per_frame", 1),
                ocr_text_count_before_filter=cached.get("ocr_text_count_before_filter", 0),
                ocr_text_count_after_filter=cached.get("ocr_text_count_after_filter", 0),
                ocr_error=cached.get("ocr_error", ""),
                ocr_engine_warning=cached.get("ocr_engine_warning", ""),
                python_executable=cached.get("python_executable", ""),
                ocr_engine_import_path=cached.get("ocr_engine_import_path", ""),
            )
        except Exception:
            pass

    # 1. Parse configuration from environment variables
    langs = [l.strip().lower() for l in os.environ.get("CAMPAIGN_OCR_LANGS", "ar,en").split(",") if l.strip()]
    if not langs:
        langs = ["ar", "en"]
        
    engine_preference = os.environ.get("CAMPAIGN_OCR_ENGINE", "auto").lower()
    preprocess_enabled = os.environ.get("CAMPAIGN_OCR_PREPROCESS", "true").lower() == "true"
    
    eval_mode = os.environ.get("CAMPAIGN_EVAL_MODE", "default").lower()
    
    # Determine max frame count
    ocr_frame_count_env = os.environ.get("CAMPAIGN_OCR_FRAME_COUNT") or os.environ.get("MAX_OCR_FRAMES")
    if ocr_frame_count_env:
        try:
            target_max_frames = int(ocr_frame_count_env)
        except ValueError:
            target_max_frames = max_frames
    else:
        if eval_mode == "quality":
            target_max_frames = 20
        else:
            target_max_frames = max_frames
            
    # Sample frames
    frames = _sample_video_frames(video_path, max_frames=target_max_frames, eval_mode=eval_mode)
    if not frames:
        return OCRResult(ocr_status="failed", sampled_frame_count=0, error="No frames could be sampled")
        
    # Get preprocessing variants
    variants_per_frame = 4 if preprocess_enabled else 1
    
    # Track variables for report
    ocr_languages_used = ",".join(langs)
    arabic_ocr_enabled = "ar" in langs
    arabic_ocr_available = False
    ocr_fallback_used = False
    ocr_error = ""
    ocr_engine_warning = ""
    
    # We will try loading the engines in order of preference
    engines_to_try = []
    if engine_preference == "paddleocr":
        engines_to_try = ["paddleocr", "easyocr", "pytesseract"]
    elif engine_preference == "easyocr":
        engines_to_try = ["easyocr", "pytesseract"]
    elif engine_preference == "pytesseract":
        engines_to_try = ["pytesseract"]
    else: # auto
        engines_to_try = ["paddleocr", "easyocr", "pytesseract"]
        
    reader_instance = None
    loaded_engine = None
    failed_engines = []
    
    # Try loading an engine
    for engine in engines_to_try:
        try:
            if engine == "paddleocr":
                from paddleocr import PaddleOCR
                p_lang = "arabic" if "ar" in langs else "en"
                reader_instance = PaddleOCR(
                    use_angle_cls=True,
                    lang=p_lang,
                    use_gpu=False,
                    show_log=False
                )
                loaded_engine = "paddleocr"
                if "ar" in langs:
                    arabic_ocr_available = True
                break
            elif engine == "easyocr":
                import easyocr
                try:
                    reader_instance = easyocr.Reader(langs, gpu=False)
                    if "ar" in langs:
                        arabic_ocr_available = True
                except Exception as easyocr_ar_exc:
                    # Model loading error for Arabic, fallback to English only
                    reader_instance = easyocr.Reader(["en"], gpu=False)
                    ocr_fallback_used = True
                    from src.shared.safe_logger import sanitize
                    failed_engines.append(("easyocr_arabic", sanitize(str(easyocr_ar_exc))))
                loaded_engine = "easyocr"
                break
            elif engine == "pytesseract":
                import pytesseract
                _ = pytesseract.get_tesseract_version()
                loaded_engine = "pytesseract"
                if "ar" in langs:
                    arabic_ocr_available = True
                break
        except Exception as exc:
            ocr_fallback_used = True
            from src.shared.safe_logger import sanitize
            failed_engines.append((engine, sanitize(str(exc))))
            
    if not loaded_engine:
        # Ultimate fallback
        try:
            import pytesseract
            _ = pytesseract.get_tesseract_version()
            loaded_engine = "pytesseract"
            if "ar" in langs:
                arabic_ocr_available = True
        except Exception as pytess_exc:
            from src.shared.safe_logger import sanitize
            failed_engines.append(("pytesseract_ultimate", sanitize(str(pytess_exc))))

    if loaded_engine:
        ocr_engine_used = loaded_engine
        if failed_engines:
            ocr_fallback_used = True
            failed_names = [f[0] for f in failed_engines]
            import sys
            py_exe = sys.executable
            if "paddleocr" in failed_names:
                if loaded_engine == "easyocr":
                    ocr_engine_warning = f"PaddleOCR unavailable (Python executable: {py_exe}); fell back to EasyOCR."
                elif loaded_engine == "pytesseract":
                    ocr_engine_warning = f"PaddleOCR unavailable (Python executable: {py_exe}); fell back to PyTesseract."
                else:
                    ocr_engine_warning = f"PaddleOCR unavailable (Python executable: {py_exe}); fell back to {loaded_engine}."
            else:
                ocr_engine_warning = f"{failed_engines[0][0]} unavailable; fell back to {loaded_engine}."
    else:
        import sys
        ocr_engine_used = "none"
        ocr_fallback_used = True
        from src.shared.safe_logger import sanitize
        ocr_error = sanitize("All preferred OCR engines failed to load: " + "; ".join(f"{eng}: {err}" for eng, err in failed_engines))
        if any(f[0] == "paddleocr" for f in failed_engines):
            ocr_engine_warning = f"PaddleOCR failed to load (Python executable: {sys.executable})."

    
    # Run OCR on all frames and their variants
    raw_texts = []
    fallback_easyocr_reader = None
    
    def get_variants(frame):
        var_list = [frame]
        if not preprocess_enabled:
            return var_list
        # 2. Upscaled 2x
        try:
            upscaled = cv2.resize(frame, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            var_list.append(upscaled)
        except Exception:
            pass
        # 3. Contrast Enhanced
        try:
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
            contrast = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
            var_list.append(contrast)
        except Exception:
            pass
        # 4. Sharpened
        try:
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(frame, -1, kernel)
            var_list.append(sharpened)
        except Exception:
            pass
        return var_list

    # Process all frames
    prev_gray_small = None
    for frame_idx, frame in enumerate(frames):
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (16, 16))
            if prev_gray_small is not None:
                diff = float(np.mean(np.abs(gray_small.astype(float) - prev_gray_small.astype(float))))
                if diff < 1.0:
                    continue
            prev_gray_small = gray_small
        except Exception:
            pass
        frame_variants = get_variants(frame)
        for variant in frame_variants:
            try:
                rgb = cv2.cvtColor(variant, cv2.COLOR_BGR2RGB)
                if ocr_engine_used == "paddleocr":
                    try:
                        result = reader_instance.ocr(rgb, cls=True)
                        if result:
                            for line in result:
                                if line:
                                    for res in line:
                                        if res and len(res) > 1 and res[1]:
                                            raw_texts.append(str(res[1][0]))
                    except Exception as run_exc:
                        from src.shared.safe_logger import get_safe_logger, sanitize
                        logger = get_safe_logger("campaign_evaluation")
                        sanitized_err = sanitize(str(run_exc))
                        logger.warning(f"PaddleOCR runtime failed, attempting EasyOCR fallback: {sanitized_err}")
                        ocr_error += f"PaddleOCR runtime failed: {sanitized_err}. "
                        
                        try:
                            import easyocr
                            if fallback_easyocr_reader is None:
                                try:
                                    fallback_easyocr_reader = easyocr.Reader(langs, gpu=False)
                                except Exception as fallback_easyocr_ar_exc:
                                    fallback_easyocr_reader = easyocr.Reader(["en"], gpu=False)
                            for item in fallback_easyocr_reader.readtext(rgb, detail=0):
                                raw_texts.append(str(item))
                        except Exception as fallback_exc:
                            sanitized_fallback_err = sanitize(str(fallback_exc))
                            logger.warning(f"EasyOCR fallback also failed: {sanitized_fallback_err}")
                            ocr_error += f"EasyOCR fallback also failed: {sanitized_fallback_err}. "
                elif ocr_engine_used == "easyocr":
                    for item in reader_instance.readtext(rgb, detail=0):
                        raw_texts.append(str(item))
                else: # pytesseract
                    import pytesseract
                    t_lang = "ara+eng" if "ar" in langs else "eng"
                    t_text = pytesseract.image_to_string(rgb, lang=t_lang)
                    if t_text:
                        for line in t_text.split("\n"):
                            line_strip = line.strip()
                            if line_strip:
                                raw_texts.append(line_strip)
            except Exception as run_exc:
                from src.shared.safe_logger import sanitize
                ocr_error += f"OCR run error on frame/variant: {sanitize(str(run_exc))}. "
                pass
        
        # Early exit check if an official campaign mention is detected in OCR
        if required_mentions:
            frame_unique_texts = []
            seen_t = set()
            for text in raw_texts:
                if text.strip() and text.strip().lower() not in seen_t:
                    frame_unique_texts.append(text.strip())
                    seen_t.add(text.strip().lower())
            frame_matches = _detect_campaign_mentions(
                required_mentions=required_mentions,
                onscreen_texts=frame_unique_texts,
                brand_aliases=brand_aliases,
            )
            if frame_matches:
                print(f"CAMPAIGN_OCR_EARLY_EXIT candidate={os.path.basename(video_path)} reason=official_mention_detected frame_index={frame_idx}")
                break

    unique_raw_texts = []
    seen = set()
    for text in raw_texts:
        if text.strip() and text.strip().lower() not in seen:
            unique_raw_texts.append(text.strip())
            seen.add(text.strip().lower())
            
    ocr_text_count_before_filter = len(raw_texts)
    ocr_text_count_after_filter = len(unique_raw_texts)
    
    clean_texts = clean_ocr_texts(unique_raw_texts)
    
    import sys
    py_exe = sys.executable
    import_path = ""
    if loaded_engine == "paddleocr":
        try:
            import paddleocr
            import_path = os.path.dirname(paddleocr.__file__)
        except Exception:
            pass
    elif loaded_engine == "easyocr":
        try:
            import easyocr
            import_path = os.path.dirname(easyocr.__file__)
        except Exception:
            pass
    elif loaded_engine == "pytesseract":
        try:
            import pytesseract
            import_path = os.path.dirname(pytesseract.__file__)
        except Exception:
            pass

    import dataclasses
    res = OCRResult(
        ocr_status="available" if clean_texts or unique_raw_texts else "not_available",
        onscreen_texts=clean_texts,
        sampled_frame_count=len(frames),
        error=ocr_error.strip(),
        ocr_engine_used=ocr_engine_used,
        ocr_languages_used=ocr_languages_used,
        arabic_ocr_enabled=arabic_ocr_enabled,
        arabic_ocr_available=arabic_ocr_available,
        ocr_fallback_used=ocr_fallback_used,
        ocr_preprocessing_used=preprocess_enabled,
        ocr_variants_per_frame=variants_per_frame,
        ocr_text_count_before_filter=ocr_text_count_before_filter,
        ocr_text_count_after_filter=ocr_text_count_after_filter,
        ocr_error=ocr_error.strip(),
        ocr_engine_warning=ocr_engine_warning.strip(),
        python_executable=py_exe,
        ocr_engine_import_path=import_path
    )
    _save_cache(key, "ocr", dataclasses.asdict(res))
    return res



def analyze_campaign_compliance(
    campaign_brief: str,
    transcript_text: str,
    onscreen_texts: Sequence[str],
    reference_transcript: Optional[str] = None,
    brand_aliases: Optional[Dict[str, List[str]]] = None,
    reference_similarity: Optional[Dict[str, Any]] = None,
    product_or_logo_visibility_score: int = 0,
    reference_profile_provided: bool = False,
    is_visual_campaign: bool = False,
    pre_extracted_talking_points: Optional[List[str]] = None,
    campaign_rules: Optional[Dict[str, Any]] = None,
    pre_extracted_forbidden_claims: Optional[List[str]] = None,
    raw_onscreen_texts: Optional[Sequence[str]] = None,
    filename: Optional[str] = None,
    caption: Optional[str] = None,
    candidate_metadata: Optional[Dict[str, Any]] = None,
    raw_post: Optional[Dict[str, Any]] = None,
    transcript_text_raw: Optional[str] = None,
) -> Dict[str, Any]:
    if raw_onscreen_texts:
        all_ocr = list(onscreen_texts or []) + list(raw_onscreen_texts)
        seen = set()
        deduped_ocr = []
        for line in all_ocr:
            if line not in seen:
                seen.add(line)
                deduped_ocr.append(line)
        combined_ocr = "\n".join(deduped_ocr)
        onscreen_texts = deduped_ocr
    else:
        combined_ocr = "\n".join(onscreen_texts or [])
    combined = f"{transcript_text}\n{combined_ocr}"
    brief_keywords = _keyword_list(campaign_brief)
    
    # Extract official campaign mentions and hashtags
    required_mentions, required_hashtags = _extract_brief_mentions_and_hashtags(campaign_brief)
    
    # Ensure current UPLIFT brief required_mentions are included if brief contains uplift or solitaire keywords
    brief_lower = campaign_brief.lower()
    if "uplift" in brief_lower or "solitaire" in brief_lower:
        for m in ["@solitaire.ksa", "@uplift_ksa", "@uplift.resturant"]:
            if m not in required_mentions:
                required_mentions.append(m)
                
    official_handles = [m[1:] if m.startswith("@") else m for m in required_mentions]
    
    # Detect campaign mentions across OCR, transcript, metadata/caption, filename
    detected_campaign_mentions = _detect_campaign_mentions(
        required_mentions=required_mentions,
        onscreen_texts=onscreen_texts,
        raw_onscreen_texts=raw_onscreen_texts,
        transcript_text=transcript_text,
        transcript_text_raw=transcript_text_raw,
        caption=caption,
        candidate_metadata=candidate_metadata,
        raw_post=raw_post,
        filename=filename,
        brand_aliases=brand_aliases,
    )
    
    detected_campaign_hashtags = _detect_campaign_hashtags(
        required_hashtags=required_hashtags,
        onscreen_texts=onscreen_texts,
        raw_onscreen_texts=raw_onscreen_texts,
        transcript_text=transcript_text,
        transcript_text_raw=transcript_text_raw,
        caption=caption,
        candidate_metadata=candidate_metadata,
        raw_post=raw_post,
        filename=filename,
    )
    
    campaign_mention_detected = len(detected_campaign_mentions) > 0
    
    ocr_mention_found = False
    transcript_mention_found = False
    metadata_mention_found = False
    filename_mention_found = False
    
    mention_match_sources = []
    matched_campaign_mentions = []
    
    for match in detected_campaign_mentions:
        src = match["source"]
        mention_match_sources.append(src)
        matched_campaign_mentions.append(match["mention"])
        if src == "ocr":
            ocr_mention_found = True
        elif src == "transcript":
            transcript_mention_found = True
        elif src in ("caption", "metadata"):
            metadata_mention_found = True
        elif src == "filename":
            filename_mention_found = True
            
    mention_match_sources = list(set(mention_match_sources))
    matched_campaign_mentions = list(set(matched_campaign_mentions))
    matched_campaign_hashtags = list(set([match["hashtag"] for match in detected_campaign_hashtags]))
    
    campaign_mention_score = 0
    if ocr_mention_found:
        campaign_mention_score = 80
    elif transcript_mention_found:
        campaign_mention_score = 70
    elif metadata_mention_found:
        campaign_mention_score = 50
    elif filename_mention_found:
        campaign_mention_score = 30
        
    hashtags = _extract_hashtags(campaign_brief)
    required_points = _extract_required_points(campaign_brief)
    if pre_extracted_forbidden_claims is not None:
        forbidden_claims = pre_extracted_forbidden_claims
    else:
        forbidden_claims = _extract_forbidden_claims(campaign_brief)

    brand_candidates = _extract_brand_candidates(campaign_brief, brand_aliases)
    if reference_transcript:
        brand_candidates = list(dict.fromkeys(brand_candidates + _extract_brand_candidates(reference_transcript, brand_aliases)))
        
    # Identify if the campaign is Dopamine under strict safeguards
    is_dopamine = False
    canonical_brand_is_dopamine = any(c == "دوبامين" for c in brand_candidates)
    aliases_contain_dopamine = False
    if brand_aliases:
        for k, v in brand_aliases.items():
            if "dopamine" in k.lower() or "dopeamine" in k.lower():
                aliases_contain_dopamine = True
            for alias in v:
                if "dopamine" in alias.lower() or "dopeamine" in alias.lower():
                    aliases_contain_dopamine = True
    raw_brief_contains_dopamine = False
    if campaign_brief and ("dopeamine_sa" in campaign_brief.lower() or "دوبامين" in campaign_brief):
        raw_brief_contains_dopamine = True
        
    if canonical_brand_is_dopamine or aliases_contain_dopamine or raw_brief_contains_dopamine:
        is_dopamine = True

    if is_dopamine:
        if "دوبامين" not in brand_candidates:
            brand_candidates.append("دوبامين")
        if brand_aliases is None:
            brand_aliases = {}
        else:
            brand_aliases = dict(brand_aliases)
        
        dopamine_variants = ["دوبامين", "الدوبامين", "دوبامن", "دوبمين", "دوبامبن", "دوباماين", "دوجامين", "دوبسامين", "dopeamine", "dopamine", "Dopeamine", "Dopamine", "@dopeamine_sa", "dopeamine_sa"]
        existing_aliases = brand_aliases.get("دوبامين", [])
        brand_aliases["دوبامين"] = list(set(existing_aliases + dopamine_variants))

    # Identify if the campaign is Bmore under strict safeguards
    is_bmore = False
    canonical_brand_is_bmore = any(c.lower() == "bmore" for c in brand_candidates)
    aliases_contain_bmore = False
    if brand_aliases:
        for k, v in brand_aliases.items():
            if "bmore" in k.lower() or "bloomore" in k.lower():
                aliases_contain_bmore = True
            for alias in v:
                if "bmore" in alias.lower() or "bloomore" in alias.lower() or "بي مور" in alias or "بي_مور" in alias or "بيمور" in alias:
                    aliases_contain_bmore = True
    raw_brief_contains_bmore = False
    if campaign_brief and ("bmore" in campaign_brief.lower() or "بي مور" in campaign_brief or "بي_مور" in campaign_brief or "بيمور" in campaign_brief):
        raw_brief_contains_bmore = True
        
    if canonical_brand_is_bmore or aliases_contain_bmore or raw_brief_contains_bmore:
        is_bmore = True

    if is_bmore:
        if "BMORE" not in brand_candidates:
            brand_candidates.append("BMORE")
        if brand_aliases is None:
            brand_aliases = {}
        else:
            brand_aliases = dict(brand_aliases)
        
        bmore_variants = ["بي مور", "بي_مور", "بيمور", "بلومور", "bloomore", "bloomore_shop", "bloomoreshop", "خطوتي_مع_بي_مور"]
        existing_aliases = brand_aliases.get("BMORE", [])
        brand_aliases["BMORE"] = list(set(existing_aliases + bmore_variants))
        
    matched_brands_list = []
    for candidate in brand_candidates:
        aliases = None
        if brand_aliases:
            for k, v in brand_aliases.items():
                if k.lower() == candidate.lower() or _normalize_for_comparison(k) == _normalize_for_comparison(candidate):
                    aliases = v
                    break
        
        tx_match = _find_brand_in_text(transcript_text, candidate, aliases)
        ocr_match = _find_brand_in_text(combined_ocr, candidate, aliases)
        
        # Determine if OCR match is sufficient (conf >= 75)
        ocr_valid = False
        ocr_conf = 0
        ocr_method = "none"
        if ocr_match:
            is_ar = any('\u0600' <= char <= '\u06FF' for char in candidate)
            matched_alias_ar = ""
            if ocr_match.get("matched_brand_aliases"):
                for ma in ocr_match["matched_brand_aliases"]:
                    if any('\u0600' <= char <= '\u06FF' for char in ma):
                        is_ar = True
                        matched_alias_ar = ma
                        break
            
            ocr_conf = ocr_match["confidence"]
            ocr_method = ocr_match["method"]
            if is_ar:
                if ocr_method in ("exact", "alias"):
                    ocr_conf = 100
                    ocr_method = "ocr_arabic"
                elif ocr_method in ("substring", "substring_alias"):
                    ocr_conf = 95
                    ocr_method = "ocr_arabic"
                elif ocr_method == "fuzzy":
                    ocr_conf = max(80, min(90, ocr_conf))
                    ocr_method = "ocr_arabic"
            else:
                if ocr_method == "fuzzy":
                    ocr_conf = max(75, min(90, ocr_conf))
                    ocr_method = "ocr_fuzzy"
                elif ocr_method in ("alias", "substring_alias"):
                    ocr_conf = 85
                    ocr_method = "ocr_fuzzy"
                else:
                    ocr_conf = 90
                    ocr_method = "ocr_exact"
            
            if ocr_conf >= 75:
                ocr_valid = True

        if tx_match or ocr_valid:
            sources = []
            confidence = 0
            matched_aliases = set()
            method = "none"
            if tx_match:
                sources.append("transcript")
                confidence = max(confidence, tx_match["confidence"])
                matched_aliases.update(tx_match["matched_brand_aliases"])
                method = tx_match["method"]
            if ocr_valid:
                sources.append("ocr")
                if ocr_conf > confidence:
                    confidence = ocr_conf
                    method = ocr_method
                if ocr_match.get("matched_brand_aliases"):
                    matched_aliases.update(ocr_match["matched_brand_aliases"])
                    
            matched_brands_list.append({
                "brand": candidate,
                "sources": sources,
                "confidence": confidence,
                "aliases": list(matched_aliases),
                "method": method
            })
            
    brand_mention_detected = len(matched_brands_list) > 0
    mention_sources = []
    for m in matched_brands_list:
        for src in m["sources"]:
            if src not in mention_sources:
                mention_sources.append(src)
                
    matched_brand = ""
    matched_brand_aliases = []
    brand_match_confidence = 0
    brand_match_type = "none"
    if matched_brands_list:
        best_match = sorted(matched_brands_list, key=lambda x: (x["confidence"], len(x["brand"])), reverse=True)[0]
        matched_brand = best_match["brand"]
        matched_brand_aliases = best_match["aliases"]
        brand_match_confidence = best_match["confidence"]
        brand_match_type = best_match["method"]

    if ocr_mention_found or transcript_mention_found:
        brand_mention_detected = True
        if ocr_mention_found and "ocr" not in mention_sources:
            mention_sources.append("ocr")
        if transcript_mention_found and "transcript" not in mention_sources:
            mention_sources.append("transcript")
        if not matched_brand:
            matched_brand = brand_candidates[0] if brand_candidates else (matched_campaign_mentions[0] if matched_campaign_mentions else "uplift")
        if brand_match_confidence < 90:
            brand_match_confidence = 100
        if brand_match_type == "none":
            brand_match_type = "ocr_exact" if ocr_mention_found else "exact"

    # Calculate onscreen_text_score locally if needed
    cta_detected = any(_contains_phrase(combined, phrase) for phrase in CTA_PATTERNS)
    offer_detected = any(re.search(pattern, combined, flags=re.IGNORECASE) for pattern in OFFER_PATTERNS)
    local_onscreen_text_score = 0
    if onscreen_texts:
        local_onscreen_text_score = 35.0
        if brand_mention_detected:
            local_onscreen_text_score += 35.0
        if cta_detected:
            local_onscreen_text_score += 15.0
        if offer_detected:
            local_onscreen_text_score += 15.0
        local_onscreen_text_score = max(0.0, min(100.0, local_onscreen_text_score))
        
    visual_requirements_score = 0
    visual_requirements_explanation = ""
    if is_visual_campaign:
        ref_sim_score = reference_similarity.get("reference_similarity_score", 0) if reference_similarity else 0
        vis_style = reference_similarity.get("visual_style_match", 0) if reference_similarity else 0
        comp_match = reference_similarity.get("composition_match", 0) if reference_similarity else 0
        pac_match = reference_similarity.get("pacing_match", 0) if reference_similarity else 0
        prod_vis = product_or_logo_visibility_score
        
        if reference_profile_provided:
            visual_requirements_score = int(round(
                ref_sim_score * 0.35 +
                vis_style * 0.25 +
                comp_match * 0.15 +
                pac_match * 0.10 +
                prod_vis * 0.15
            ))
            visual_requirements_explanation = (
                f"Visual requirements evaluated based on reference video similarity ({ref_sim_score}%), "
                f"visual style match ({vis_style}%), composition match ({comp_match}%), "
                f"pacing match ({pac_match}%), and product/logo visibility ({prod_vis}%)."
            )
        else:
            visual_requirements_score = int(round(
                prod_vis * 0.70 +
                local_onscreen_text_score * 0.30
            ))
            visual_requirements_explanation = (
                f"Visual requirements evaluated based on product/logo visibility ({prod_vis}%) "
                f"and onscreen text score ({int(local_onscreen_text_score)}%)."
            )
        visual_requirements_score = max(0, min(100, visual_requirements_score))
        
    if pre_extracted_talking_points:
        # Build talking point dicts from pre-extracted points (from the optimizer/pipeline)
        campaign_talking_points = []
        seen_ids = set()
        # Always include brand mention if present in brief
        brands = _extract_brand_candidates(campaign_brief, brand_aliases)
        if brands:
            campaign_talking_points.append({
                "id": "brand_mention",
                "label": "Brand mention",
                "source_text": brands[0],
                "category": "brand mention"
            })
            seen_ids.add("brand_mention")
        for pt in pre_extracted_talking_points:
            pt = pt.strip()
            if not pt:
                continue
            slug = _slugify(pt)
            if not slug or slug == "no":
                continue
            tp_id = "req_" + slug[:30]
            if tp_id in seen_ids:
                continue
            seen_ids.add(tp_id)
            campaign_talking_points.append({
                "id": tp_id,
                "label": pt,
                "source_text": pt,
                "category": "benefits"
            })
    else:
        campaign_talking_points = _extract_campaign_talking_points(campaign_brief, brand_aliases)
    embedding_model = _get_embedding_model()
    
    tp_coverage = []
    for tp in campaign_talking_points:
        if tp["id"] == "brand_mention" and (ocr_mention_found or transcript_mention_found):
            status = "covered"
            score = 100.0
            matched_text = matched_campaign_mentions[0] if matched_campaign_mentions else ""
            match_source = "ocr" if ocr_mention_found else "transcript"
            match_type = "exact"
        elif is_visual_campaign and _is_visual_requirement(tp["label"]):
            # Override for visual requirements using visual_requirements_score
            if visual_requirements_score >= 70:
                status = "covered"
                score = visual_requirements_score
                match_source = "visual_analysis"
                match_type = "visual"
            elif visual_requirements_score >= 40:
                status = "partial"
                score = visual_requirements_score
                match_source = "visual_analysis"
                match_type = "visual"
            else:
                status = "missing"
                score = visual_requirements_score
                match_source = "none"
                match_type = "none"
            matched_text = ""
        else:
            tx_res = _check_point_coverage(transcript_text, tp, brand_candidates, brand_aliases, embedding_model)
            ocr_res = _check_point_coverage(combined_ocr, tp, brand_candidates, brand_aliases, embedding_model)
            
            if tx_res["status"] == "covered" and ocr_res["status"] == "covered":
                status = "covered"
                score = max(tx_res["score"], ocr_res["score"])
                matched_text = tx_res["matched_text"] if tx_res["score"] >= ocr_res["score"] else ocr_res["matched_text"]
                match_source = "both"
                match_type = tx_res["match_type"] if tx_res["score"] >= ocr_res["score"] else ocr_res["match_type"]
            elif tx_res["status"] == "covered":
                status = "covered"
                score = tx_res["score"]
                matched_text = tx_res["matched_text"]
                match_source = "transcript"
                match_type = tx_res["match_type"]
            elif ocr_res["status"] == "covered":
                status = "covered"
                score = ocr_res["score"]
                matched_text = ocr_res["matched_text"]
                match_source = "ocr"
                match_type = ocr_res["match_type"]
            elif tx_res["status"] == "partial" and ocr_res["status"] == "partial":
                status = "partial"
                score = max(tx_res["score"], ocr_res["score"])
                matched_text = tx_res["matched_text"] if tx_res["score"] >= ocr_res["score"] else ocr_res["matched_text"]
                match_source = "both"
                match_type = tx_res["match_type"] if tx_res["score"] >= ocr_res["score"] else ocr_res["match_type"]
            elif tx_res["status"] == "partial":
                status = "partial"
                score = tx_res["score"]
                matched_text = tx_res["matched_text"]
                match_source = "transcript"
                match_type = tx_res["match_type"]
            elif ocr_res["status"] == "partial":
                status = "partial"
                score = ocr_res["score"]
                matched_text = ocr_res["matched_text"]
                match_source = "ocr"
                match_type = ocr_res["match_type"]
            else:
                status = "missing"
                score = 0
                matched_text = ""
                match_source = "none"
                match_type = "none"
            
        tp_coverage.append({
            "id": tp["id"],
            "label": tp["label"],
            "category": tp["category"],
            "status": status,
            "score": score,
            "matched_text": matched_text,
            "match_source": match_source,
            "match_type": match_type
        })

    # Calculate talking point coverage score
    non_brand_cta_forb_points = [cov for cov in tp_coverage if cov["id"] not in ("brand_mention", "cta") and cov["category"] != "forbidden/off-brief claims"]
    if non_brand_cta_forb_points:
        tp_coverage_score = sum(cov["score"] for cov in non_brand_cta_forb_points) / len(non_brand_cta_forb_points)
    else:
        tp_coverage_score = 100.0

    # Calculate optional semantic embedding score
    semantic_alignment_available = embedding_model is not None
    semantic_scores = []
    if semantic_alignment_available:
        chunks = [c.strip() for c in re.split(r'[.!?\n]+', combined) if len(c.strip()) > 5]
        if chunks:
            try:
                chunk_embs = embedding_model.encode(chunks)
                chunk_embs_norm = [emb / np.linalg.norm(emb) for emb in chunk_embs]
                for tp in campaign_talking_points:
                    if tp["id"] in ("brand_mention", "cta") or tp["category"] == "forbidden/off-brief claims":
                        continue
                    tp_emb = embedding_model.encode(tp["source_text"])
                    tp_emb_norm = tp_emb / np.linalg.norm(tp_emb)
                    max_sim = 0.0
                    for c_emb_norm in chunk_embs_norm:
                        sim = float(np.dot(tp_emb_norm, c_emb_norm))
                        if sim > max_sim:
                            max_sim = sim
                    semantic_scores.append(max_sim * 100.0)
            except Exception as e:
                print(f"Error computing semantic alignment score: {e}")
                
    semantic_alignment_score = _clamp_score(sum(semantic_scores) / len(semantic_scores)) if semantic_scores else 0

    # Brand, CTA, and Keyword scores
    keywords_detected = [kw for kw in brief_keywords if _contains_phrase(combined, kw)]
    hashtags_detected = [tag for tag in hashtags if _contains_phrase(combined, tag)]
    cta_detected = any(_contains_phrase(combined, phrase) for phrase in CTA_PATTERNS)
    offer_detected = any(re.search(pattern, combined, flags=re.IGNORECASE) for pattern in OFFER_PATTERNS)

    keyword_score = (len(keywords_detected) / len(brief_keywords) * 100.0) if brief_keywords else _text_similarity(campaign_brief, combined)
    brand_score = 100.0 if brand_mention_detected else 0.0

    # CTA calibration: reduce penalty when brief doesn't explicitly require CTA
    if campaign_rules and "cta_required" in campaign_rules:
        cta_is_required = (campaign_rules.get("cta_required") == "yes")
    else:
        cta_is_required = _brief_requires_cta(campaign_brief)
    if cta_detected:
        cta_score = 100.0
    elif cta_is_required:
        cta_score = 45.0   # stronger penalty when brief requires CTA
    else:
        cta_score = 70.0   # softer penalty when CTA is optional

    # CTA weight depends on whether brief requires it
    if cta_is_required:
        cta_weight = 0.15
    else:
        cta_weight = 0.05  # reduced weight, surplus goes to tp_coverage
    cta_weight_surplus = 0.15 - cta_weight  # 0.10 when CTA not required, 0.0 when required

    # Forbidden claims penalty
    penalty = 0.0
    for cov in tp_coverage:
        if cov["category"] == "forbidden/off-brief claims":
            if cov["status"] == "covered":
                penalty += 20.0
            elif cov["status"] == "partial":
                penalty += 10.0

    # Final brief alignment score calculation
    if semantic_alignment_available:
        brief_alignment_score = (
            brand_score * 0.20 +
            cta_score * cta_weight +
            tp_coverage_score * (0.45 + cta_weight_surplus) +
            keyword_score * 0.10 +
            semantic_alignment_score * 0.10
        )
    else:
        brief_alignment_score = (
            brand_score * 0.20 +
            cta_score * cta_weight +
            tp_coverage_score * (0.55 + cta_weight_surplus) +
            keyword_score * 0.10
        )
    brief_alignment_score = _clamp_score(brief_alignment_score - penalty)

    # Explanation generator
    explanation_parts = []
    if brand_mention_detected:
        explanation_parts.append(f"covers the brand mention ('{matched_brand}')")
    else:
        explanation_parts.append("misses the brand mention")

    covered_labels = [cov["label"] for cov in tp_coverage if cov["status"] == "covered" and cov["id"] not in ("brand_mention", "cta") and cov["category"] != "forbidden/off-brief claims"]
    partial_labels = [cov["label"] for cov in tp_coverage if cov["status"] == "partial" and cov["id"] not in ("brand_mention", "cta") and cov["category"] != "forbidden/off-brief claims"]
    missing_labels = [cov["label"] for cov in tp_coverage if cov["status"] == "missing" and cov["id"] not in ("brand_mention", "cta") and cov["category"] != "forbidden/off-brief claims"]

    if covered_labels:
        explanation_parts.append(f"covers key talking points: {', '.join(covered_labels)}")
    if partial_labels:
        explanation_parts.append(f"partially covers: {', '.join(partial_labels)}")
    if missing_labels:
        explanation_parts.append(f"misses: {', '.join(missing_labels)}")

    if cta_detected:
        explanation_parts.append("includes a call to action")
    else:
        explanation_parts.append("misses a clear call to action")

    detected_forb = [cov["label"] for cov in tp_coverage if cov["category"] == "forbidden/off-brief claims" and cov["status"] != "missing"]
    if detected_forb:
        explanation_parts.append(f"includes forbidden claims: {', '.join(detected_forb)}")

    brief_alignment_explanation = "Candidate " + ", ".join(explanation_parts) + "."

    # Legacy variables compatibility
    if is_visual_campaign:
        covered_points = []
        missing_points = []
        for cov in tp_coverage:
            if cov["id"] in ("brand_mention", "cta") or cov["category"] == "forbidden/off-brief claims":
                continue
            if cov["status"] in ("covered", "partial"):
                covered_points.append(cov["label"])
            else:
                missing_points.append(cov["label"])
    else:
        covered_points = [point for point in required_points if _text_similarity(point, combined) >= 30 or _contains_phrase(combined, point)]
        missing_points = [point for point in required_points if point not in covered_points]
        
    off_brief_notes = [claim for claim in forbidden_claims if _contains_phrase(combined, claim)]

    top_ocr_campaign_terms = _extract_top_ocr_campaign_terms(
        onscreen_texts=onscreen_texts,
        brand_candidates=brand_candidates,
        brand_aliases=brand_aliases,
        brief_keywords=brief_keywords,
        cta_patterns=CTA_PATTERNS,
        offer_patterns=OFFER_PATTERNS,
    )

    return {
        "brand_mention_detected": brand_mention_detected,
        "mention_sources": mention_sources,
        "matched_brand": matched_brand,
        "matched_brand_aliases": matched_brand_aliases,
        "brand_match_confidence": brand_match_confidence,
        "brand_match_type": brand_match_type,
        "matched_brands": matched_brands_list,
        "cta_detected": cta_detected,
        "offer_or_code_detected": offer_detected,
        "campaign_keywords_detected": sorted(set(keywords_detected + hashtags_detected), key=str.lower),
        "required_points_covered": covered_points,
        "missing_required_points": missing_points,
        "off_brief_notes": off_brief_notes,
        "brief_alignment_score": brief_alignment_score,
        "reference_transcript_similarity_score": _text_similarity(transcript_text, reference_transcript or ""),
        "message_alignment_score": _text_similarity(combined, campaign_brief),
        "keyword_overlap_score": _clamp_score(keyword_score),
        "structure_similarity_score": _text_similarity(transcript_text[:1000], (reference_transcript or "")[:1000]),
        "cta_similarity_score": 100 if cta_detected and any(_contains_phrase(reference_transcript or "", phrase) for phrase in CTA_PATTERNS) else 0,
        "top_ocr_campaign_terms": top_ocr_campaign_terms,
        # New semantic alignment fields
        "campaign_talking_points": campaign_talking_points,
        "talking_point_coverage": tp_coverage,
        "semantic_alignment_available": semantic_alignment_available,
        "semantic_alignment_score": semantic_alignment_score,
        "brief_alignment_explanation": brief_alignment_explanation,
        "cta_is_required": cta_is_required,
        "cta_weight_used": round(cta_weight, 4),
        "visual_requirements_score": visual_requirements_score,
        "visual_requirements_explanation": visual_requirements_explanation,
        "required_mentions": required_mentions,
        "required_hashtags": required_hashtags,
        "official_handles": official_handles,
        "matched_campaign_mentions": matched_campaign_mentions,
        "matched_campaign_hashtags": matched_campaign_hashtags,
        "campaign_mention_detected": campaign_mention_detected,
        "campaign_mention_score": campaign_mention_score,
        "mention_match_sources": mention_match_sources,
    }


def _video_profile(video_path: str) -> Dict[str, Any]:
    key = _get_video_cache_key(video_path)
    cached = _load_cache(key, "video_profile")
    if cached:
        try:
            cached["mean_hist"] = np.array(cached["mean_hist"], dtype=np.float32)
            return cached
        except Exception:
            pass

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"valid": False, "error": "Cannot open video"}
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if total_frames > 0 and fps > 0 else 0.0
        frames = _sample_video_frames(video_path, max_frames=10)
        histograms = []
        brightness = []
        for frame in frames:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            histograms.append(hist.flatten())
            brightness.append(float(np.mean(hsv[:, :, 2])))
        mean_hist = np.mean(histograms, axis=0) if histograms else np.zeros(24 * 24, dtype=np.float32)
        profile_data = {
            "valid": True,
            "fps": fps,
            "width": width,
            "height": height,
            "duration_sec": duration,
            "aspect_ratio": width / height if height else 0.0,
            "mean_hist": mean_hist.tolist(),
            "brightness": float(np.mean(brightness)) if brightness else 0.0,
            "sampled_frame_count": len(frames),
        }
        _save_cache(key, "video_profile", profile_data)
        profile_data["mean_hist"] = mean_hist
        return profile_data
    finally:
        cap.release()


def _profile_similarity(candidate: Dict[str, Any], reference: Dict[str, Any]) -> Dict[str, Any]:
    if not candidate.get("valid") or not reference.get("valid"):
        return {
            "reference_similarity_score": 0,
            "visual_style_match": 0,
            "pacing_match": 0,
            "composition_match": 0,
            "face_presence_match": 0,
            "notes": "Reference comparison was unavailable because one video could not be opened.",
        }

    hist_corr = cv2.compareHist(
        np.asarray(candidate["mean_hist"], dtype=np.float32),
        np.asarray(reference["mean_hist"], dtype=np.float32),
        cv2.HISTCMP_CORREL,
    )
    visual_style = _clamp_score(((hist_corr + 1.0) / 2.0) * 100.0)
    duration_ratio = min(candidate["duration_sec"], reference["duration_sec"]) / max(candidate["duration_sec"], reference["duration_sec"], 0.001)
    fps_ratio = min(candidate["fps"], reference["fps"]) / max(candidate["fps"], reference["fps"], 0.001)
    pacing = _clamp_score((duration_ratio * 0.7 + fps_ratio * 0.3) * 100.0)
    aspect_delta = abs(candidate["aspect_ratio"] - reference["aspect_ratio"])
    brightness_delta = abs(candidate["brightness"] - reference["brightness"]) / 255.0
    composition = _clamp_score(100.0 - aspect_delta * 80.0 - brightness_delta * 40.0)
    overall = _clamp_score(visual_style * 0.4 + pacing * 0.3 + composition * 0.3)
    return {
        "reference_similarity_score": overall,
        "visual_style_match": visual_style,
        "pacing_match": pacing,
        "composition_match": composition,
        "face_presence_match": 0,
        "notes": "Candidate was compared to the shared reference video using frame color, duration, fps, and composition heuristics.",
    }


def _face_presence(video_path: str) -> Dict[str, Any]:
    key = _get_video_cache_key(video_path)
    cached = _load_cache(key, "face")
    if cached:
        return cached

    try:
        from src.detection.vision.face_detector import detect_face_detailed

        result = detect_face_detailed(video_path)
        profile = _video_profile(video_path)
        frame_area = float(profile.get("width", 0) * profile.get("height", 0))
        frames_with_face = sum(1 for frame in result.frame_detections if frame.has_face)
        max_face_area_ratio = 0.0
        for frame in result.frame_detections:
            for box in frame.bounding_boxes:
                width = max(0.0, float(box[2]) - float(box[0]))
                height = max(0.0, float(box[3]) - float(box[1]))
                if frame_area > 0:
                    max_face_area_ratio = max(max_face_area_ratio, (width * height) / frame_area)
        score = result.detection_ratio * 100.0
        face_res = {
            "face_presence_score": _clamp_score(score),
            "has_face": result.has_face,
            "sampled_frames": result.total_frames_sampled,
            "frames_with_face": frames_with_face,
            "face_ratio": result.detection_ratio,
            "max_face_area_ratio": round(max_face_area_ratio, 4),
            "face_notes": f"General face detector: {frames_with_face}/{result.total_frames_sampled} sampled frames with face.",
        }
        _save_cache(key, "face", face_res)
        return face_res
    except Exception as exc:
        return {
            "face_presence_score": 0,
            "has_face": False,
            "sampled_frames": 0,
            "frames_with_face": 0,
            "face_ratio": 0.0,
            "max_face_area_ratio": 0.0,
            "face_notes": f"Face analysis failed: {exc}",
        }


def _onscreen_text_score(ocr_result: OCRResult, compliance: Dict[str, Any]) -> int:
    if ocr_result.ocr_status != "available":
        return 0
    score = 35.0 if ocr_result.onscreen_texts else 0.0
    if "ocr" in compliance.get("mention_sources", []):
        score += 35.0
    if compliance.get("cta_detected"):
        score += 15.0
    if compliance.get("offer_or_code_detected"):
        score += 15.0
    return _clamp_score(score)


def _weighted_final_score(
    *,
    reference_similarity_score: int,
    brief_alignment_score: int,
    reference_transcript_similarity_score: int,
    onscreen_text_score: int,
    face_presence_score: int,
    has_reference_video: bool,
    has_reference_transcript: bool,
    face_is_required: bool = False,
    product_or_logo_visibility_score: int = 0,
) -> int:
    if face_is_required:
        base_weights = {
            "brief": 0.35,
            "reference_content": 0.25 if has_reference_video else 0.0,
            "product_logo_visibility": 0.10,
            "ocr": 0.10,
            "transcript": 0.10 if has_reference_transcript else 0.0,
            "face": 0.10,
        }
    else:
        base_weights = {
            "brief": 0.35,
            "reference_content": 0.25 if has_reference_video else 0.0,
            "product_logo_visibility": 0.20,
            "ocr": 0.10,
            "transcript": 0.10 if has_reference_transcript else 0.0,
            "face": 0.0,
        }
    total_base_weight = sum(base_weights.values())
    if total_base_weight > 0:
        normalized_weights = {k: v / total_base_weight for k, v in base_weights.items()}
    else:
        normalized_weights = {k: 0.0 for k in base_weights}

    score = (
        brief_alignment_score * normalized_weights["brief"]
        + reference_similarity_score * normalized_weights["reference_content"]
        + product_or_logo_visibility_score * normalized_weights["product_logo_visibility"]
        + onscreen_text_score * normalized_weights["ocr"]
        + reference_transcript_similarity_score * normalized_weights["transcript"]
        + face_presence_score * normalized_weights["face"]
    )
    return _clamp_score(score)



def _decision(score: int) -> str:
    if score >= 80:
        return "APPROVED"
    if score >= 60:
        return "APPROVED_REVIEW"
    return "REJECTED_REVIEW"


def _confidence(transcript: TranscriptResult, ocr: OCRResult, reference_video_path: Optional[str], reference_transcript: Optional[str]) -> int:
    confidence = 100
    if transcript.transcript_status != "available":
        confidence -= 20
    if ocr.ocr_status != "available":
        confidence -= 10
    if not reference_video_path:
        confidence -= 5
    if not reference_transcript:
        confidence -= 5
    return _clamp_score(confidence)


def _candidate_transcript_for(candidate_path: str, candidate_transcripts: Optional[Any], index: int) -> Optional[str]:
    if not candidate_transcripts:
        return None
    if isinstance(candidate_transcripts, dict):
        val = candidate_transcripts.get(candidate_path)
        if val is not None:
            return val
        val = candidate_transcripts.get(os.path.basename(candidate_path))
        if val is not None:
            return val
        norm_c = os.path.normpath(candidate_path)
        for k, v in candidate_transcripts.items():
            if os.path.normpath(str(k)) == norm_c or os.path.basename(str(k)) == os.path.basename(candidate_path):
                return v
    if isinstance(candidate_transcripts, Sequence) and not isinstance(candidate_transcripts, (str, bytes)):
        if index < len(candidate_transcripts):
            return candidate_transcripts[index]
    return None


def _candidate_summary(
    candidate_name: str, 
    score: int, 
    compliance: Dict[str, Any], 
    transcript: TranscriptResult, 
    ocr: OCRResult, 
    has_reference_transcript: bool = True,
    decision: Optional[str] = None,
    campaign_rules: Optional[Dict[str, str]] = None,
    membership: Optional[str] = None,
) -> tuple[str, List[str]]:
    dec = decision if decision is not None else _decision(score)
    summary = f"{candidate_name} scored {score}/100 with decision {dec}."
    recommendations: List[str] = []
    
    brand_visibility = (campaign_rules or {}).get("brand_visibility", "recommended")
    is_brand_hard_issue = not (brand_visibility in ("recommended", "optional") and membership == "IN_CAMPAIGN")
    
    if not compliance.get("brand_mention_detected") and is_brand_hard_issue:
        recommendations.append("Add a clear brand mention in the spoken audio or on-screen text.")
        
    cta_is_required = compliance.get("cta_is_required", True)
    if campaign_rules and campaign_rules.get("cta_required") == "no":
        cta_is_required = False
        
    if not compliance.get("cta_detected") and cta_is_required:
        recommendations.append("Add or clarify the campaign call to action.")
    if compliance.get("missing_required_points"):
        recommendations.append("Cover the missing required talking points from the campaign brief.")
    if transcript.transcript_status != "available":
        recommendations.append("Provide a transcript or enable Whisper to improve confidence.")
    if ocr.ocr_status != "available":
        recommendations.append("Enable an OCR backend to verify on-screen campaign text.")
    if not has_reference_transcript:
        recommendations.append("Upload reference transcript to improve script similarity scoring.")
    return summary, recommendations


def _rank_and_summarize(report: Dict[str, Any]) -> Dict[str, Any]:
    ranked = sorted(report["results"], key=lambda item: item["final_score"], reverse=True)
    for rank, result in enumerate(ranked, start=1):
        result["rank"] = rank
    report["results"] = ranked
    report["candidates_ranked_by_final_score"] = [
        {
            "candidate_video": result["candidate_video"],
            "rank": result["rank"],
            "final_score": result["final_score"],
            "decision": result["decision"],
        }
        for result in ranked
    ]
    report["best_candidate_overall"] = ranked[0]["candidate_video"] if ranked else ""
    report["candidates_requiring_review"] = [
        result["candidate_video"]
        for result in ranked
        if result["decision"] in {"APPROVED_REVIEW", "REJECTED_REVIEW"}
    ]
    report["rejected_candidates"] = [
        result["candidate_video"]
        for result in ranked
        if result["decision"] == "REJECTED_REVIEW"
    ]

    reference_scores = [result["reference_similarity_score"] for result in ranked if result.get("reference_similarity_available")]
    if reference_scores:
        best_ref = max(ranked, key=lambda item: item["reference_similarity_score"])
        low_ref = min(ranked, key=lambda item: item["reference_similarity_score"])
        report["reference_video_summary"] = {
            "best_matching_candidate_to_reference": best_ref["candidate_video"],
            "best_reference_similarity_score": best_ref["reference_similarity_score"],
            "lowest_matching_candidate_to_reference": low_ref["candidate_video"],
            "lowest_reference_similarity_score": low_ref["reference_similarity_score"],
            "average_reference_similarity_score": _clamp_score(sum(reference_scores) / len(reference_scores)),
        }
    else:
        report["reference_video_summary"] = {}

    transcript_scores = [result["reference_transcript_similarity_score"] for result in ranked if result.get("reference_transcript_available")]
    if transcript_scores:
        best_tx = max(ranked, key=lambda item: item["reference_transcript_similarity_score"])
        report["reference_transcript_summary"] = {
            "best_matching_candidate_transcript": best_tx["candidate_video"],
            "best_transcript_similarity_score": best_tx["reference_transcript_similarity_score"],
            "average_transcript_similarity_score": _clamp_score(sum(transcript_scores) / len(transcript_scores)),
        }
    else:
        report["reference_transcript_summary"] = {
            "note": "Upload reference transcript to improve script similarity scoring."
        }
    return report


def extract_ocr_mentions(raw_ocr: Optional[List[str]], clean_ocr: Optional[List[str]]) -> List[str]:
    """Scans clean and raw OCR lists for handles matching @[A-Za-z0-9._]+.
    Deduplicates case-insensitively while preserving original case.
    """
    import re
    detected_mentions = []
    mention_pattern = re.compile(r"@[A-Za-z0-9._]+")
    
    seen_mentions_lower = set()
    ocr_sources = []
    if isinstance(raw_ocr, list):
        ocr_sources.append(raw_ocr)
    if isinstance(clean_ocr, list):
        ocr_sources.append(clean_ocr)
        
    for text_list in ocr_sources:
        for text in text_list:
            if not text:
                continue
            matches = mention_pattern.findall(text)
            for match in matches:
                match_lower = match.lower()
                if match_lower not in seen_mentions_lower:
                    seen_mentions_lower.add(match_lower)
                    detected_mentions.append(match)
    return detected_mentions


def _compute_campaign_membership(
    *,
    brand_mention_detected: bool,
    logo_or_brand_text_detected: bool,
    brief_alignment_score: int,
    product_or_logo_visibility_score: int,
    talking_point_coverage: List[Dict[str, Any]],
    reference_content_similarity_score: int,
    reference_driven_campaign: bool = False,
    reference_similarity_score: int = 0,
    visual_style_match: int = 0,
    composition_match: int = 0,
    pacing_match: int = 0,
    campaign_mention_detected: bool = False,
    campaign_mention_score: int = 0,
    mention_match_sources: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute campaign membership score and classification.

    Returns dict with campaign_membership_score (0-100), membership category,
    and a human-readable explanation.
    
    When reference_driven_campaign=True, brand_mention_detected is not required
    for IN_CAMPAIGN. Instead, reference similarity and talking point coverage
    carry more weight.
    """
    score = 0.0
    reasons: List[str] = []

    if reference_driven_campaign:
        # Reference-driven: use visual metrics directly if provided
        if reference_similarity_score > 0 or visual_style_match > 0:
            if reference_similarity_score >= 85:
                score += 35.0
                reasons.append(f"ref similarity {reference_similarity_score} >= 85 (+35)")
            elif reference_similarity_score >= 75:
                score += 25.0
                reasons.append(f"ref similarity {reference_similarity_score} >= 75 (+25)")
                
            if visual_style_match >= 80:
                score += 25.0
                reasons.append(f"visual style match {visual_style_match} >= 80 (+25)")
            elif visual_style_match >= 70:
                score += 15.0
                reasons.append(f"visual style match {visual_style_match} >= 70 (+15)")
                
            if composition_match >= 85:
                score += 15.0
                reasons.append(f"composition match {composition_match} >= 85 (+15)")
                
            if pacing_match >= 60:
                score += 10.0
                reasons.append(f"pacing match {pacing_match} >= 60 (+10)")
        else:
            # Fall back to original reference_content_similarity_score / visibility scoring
            if reference_content_similarity_score >= 50:
                score += 35.0
                reasons.append(f"ref content similarity {reference_content_similarity_score} >= 50 (+35)")
            elif reference_content_similarity_score >= 30:
                score += 20.0
                reasons.append(f"ref content similarity {reference_content_similarity_score} >= 30 (+20)")
                
            if product_or_logo_visibility_score >= 30:
                score += 15.0
                reasons.append(f"product/logo visibility {product_or_logo_visibility_score} >= 30 (+15)")
            elif product_or_logo_visibility_score >= 10:
                score += 5.0
                reasons.append(f"product/logo visibility {product_or_logo_visibility_score} >= 10 (+5)")
                
        # Bonuses
        if brand_mention_detected:
            score += 10.0
            reasons.append("brand mention bonus (+10)")
        if logo_or_brand_text_detected:
            score += 10.0
            reasons.append("brand logo/text on screen bonus (+10)")
            
        # Brief alignment
        if brief_alignment_score >= 50:
            score += 10.0
            reasons.append(f"brief alignment {brief_alignment_score} >= 50 (+10)")
        elif brief_alignment_score >= 30:
            score += 5.0
            reasons.append(f"brief alignment {brief_alignment_score} >= 30 (+5)")
            
        # Talking points coverage
        content_tps = [tp for tp in talking_point_coverage
                       if tp.get("id") not in ("brand_mention", "cta")
                       and tp.get("category") != "forbidden/off-brief claims"]
        if content_tps:
            covered_count = sum(1 for tp in content_tps if tp.get("status") == "covered")
            ratio = covered_count / len(content_tps)
            tp_pts = ratio * 10.0
            score += tp_pts
            if tp_pts > 0:
                reasons.append(f"talking point coverage {covered_count}/{len(content_tps)} (+{int(tp_pts)})")
    else:
        # Standard mode (unchanged)
        # Signal 1: Brand mention detected (30 pts)
        if brand_mention_detected:
            score += 30.0
            reasons.append("brand mention detected (+30)")

        # Signal 2: Logo/brand text on screen (15 pts)
        if logo_or_brand_text_detected:
            score += 15.0
            reasons.append("brand logo/text on screen (+15)")

        # Signal 3: Brief alignment >= 50 (20 pts)
        if brief_alignment_score >= 50:
            score += 20.0
            reasons.append(f"brief alignment {brief_alignment_score} >= 50 (+20)")
        elif brief_alignment_score >= 30:
            partial = 10.0
            score += partial
            reasons.append(f"brief alignment {brief_alignment_score} >= 30 (+{int(partial)})")

        # Signal 4: Product/logo visibility >= 30 (15 pts)
        if product_or_logo_visibility_score >= 30:
            score += 15.0
            reasons.append(f"product/logo visibility {product_or_logo_visibility_score} >= 30 (+15)")

        # Signal 5: Talking point coverage ratio (10 pts)
        content_tps = [tp for tp in talking_point_coverage
                       if tp.get("id") not in ("brand_mention", "cta")
                       and tp.get("category") != "forbidden/off-brief claims"]
        if content_tps:
            covered_count = sum(1 for tp in content_tps if tp.get("status") == "covered")
            ratio = covered_count / len(content_tps)
            tp_pts = ratio * 10.0
            score += tp_pts
            if tp_pts > 0:
                reasons.append(f"talking point coverage {covered_count}/{len(content_tps)} (+{int(tp_pts)})")

        # Signal 6: Reference content similarity >= 40 (10 pts)
        if reference_content_similarity_score >= 40:
            score += 10.0
            reasons.append(f"reference content similarity {reference_content_similarity_score} >= 40 (+10)")

    membership_score = _clamp_score(score)

    if reference_driven_campaign:
        # Reference-driven: check if visual signals or visibility match floor criteria
        visual_signals_strong = (reference_similarity_score >= 75 and visual_style_match >= 70)
        strong_floor_2 = (reference_similarity_score >= 80 and product_or_logo_visibility_score >= 50)
        
        if visual_signals_strong or strong_floor_2:
            membership = "IN_CAMPAIGN"
        else:
            # Fallback standard reference-driven rules
            if membership_score >= 55 and (reference_content_similarity_score >= 50 or product_or_logo_visibility_score >= 50):
                membership = "IN_CAMPAIGN"
            elif membership_score < 25:
                membership = "OUT_OF_CAMPAIGN"
            else:
                membership = "POSSIBLY_IN_CAMPAIGN"
        reasons.append("(reference-driven campaign mode)")
    else:
        # Standard: conservative rules per user safeguards
        # IN_CAMPAIGN requires score >= 65 AND brand_mention_detected
        # OUT_OF_CAMPAIGN if score < 35 OR (no brand AND low product visibility)
        if membership_score >= 65 and brand_mention_detected:
            membership = "IN_CAMPAIGN"
        elif membership_score < 35 or (not brand_mention_detected and product_or_logo_visibility_score < 30):
            membership = "OUT_OF_CAMPAIGN"
        else:
            membership = "POSSIBLY_IN_CAMPAIGN"

    # If campaign mention is detected, enforce floors and membership categories
    if campaign_mention_detected:
        ocr_mention_found = "ocr" in (mention_match_sources or [])
        transcript_mention_found = "transcript" in (mention_match_sources or [])
        metadata_mention_found = any(src in (mention_match_sources or []) for src in ("caption", "metadata"))
        filename_mention_found = "filename" in (mention_match_sources or [])
        
        if ocr_mention_found:
            if membership_score < 80:
                membership_score = 80
            membership = "IN_CAMPAIGN"
            reasons.append("Official campaign mention detected on-screen")
        elif transcript_mention_found:
            if membership_score < 70:
                membership_score = 70
            membership = "IN_CAMPAIGN"
            reasons.append("Official campaign mention detected in transcript")
        elif metadata_mention_found:
            if membership_score < 50:
                membership_score = 50
            if membership == "OUT_OF_CAMPAIGN":
                membership = "POSSIBLY_IN_CAMPAIGN"
            reasons.append("Campaign mention detected in metadata")
        elif filename_mention_found:
            if membership_score < 30:
                membership_score = 30
            if membership == "OUT_OF_CAMPAIGN":
                membership = "POSSIBLY_IN_CAMPAIGN"
            reasons.append("Campaign mention detected in filename")
            
        if membership == "OUT_OF_CAMPAIGN":
            membership = "POSSIBLY_IN_CAMPAIGN"

    explanation = f"Membership score {membership_score}/100 → {membership}. Signals: {'; '.join(reasons) if reasons else 'none'}."

    return {
        "campaign_membership_score": membership_score,
        "membership": membership,
        "membership_explanation": explanation,
    }


def _calibrated_decision(final_score: int, membership: str) -> str:
    """Decision with membership-aware promotion.

    IN_CAMPAIGN candidates with final_score >= 70 are promoted to APPROVED.
    OUT_OF_CAMPAIGN candidates with final_score < 30 are REJECTED_REVIEW.
    Otherwise, standard thresholds apply (80/60).
    """
    if membership == "IN_CAMPAIGN" and final_score >= 70:
        return "APPROVED"
    if membership == "OUT_OF_CAMPAIGN" and final_score < 30:
        return "REJECTED_REVIEW"
    # Standard thresholds
    if final_score >= 80:
        return "APPROVED"
    if final_score >= 60:
        return "APPROVED_REVIEW"
    return "REJECTED_REVIEW"


def save_campaign_excel_report(report: Dict[str, Any], output_path: str) -> str:
    import pandas as pd

    rows = []
    for result in report.get("results", []):
        rows.append(
            {
                "rank": result.get("rank"),
                "candidate_video": result.get("candidate_video"),
                "final_score": result.get("final_score"),
                "decision": result.get("decision"),
                "confidence": result.get("confidence"),
                "reference_similarity_score": result.get("reference_similarity_score"),
                "brief_alignment_score": result.get("brief_alignment_score"),
                "reference_transcript_similarity_score": result.get("reference_transcript_similarity_score"),
                "onscreen_text_score": result.get("onscreen_text_score"),
                "face_presence_score": result.get("face_presence_score"),
                
                # New fields in Excel
                "face_status": result.get("face_status"),
                "face_is_required": result.get("face_is_required"),
                "face_weight_used": result.get("face_weight_used"),
                "face_evaluation_note": result.get("face_evaluation_note"),
                "product_or_logo_visibility_score": result.get("product_or_logo_visibility_score"),
                "brand_visual_presence_score": result.get("brand_visual_presence_score"),
                "product_keywords_detected": ", ".join(result.get("product_keywords_detected", [])),
                "logo_or_brand_text_detected": result.get("logo_or_brand_text_detected"),
                "reference_content_similarity_score": result.get("reference_content_similarity_score"),
                "reference_visual_style_score": result.get("reference_visual_style_score"),
                "reference_product_logo_similarity_score": result.get("reference_product_logo_similarity_score"),
                "scoring_profile": result.get("scoring_profile"),
                "final_score_explanation": result.get("final_score_explanation"),
                "visual_requirements_score": result.get("visual_requirements_score"),
                "visual_requirements_explanation": result.get("visual_requirements_explanation"),
                "python_executable": result.get("python_executable"),
                "ocr_engine_import_path": result.get("ocr_engine_import_path"),

                "transcript_status": result.get("transcript_status"),
                "transcript_source": result.get("transcript_source"),
                "whisper_model_used": result.get("whisper_model_used", ""),
                "transcription_language_forced": result.get("transcription_language_forced", False),
                "audio_preprocessing_status": result.get("audio_preprocessing_status", ""),
                "audio_preprocessing_error": result.get("audio_preprocessing_error", ""),
                "whisper_initial_prompt_used": result.get("whisper_initial_prompt_used", False),
                "transcript_text_raw": result.get("transcript_text_raw", ""),
                "transcript_quality_score": result.get("transcript_quality_score", 0),
                "transcript_quality_notes": result.get("transcript_quality_notes", ""),
                "ocr_status": result.get("ocr_status"),
                "brand_mention_detected": result.get("brand_mention_detected"),
                "mention_sources": ", ".join(result.get("mention_sources", [])),
                "cta_detected": result.get("cta_detected"),
                "campaign_keywords_detected": ", ".join(result.get("campaign_keywords_detected", [])),
                "missing_required_points": " | ".join(result.get("missing_required_points", [])),
                "detected_mentions": ", ".join(result.get("detected_mentions", [])),
                "mention_count": result.get("mention_count", 0),
                "campaign_membership_score": result.get("campaign_membership_score"),
                "membership": result.get("membership"),
                "membership_explanation": result.get("membership_explanation"),
                "cta_is_required": result.get("cta_is_required"),
                "cta_weight_used": result.get("cta_weight_used"),
                "calibration_boost": (result.get("calibration_adjustments") or {}).get("boost", 0),
                "calibration_penalty": (result.get("calibration_adjustments") or {}).get("penalty", 0),
                "calibration_reason": (result.get("calibration_adjustments") or {}).get("reason", ""),
                "decision_confidence": result.get("decision_confidence"),
                "decision_reasons": ", ".join(f"[{item.get('type')}] {item.get('label')}" for item in result.get("decision_reasons", [])),
                "rule_face_required": report.get("campaign_rules", {}).get("face_required"),
                "rule_cta_required": report.get("campaign_rules", {}).get("cta_required"),
                "rule_product_only_allowed": report.get("campaign_rules", {}).get("product_only_allowed"),
                "rule_minimum_brand_visibility": report.get("campaign_rules", {}).get("minimum_brand_visibility"),
                "rule_reference_style_strictness": report.get("campaign_rules", {}).get("reference_style_strictness"),
                "campaign_brief_raw": report.get("campaign_brief_raw", ""),
                "campaign_brief_structured": report.get("campaign_brief_structured", ""),
                "brief_optimizer_engine": report.get("brief_optimizer_engine", ""),
                "brief_optimizer_llm_used": report.get("brief_optimizer_llm_used", False),
                "brief_optimizer_llm_provider": report.get("brief_optimizer_llm_provider", ""),
                "brief_optimizer_fallback_used": report.get("brief_optimizer_fallback_used", False),
                "brief_optimizer_error": report.get("brief_optimizer_error", ""),
                "brief_optimization_notes": report.get("brief_optimization_notes", ""),
                "brief_evaluation_mode": report.get("brief_evaluation_mode", ""),
                "brief_optimization_quality_score": report.get("brief_optimization_quality_score", 100),
                "brief_optimization_warnings": "; ".join(report.get("brief_optimization_warnings", [])) if isinstance(report.get("brief_optimization_warnings"), list) else str(report.get("brief_optimization_warnings", "")),
                "optimized_brief_used_for_scoring": report.get("optimized_brief_used_for_scoring", False),
                "summary": result.get("summary"),
            }
        )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    pd.DataFrame(rows).to_excel(output_path, index=False)
    return output_path


def _apply_ocr_brand_evidence_consistency(candidate_result: Dict[str, Any], brand_candidates: List[str], is_dopamine: bool) -> None:
    # Get values from candidate_result
    brand_mention_detected = candidate_result.get("brand_mention_detected", False)
    brand_match_type = candidate_result.get("brand_match_type", "")
    reasons = candidate_result.get("decision_reasons", [])
    top_terms = candidate_result.get("top_ocr_campaign_terms", [])
    onscreen = candidate_result.get("onscreen_texts", []) or []
    raw_onscreen = candidate_result.get("raw_onscreen_texts", []) or []
    alignment_expl = candidate_result.get("content_alignment_explanation", "") or ""
    logo_detected = candidate_result.get("logo_or_brand_text_detected", False)
    mention_sources = candidate_result.get("mention_sources", []) or []
    logo_sources = candidate_result.get("logo_or_brand_text_sources", []) or []
    confidence = candidate_result.get("brand_match_confidence", 0) or 0

    dopamine_variants = ["دوبامين", "الدوبامين", "دوبامن", "دوبمين", "دوبامبن", "دوباماين", "دوجامين", "دوبسامين", "dopeamine", "dopamine", "Dopeamine", "Dopamine", "dopeamine_sa", "dopamine_sa"]
    dop_norm = [_normalize_for_comparison(v) for v in dopamine_variants]

    is_bmore = any(c.lower() == "bmore" for c in brand_candidates) or (candidate_result.get("matched_brand") and "bmore" in candidate_result.get("matched_brand").lower())
    bmore_variants = ["بي مور", "بي_مور", "بيمور", "بلومور", "bloomore", "bloomore_shop", "bloomoreshop", "خطوتي_مع_بي_مور", "bmore", "BMORE"]
    bmore_norm = [_normalize_for_comparison(v) for v in bmore_variants]

    # Trigger cond 1: brand_mention_detected=true with brand_match_type in ["ocr_arabic", "ocr_fuzzy"]
    cond1 = brand_mention_detected and brand_match_type in ["ocr_arabic", "ocr_fuzzy"]

    # Trigger cond 2: decision_reasons includes BRAND_ARABIC_OCR_DETECTED or other Arabic OCR positive codes
    arabic_ocr_positive_codes = {"BRAND_ARABIC_OCR_DETECTED", "LOGO_OR_BRAND_TEXT_DETECTED_ARABIC", "PRODUCT_SIGNAGE_BRAND_VISIBLE"}
    cond2 = False
    if isinstance(reasons, list):
        for r in reasons:
            if isinstance(r, dict) and r.get("code") in arabic_ocr_positive_codes:
                cond2 = True
                break
    elif isinstance(reasons, str):
        if any(c in reasons for c in arabic_ocr_positive_codes):
            cond2 = True

    # Trigger cond 3: top_ocr_campaign_terms contains brand terms
    cond3 = False
    if is_dopamine and isinstance(top_terms, list):
        for term in top_terms:
            if _normalize_for_comparison(term) in dop_norm:
                cond3 = True
                break
    elif is_bmore and isinstance(top_terms, list):
        for term in top_terms:
            if _normalize_for_comparison(term) in bmore_norm:
                cond3 = True
                break

    # Trigger cond 4: onscreen_texts/raw_onscreen_texts contains brand terms
    cond4 = False
    if is_dopamine:
        for text in list(onscreen) + list(raw_onscreen):
            text_norm = _normalize_for_comparison(text)
            for dop_v in dopamine_variants:
                dop_v_norm = _normalize_for_comparison(dop_v)
                if dop_v_norm and dop_v_norm in text_norm:
                    cond4 = True
                    break
            if cond4:
                break
    elif is_bmore:
        for text in list(onscreen) + list(raw_onscreen):
            text_norm = _normalize_for_comparison(text)
            for bmore_v in bmore_variants:
                bmore_v_norm = _normalize_for_comparison(bmore_v)
                if bmore_v_norm and bmore_v_norm in text_norm:
                    cond4 = True
                    break
            if cond4:
                break

    # Trigger cond 5: content_alignment_explanation says brand mention is covered (only helper, cannot trigger ALONE)
    # Check if "covers the brand mention" or "'دوبامين'" in alignment_expl
    cond5 = False
    if "covers the brand mention" in alignment_expl or "دوبامين" in alignment_expl:
        # Check if supported by OCR / top_ocr_campaign_terms / matched aliases / confidence / logo_detected
        has_support = (
            logo_detected
            or bool(top_terms)
            or "ocr" in mention_sources
            or "ocr" in logo_sources
            or confidence > 0
        )
        if has_support:
            cond5 = True

    # Check if any trigger is active
    is_triggered = cond1 or cond2 or cond3 or cond4 or cond5

    # If triggered, enforce fields consistency
    if is_triggered:
        candidate_result["brand_mention_detected"] = True
        
        canonical_brand = "دوبامين" if is_dopamine else ("BMORE" if is_bmore else (brand_candidates[0] if brand_candidates else (candidate_result.get("matched_brand") or "BMORE")))
        candidate_result["matched_brand"] = canonical_brand

        # Ensure matched_brands includes canonical brand
        matched_brands = candidate_result.get("matched_brands", [])
        if not isinstance(matched_brands, list):
            matched_brands = []

        # Find or add/update the entry
        matched_term = "دوبامين" if is_dopamine else ("BMORE" if is_bmore else "brand")
        # Find which term matched (if any in top_terms or onscreen_texts)
        all_found = list(top_terms) + list(onscreen) + list(raw_onscreen)
        if is_dopamine:
            for txt in all_found:
                txt_norm = _normalize_for_comparison(txt)
                for dop_v in dopamine_variants:
                    if _normalize_for_comparison(dop_v) == txt_norm:
                        matched_term = dop_v
                        break
        elif is_bmore:
            for txt in all_found:
                txt_norm = _normalize_for_comparison(txt)
                for bmore_v in bmore_variants:
                    if _normalize_for_comparison(bmore_v) == txt_norm:
                        matched_term = bmore_v
                        break
        else:
            for txt in all_found:
                for cand in brand_candidates:
                    if _normalize_for_comparison(cand) == _normalize_for_comparison(txt):
                        matched_term = cand
                        break

        # Calculate boost target
        is_ar_ocr = any('\u0600' <= char <= '\u06FF' for char in matched_term)
        
        # Determine confidence score based on the evidence we found
        boost_target = 80  # Default fallback Latin fuzzy
        if is_ar_ocr:
            if is_dopamine:
                if matched_term in ["دوبامين", "الدوبامين"]:
                    boost_target = 100
                else:
                    boost_target = 95
            else:
                if brand_candidates and matched_term == brand_candidates[0]:
                    boost_target = 100
                else:
                    boost_target = 95
        else:
            if brand_match_type == "ocr_fuzzy" or confidence >= 75:
                boost_target = 80
            else:
                boost_target = 75

        # Safeguard: if there's an existing confidence, take max
        final_conf = max(confidence, boost_target)
        candidate_result["brand_match_confidence"] = final_conf

        method = "ocr_arabic" if is_ar_ocr else "ocr_fuzzy"
        candidate_result["brand_match_type"] = method

        # Find if canonical entry already exists
        found_entry = False
        for entry in matched_brands:
            if isinstance(entry, dict) and entry.get("brand") == canonical_brand:
                found_entry = True
                entry["sources"] = ["ocr"]
                entry["confidence"] = final_conf
                if matched_term not in entry.get("aliases", []):
                    entry["aliases"] = [matched_term]
                entry["method"] = method
                break

        if not found_entry:
            matched_brands.append({
                "brand": canonical_brand,
                "sources": ["ocr"],
                "confidence": final_conf,
                "aliases": [matched_term],
                "method": method
            })
        candidate_result["matched_brands"] = matched_brands

        # Enforce mention_sources includes "ocr"
        if not isinstance(mention_sources, list):
            mention_sources = list(mention_sources)
        if "ocr" not in mention_sources:
            mention_sources.append("ocr")
        candidate_result["mention_sources"] = mention_sources

        # Enforce logo_or_brand_text_detected = True
        candidate_result["logo_or_brand_text_detected"] = True

        # Enforce logo_or_brand_text_sources includes "ocr"
        if not isinstance(logo_sources, list):
            logo_sources = list(logo_sources)
        if "ocr" not in logo_sources:
            logo_sources.append("ocr")
        candidate_result["logo_or_brand_text_sources"] = logo_sources

        # Enforce boost on visibility scores
        vis_score = candidate_result.get("product_or_logo_visibility_score", 0) or 0
        if vis_score < final_conf:
            candidate_result["product_or_logo_visibility_score"] = final_conf

        pres_score = candidate_result.get("brand_visual_presence_score", 0) or 0
        if pres_score < final_conf:
            candidate_result["brand_visual_presence_score"] = final_conf

        sim_score = candidate_result.get("reference_product_logo_similarity_score", 0) or 0
        if sim_score < final_conf:
            candidate_result["reference_product_logo_similarity_score"] = final_conf

        # Enforce matched_brand_aliases
        aliases = candidate_result.get("matched_brand_aliases", [])
        if not isinstance(aliases, list):
            aliases = []
        if matched_term not in aliases:
            aliases.append(matched_term)
        candidate_result["matched_brand_aliases"] = aliases

        # Product logo explanation
        explanation = candidate_result.get("product_logo_explanation", "") or ""
        if "Arabic OCR brand detection" not in explanation and is_ar_ocr:
            if explanation:
                explanation = f"Arabic OCR brand detection works. {explanation}"
            else:
                explanation = "Arabic OCR brand detection works."
            candidate_result["product_logo_explanation"] = explanation

    # --- Fix 3: Product Keywords Backfill ---
    p_kws = candidate_result.get("product_keywords_detected", [])
    if not p_kws:
        top_terms = candidate_result.get("top_ocr_campaign_terms", [])
        if top_terms:
            candidate_result["product_keywords_detected"] = list(top_terms)

    # --- Fix 4: Decision Reason Consistency ---
    if candidate_result.get("logo_or_brand_text_detected"):
        reasons = candidate_result.get("decision_reasons", [])
        if isinstance(reasons, list):
            # Suppress brand_missing
            reasons = [r for r in reasons if isinstance(r, dict) and r.get("code") != "brand_missing"]

            # Add brand_detected
            if not any(isinstance(r, dict) and r.get("code") == "brand_detected" for r in reasons):
                reasons.insert(0, {
                    "type": "positive",
                    "code": "brand_detected",
                    "label": "Brand detected"
                })

            # Add PRODUCT_SIGNAGE_BRAND_VISIBLE
            if not any(isinstance(r, dict) and r.get("code") == "PRODUCT_SIGNAGE_BRAND_VISIBLE" for r in reasons):
                reasons.append({
                    "type": "positive",
                    "code": "PRODUCT_SIGNAGE_BRAND_VISIBLE",
                    "label": "Product or signage brand visible"
                })

            # Check if it is Arabic OCR
            is_ar = False
            if candidate_result.get("brand_match_type") == "ocr_arabic":
                is_ar = True
            elif any('\u0600' <= char <= '\u06FF' for char in candidate_result.get("matched_brand", "")):
                is_ar = True
            else:
                top_terms = candidate_result.get("top_ocr_campaign_terms", [])
                if any(any('\u0600' <= char <= '\u06FF' for char in t) for t in top_terms):
                    is_ar = True

            if is_ar:
                if not any(isinstance(r, dict) and r.get("code") == "LOGO_OR_BRAND_TEXT_DETECTED_ARABIC" for r in reasons):
                    reasons.append({
                        "type": "positive",
                        "code": "LOGO_OR_BRAND_TEXT_DETECTED_ARABIC",
                        "label": "Logo or brand text detected in Arabic"
                    })
                if not any(isinstance(r, dict) and r.get("code") == "BRAND_ARABIC_OCR_DETECTED" for r in reasons):
                    reasons.append({
                        "type": "positive",
                        "code": "BRAND_ARABIC_OCR_DETECTED",
                        "label": "Brand detected in Arabic via OCR"
                    })
            candidate_result["decision_reasons"] = reasons


def analyze_campaign_candidate_videos(
    candidate_video_paths: Sequence[str],
    campaign_brief: str,
    reference_video_path: Optional[str] = None,
    reference_transcript: Optional[str] = None,
    candidate_transcripts: Optional[Any] = None,
    output_json_path: Optional[str] = None,
    output_excel_path: Optional[str] = None,
    brand_aliases: Optional[Dict[str, List[str]]] = None,
    campaign_brief_raw: Optional[str] = None,
    optimize_brief_flag: bool = True,
    brief_evaluation_mode: Optional[str] = "raw_with_optimized_metadata",
    campaign_brief_raw_hash: Optional[str] = None,
    optimized_brief_source_hash: Optional[str] = None,
    brand_logo_reference_image: Optional[str] = None,
    candidate_metadata_list: Optional[List[Dict[str, Any]]] = None,
    max_ocr_frames: Optional[int] = None,
    skip_whisper: bool = False,
    skip_visual_similarity: bool = False,
    force_visual_similarity: bool = False,
) -> Dict[str, Any]:
    if candidate_metadata_list is None:
        # For manual uploads/local tests where metadata is not provided, populate dummy metadata 
        # only if a post_id is present in the filename so they can bypass the strict campaign gate.
        candidate_metadata_list = []
        for path in candidate_video_paths:
            candidate_name = os.path.basename(path)
            post_id = None
            m_id = re.search(r'post_(\d+)', candidate_name)
            if m_id:
                post_id = int(m_id.group(1))
                candidate_metadata_list.append({
                    "platform_post_id": post_id,
                    "campaign_id": 999999,
                    "influencer_id": 999999,
                    "caption": "",
                    "raw_post": {}
                })

    brief_text = _read_text_value(campaign_brief)

    # Map input flags to the evaluation mode:
    mode = brief_evaluation_mode
    if mode is None:
        mode = "raw_with_optimized_metadata"

    if mode not in ("raw_with_optimized_metadata", "optimized", "raw_only"):
        mode = "raw_with_optimized_metadata"

    # --- Smart brief optimization variables mapping ---
    brief_optimizer_engine = "rule_based"
    brief_optimizer_llm_used = False
    brief_optimizer_llm_provider = ""
    brief_optimizer_fallback_used = False
    brief_optimizer_error = ""
    brief_optimization_notes = "Optimization disabled."
    structured_json = {}
    brief_optimization_quality_score = 100
    brief_optimization_warnings = []
    brief_metadata_source = "raw_only" if mode == "raw_only" else "optimized_brief"

    hash_mismatch = False
    if mode != "raw_only" and campaign_brief_raw is not None and (campaign_brief_raw_hash or optimized_brief_source_hash):
        raw_hash = (campaign_brief_raw_hash or "").strip()
        opt_hash = (optimized_brief_source_hash or "").strip()
        if raw_hash != opt_hash:
            hash_mismatch = True
            brief_optimization_warnings.append("Optimized brief ignored because it was generated from a different raw brief.")

    if hash_mismatch:
        campaign_brief = campaign_brief_raw
        campaign_brief_raw = None
        mode = "raw_with_optimized_metadata"

    if mode == "raw_only":
        raw_text = brief_text
        structured_text = brief_text
    else:
        if campaign_brief_raw is not None:
            raw_text = _read_text_value(campaign_brief_raw)
            structured_text = brief_text
            try:
                structured_json = _parse_structured_brief_to_json(structured_text)
            except Exception:
                structured_json = {}
            brief_optimization_notes = "Used edited/structured brief provided by the user."
            brief_optimizer_engine = os.environ.get("SMART_BRIEF_OPTIMIZER_ENGINE", "rule_based")
            if os.environ.get("SMART_BRIEF_USE_LLM", "").lower() == "true" and os.environ.get("GEMINI_API_KEY"):
                brief_optimizer_llm_used = True
                brief_optimizer_llm_provider = "gemini"
        else:
            raw_text = brief_text
            opt_res = optimize_brief(raw_text, reference_video_path)
            structured_text = opt_res["campaign_brief_structured"]
            structured_json = opt_res["campaign_brief_structured_json"]
            brief_optimization_notes = opt_res["brief_optimization_notes"]
            
            brief_optimizer_engine = opt_res["brief_optimizer_engine"]
            brief_optimizer_llm_used = opt_res["brief_optimizer_llm_used"]
            brief_optimizer_llm_provider = opt_res["brief_optimizer_llm_provider"]
            brief_optimizer_fallback_used = opt_res["brief_optimizer_fallback_used"]
            brief_optimizer_error = opt_res["brief_optimizer_error"]

        # Quality Gate Checks
        raw_cta_required = _brief_requires_cta(raw_text)
        campaign_rules = structured_json.get("campaign_rules", {})
        struct_cta_required_str = campaign_rules.get("cta_required", "no")
        struct_cta_required = (struct_cta_required_str == "yes")
        
        if raw_cta_required != struct_cta_required:
            brief_optimization_quality_score -= 30
            brief_optimization_warnings.append("Contradictory CTA rules resolved.")
            
        brand = structured_json.get("brand", "").strip()
        raw_aliases = structured_json.get("brand_aliases", [])
        if brand and not any(alias.lower() == brand.lower() for alias in raw_aliases):
            brief_optimization_quality_score -= 20
            brief_optimization_warnings.append("Brand alias extraction does not contain canonical brand.")
            
        raw_cta = ""
        cta_match = re.search(r'(?i)(?:cta|call to action|رابط البايو|كود الخصم)\s*[:|-]\s*([^\n]+)', raw_text)
        if cta_match:
            raw_cta = cta_match.group(1).strip()
        struct_cta = structured_json.get("cta", "").strip()
        
        if bool(raw_cta) != bool(struct_cta) or (raw_cta and struct_cta and raw_cta.lower() not in struct_cta.lower() and struct_cta.lower() not in raw_cta.lower()):
            brief_optimization_quality_score -= 15
            brief_optimization_warnings.append("CTA text mismatches raw brief.")
            
        raw_req_pts = _extract_required_points(raw_text)
        opt_req_pts = structured_json.get("required_talking_points", [])
        
        n_raw = len(raw_req_pts)
        n_opt = len(opt_req_pts)
        if n_raw > 0:
            if abs(n_raw - n_opt) / n_raw > 0.5:
                brief_optimization_quality_score -= 25
                brief_optimization_warnings.append("Required talking points length changed by more than 50%.")
        elif n_opt > 0:
            brief_optimization_quality_score -= 25
            brief_optimization_warnings.append("Required talking points length changed by more than 50%.")
            
        if brief_optimizer_fallback_used:
            brief_optimization_quality_score -= 40
            brief_optimization_warnings.append("Gemini JSON parse failed, fell back to rule-based.")

        # Dry-run rule-based extraction to infer raw brand and details
        raw_fallback_res = optimize_brief_rule_based(raw_text, reference_video_path)
        raw_fallback_res = _post_process_brief_results(raw_fallback_res, raw_text)
        raw_inferred_brand = raw_fallback_res.get("campaign_brief_structured_json", {}).get("brand", "").strip()

        # Fix 2: Detect raw vs optimized brand mismatch
        if brand and raw_inferred_brand:
            raw_brand_norm = _normalize_for_comparison(raw_inferred_brand)
            opt_brand_norm = _normalize_for_comparison(brand)
            if raw_brand_norm != opt_brand_norm:
                brief_optimization_quality_score -= 50
                brief_optimization_warnings.append("Optimized brief brand does not match raw brief inferred brand.")

        # Fix 3: Detect stale edited optimized brief
        is_stale_brief = False
        if brand and raw_inferred_brand:
            raw_brand_norm = _normalize_for_comparison(raw_inferred_brand)
            opt_brand_norm = _normalize_for_comparison(brand)
            if raw_brand_norm != opt_brand_norm:
                opt_aliases = structured_json.get("brand_aliases", [])
                raw_contains_opt_brand = _contains_phrase(raw_text, brand) or any(_contains_phrase(raw_text, alias) for alias in opt_aliases)
                if not raw_contains_opt_brand:
                    stale_elements = []
                    for alias in opt_aliases:
                        if alias.strip() and not _contains_phrase(raw_text, alias):
                            stale_elements.append(alias)
                    for tp in structured_json.get("required_talking_points", []) + structured_json.get("suggested_talking_points", []):
                        if tp.strip() and not _contains_phrase(raw_text, tp):
                            stale_elements.append(tp)
                    if stale_elements:
                        is_stale_brief = True
                        brief_optimization_quality_score = 0
                        brief_optimization_warnings.append("Stale optimized brief detected (brand or metadata contamination). Fallback to raw brief evaluation forced.")

        brief_optimization_quality_score = max(0, min(100, brief_optimization_quality_score))
        
        # SafeFallback Check
        if brief_optimization_quality_score < 70 or hash_mismatch:
            mode = "raw_with_optimized_metadata"
            brief_optimizer_fallback_used = True
            
            # Discard all metadata and re-run rule-based metadata extraction from raw brief
            fallback_res = optimize_brief_rule_based(raw_text, reference_video_path)
            fallback_res = _post_process_brief_results(fallback_res, raw_text)
            
            structured_json = fallback_res["campaign_brief_structured_json"]
            structured_text = fallback_res["campaign_brief_structured"]
            
            brief_optimizer_error = (brief_optimizer_error + " | " if brief_optimizer_error else "") + "Fallback to raw brief evaluation forced due to low optimizer quality score (<70) or hash mismatch."
            brief_optimization_notes = (brief_optimization_notes + " " if brief_optimization_notes else "") + "Fallback to raw brief evaluation forced due to low quality score."
            brief_metadata_source = "raw_brief_reextracted_after_fallback"

    if mode == "optimized":
        brief_text = structured_text
    else:
        brief_text = raw_text

    optimized_brief_used_for_scoring = (mode == "optimized")

    # --- FIX 1: Parse brand aliases from brief and merge ---
    brief_parsed_aliases = _parse_brand_aliases_from_brief(brief_text)
    if structured_json and structured_json.get("brand"):
        brand_canonical = structured_json["brand"]
        aliases_list = structured_json.get("brand_aliases", [])
        if brief_parsed_aliases is None:
            brief_parsed_aliases = {}
        
        canonical_key = brand_canonical
        existing_aliases = []
        for k in brief_parsed_aliases.keys():
            if k.lower() == brand_canonical.lower():
                canonical_key = k
                existing_aliases = brief_parsed_aliases[k]
                break
        
        for a in aliases_list:
            if a not in existing_aliases:
                existing_aliases.append(a)
        brief_parsed_aliases[canonical_key] = existing_aliases

    if brief_parsed_aliases:
        if brand_aliases is None:
            brand_aliases = {}
        else:
            brand_aliases = dict(brand_aliases)  # shallow copy to avoid mutating caller's dict
        for canonical, aliases in brief_parsed_aliases.items():
            existing = brand_aliases.get(canonical, [])
            merged = list(existing)
            for alias in aliases:
                if alias not in merged:
                    merged.append(alias)
            brand_aliases[canonical] = merged

    # --- FIX 5: Detect reference-driven campaign mode ---
    reference_driven_campaign = _is_reference_driven_campaign(brief_text, brand_aliases, reference_video_path)
    if mode != "raw_only" and structured_json:
        struct_rules = structured_json.get("campaign_rules", {})
        if struct_rules.get("reference_driven_campaign") == "yes":
            reference_driven_campaign = True
    # Determine if visual similarity should be skipped
    actual_skip_visual_similarity = skip_visual_similarity
    if not reference_video_path and not force_visual_similarity:
        actual_skip_visual_similarity = True
        print("CAMPAIGN_VISUAL_SIMILARITY_SKIPPED reason=no_reference_video")

    reference_transcript_text = _read_text_value(reference_transcript)
    reference_profile = None
    if not actual_skip_visual_similarity and reference_video_path:
        reference_profile = _video_profile(reference_video_path)

    # Detect duplicate reference video candidates
    import hashlib
    def _file_hash(path: str) -> str:
        if not os.path.isfile(path):
            return ""
        hasher = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            return ""

    ref_norm_path = os.path.abspath(os.path.normpath(reference_video_path)) if reference_video_path else None
    ref_hash = _file_hash(reference_video_path) if reference_video_path else ""

    filtered_candidate_paths = []
    duplicate_warnings = []
    for cp in candidate_video_paths:
        if not os.path.isfile(cp):
            filtered_candidate_paths.append(cp)
            continue
        cp_abs = os.path.abspath(os.path.normpath(cp))
        is_dup = False
        if ref_norm_path and cp_abs == ref_norm_path:
            is_dup = True
        if not is_dup and ref_hash:
            cp_hash = _file_hash(cp)
            if cp_hash == ref_hash:
                is_dup = True
        if is_dup:
            duplicate_warnings.append(
                f"Excluded candidate video {os.path.basename(cp)} because it is a duplicate of the reference video."
            )
        else:
            filtered_candidate_paths.append(cp)

    report: Dict[str, Any] = {
        "campaign_brief": campaign_brief,
        "reference_video": reference_video_path or "",
        "reference_transcript": reference_transcript or "",
        "total_candidates": len(candidate_video_paths),
        "best_candidate_overall": "",
        "candidates_ranked_by_final_score": [],
        "candidates_requiring_review": [],
        "rejected_candidates": [],
        "reference_video_summary": {},
        "reference_transcript_summary": {},
        "results": [],
        "warnings": duplicate_warnings,
        "campaign_rules": structured_json.get("campaign_rules", {}) if mode != "raw_only" else _extract_campaign_rules(raw_text, reference_video_path),
        "reference_driven_campaign": reference_driven_campaign,
        "brand_aliases_parsed": brief_parsed_aliases,
        "brand_aliases_used": brand_aliases or {},
        "campaign_brief_raw": raw_text,
        "campaign_brief_structured": structured_text,
        "campaign_brief_structured_json": structured_json,
        "brief_optimizer_engine": brief_optimizer_engine,
        "brief_optimizer_llm_used": brief_optimizer_llm_used,
        "brief_optimizer_llm_provider": brief_optimizer_llm_provider,
        "brief_optimizer_fallback_used": brief_optimizer_fallback_used,
        "brief_optimizer_error": brief_optimizer_error,
        "brief_optimization_notes": brief_optimization_notes,
        "brief_evaluation_mode": mode,
        "brief_optimization_quality_score": brief_optimization_quality_score,
        "brief_optimization_warnings": brief_optimization_warnings,
        "optimized_brief_used_for_scoring": optimized_brief_used_for_scoring,
        "visual_requirements": [p for p in (structured_json.get("visual_requirements", []) if mode != "raw_only" else [p for p in _extract_required_points(raw_text) if _is_visual_requirement(p)]) if not _is_section_header(p)],
        "forbidden_claims": structured_json.get("forbidden_points", []) if mode != "raw_only" else _extract_forbidden_claims(raw_text),
        "optimized_brief_text": structured_text if mode != "raw_only" else "",
        "brief_metadata_source": brief_metadata_source,
    }

    # Pre-compile allowed tokens for campaign
    allowed_tokens = _get_allowed_tokens_for_campaign(brief_text, reference_transcript_text, brand_aliases)
    brand_candidates = _extract_brand_candidates(brief_text, brand_aliases)

    # Detect if campaign is reference-driven place/experience and contains visual requirements
    campaign_type_str = (structured_json.get("campaign_type", "") or "").lower()
    visual_keywords = ["place", "experience", "cafe", "branch", "restaurant", "visit", "مقهى", "مطعم", "زيارة", "تغطية", "تجربة"]
    is_exp_type = any(kw in campaign_type_str for kw in visual_keywords) or any(kw in brief_text.lower() for kw in visual_keywords)
    
    if mode != "raw_only":
        vis_req_pts = structured_json.get("visual_requirements", [])
        req_text_pts = structured_json.get("required_talking_points_text", [])
        req_pts = req_text_pts + vis_req_pts
        if not req_pts:
            req_pts = _extract_required_points(brief_text)
            req_text_pts = [p for p in req_pts if not _is_visual_requirement(p)]
            vis_req_pts = [p for p in req_pts if _is_visual_requirement(p)]
    else:
        req_pts = _extract_required_points(brief_text)
        req_text_pts = [p for p in req_pts if not _is_visual_requirement(p)]
        vis_req_pts = [p for p in req_pts if _is_visual_requirement(p)]
        
    is_visual_campaign = (
        reference_driven_campaign
        and is_exp_type
        and len(vis_req_pts) > 0
    )

    # Pre-extract required mentions for OCR early exit check
    req_mentions_for_ocr, _ = _extract_brief_mentions_and_hashtags(brief_text)
    brief_text_lower = brief_text.lower()
    if "uplift" in brief_text_lower or "solitaire" in brief_text_lower:
        for m in ["@solitaire.ksa", "@uplift_ksa", "@uplift.resturant"]:
            if m not in req_mentions_for_ocr:
                req_mentions_for_ocr.append(m)

    import time
    for index, candidate_path in enumerate(filtered_candidate_paths):
        candidate_path = os.path.normpath(candidate_path)
        candidate_name = os.path.basename(candidate_path)
        
        # Extract post_id from filename pattern post_(\d+)
        post_id = None
        m_id = re.search(r'post_(\d+)', candidate_name)
        if m_id:
            post_id = int(m_id.group(1))

        # Find matching metadata from candidate_metadata_list
        caption = ""
        cand_meta = None
        raw_post = None
        if candidate_metadata_list:
            for item in candidate_metadata_list:
                if isinstance(item, dict):
                    item_post_id = item.get("platform_post_id") or item.get("id") or item.get("post_id")
                    if item_post_id is not None and str(item_post_id) == str(post_id):
                        cand_meta = item
                        raw_post = item.get("raw_post") or item
                        caption = (raw_post.get("caption") or raw_post.get("text") or 
                                   raw_post.get("description") or item.get("caption") or "")
                        break
            
            # If no post_id match found, check if this is a manual upload / test run (campaign_id = 999999)
            # If so, fallback to index-based mapping to allow local evaluation.
            if cand_meta is None:
                is_manual_upload = False
                for item in candidate_metadata_list:
                    if isinstance(item, dict) and item.get("campaign_id") == 999999:
                        is_manual_upload = True
                        break
                if is_manual_upload and index < len(candidate_metadata_list):
                    item = candidate_metadata_list[index]
                    if isinstance(item, dict):
                        cand_meta = item
                        raw_post = item.get("raw_post") or item
                        caption = (raw_post.get("caption") or raw_post.get("text") or 
                                   raw_post.get("description") or item.get("caption") or "")

        # Print campaign metadata diagnostic logs
        found_bool = cand_meta is not None
        found_str = "true" if found_bool else "false"
        cand_keys = list(cand_meta.keys()) if found_bool else []
        rp_keys = list(raw_post.keys()) if (raw_post is not None) else []
        caption_preview = caption[:300].replace('\n', ' ').replace('\r', '') if caption else ""

        print(f"CAMPAIGN_METADATA_LOOKUP candidate={candidate_name} post_id={post_id} found={found_str}")
        print(f"CAMPAIGN_METADATA_KEYS candidate={candidate_name} keys={cand_keys}")
        print(f"CAMPAIGN_RAW_POST_KEYS candidate={candidate_name} keys={rp_keys}")
        print(f"CAMPAIGN_CAPTION_TEXT candidate={candidate_name} caption_preview={caption_preview}")

        # ──────────────────────────────────────────────────────────────────────
        # Pre-validation gate: skip expensive processing for unmapped videos
        # ──────────────────────────────────────────────────────────────────────
        if cand_meta is None:
            if post_id is None:
                # Case 1: No metadata AND no extractable post_id
                gate_status = "NOT_MAPPED_TO_CAMPAIGN"
                gate_decision = "SKIPPED"
                gate_reason = (
                    "Unable to verify campaign ownership: no metadata found "
                    "and no post_id extractable from filename."
                )
            else:
                # Case 2: Post ID found but no matching metadata
                gate_status = "UNKNOWN_CAMPAIGN_ASSET"
                gate_decision = "MANUAL_REVIEW"
                gate_reason = (
                    f"Post ID {post_id} extracted from filename but no matching "
                    f"metadata found in candidate_metadata_list."
                )

            print(f"CAMPAIGN_GATE_SKIP candidate={candidate_name} status={gate_status} reason={gate_reason}")

            report["results"].append({
                "candidate_video": candidate_path,
                "rank": 0,
                "final_score": 0,
                "decision": gate_decision,
                "decision_reasons": [{"label": gate_reason, "type": "negative"}],
                "decision_confidence": 0,
                "confidence": 0,
                "status": gate_status,
                "skip_reason": gate_reason,
                "campaign_membership_score": 0,
                "membership": "OUT_OF_CAMPAIGN",
                "membership_explanation": f"Membership score 0/100 → OUT_OF_CAMPAIGN. {gate_status}: {gate_reason}",
                "campaign_mention_detected": False,
                "campaign_mention_score": 0,
                "matched_campaign_mentions": [],
                "matched_campaign_hashtags": [],
                "mention_match_sources": [],
                "brand_mention_detected": False,
                "logo_or_brand_text_detected": False,
                "cta_detected": False,
                "offer_or_code_detected": False,
                "brief_alignment_score": 0,
                "reference_similarity_score": 0,
                "visual_style_match": 0,
                "pacing_match": 0,
                "composition_match": 0,
                "face_presence_match": 0,
                "reference_similarity_notes": f"{gate_status}: processing skipped.",
                "reference_similarity_available": False,
                "metadata_lookup_found": False,
                "metadata_lookup_post_id": post_id,
                "metadata_keys": [],
                "raw_post_keys": [],
                "caption_preview": "",
                "product_or_logo_visibility_score": 0,
                "onscreen_text_score": 0,
                "onscreen_texts": [],
                "raw_onscreen_texts": [],
                "transcript_status": "skipped",
                "transcript_text": "",
                "transcript_text_raw": "",
                "ocr_status": "skipped",
                "summary": f"{gate_status}: {gate_reason}",
                "recommendations": [gate_reason],
                # Defensive UI fields
                "filename": candidate_name,
                "score": 0,
                "decision_reason": gate_reason,
                "positive_reasons": [],
                "negative_reasons": [gate_reason],
                "talking_points_covered": [],
                "talking_points_missing": [],
                "forbidden_claims_detected": [],
                "campaign_keywords_detected": [],
                "required_points_covered": [],
                "missing_required_points": [],
                "off_brief_notes": [],
                "calibration_adjustments": {"reason": f"{gate_status}: processing skipped."},
                # All remaining contract fields for API tests
                "top_ocr_campaign_terms": [],
                "campaign_talking_points": [],
                "talking_point_coverage": [],
                "semantic_alignment_available": False,
                "semantic_alignment_score": 0,
                "brief_alignment_explanation": f"{gate_status}: processing skipped.",
                "face_status": "skipped",
                "face_is_required": False,
                "face_weight_used": 0.0,
                "face_evaluation_note": f"{gate_status}: processing skipped.",
                "brand_visual_presence_score": 0,
                "product_keywords_detected": [],
                "logo_or_brand_text_sources": [],
                "product_logo_explanation": f"{gate_status}: processing skipped.",
                "reference_content_similarity_score": 0,
                "reference_visual_style_score": 0,
                "reference_product_logo_similarity_score": 0,
                "reference_similarity_explanation": f"{gate_status}: processing skipped.",
                "scoring_profile": "default",
                "score_weight_breakdown": {},
                "final_score_explanation": f"{gate_status}: processing skipped.",
                "content_alignment_explanation": f"{gate_status}: processing skipped.",
                "cta_is_required": False,
                "cta_weight_used": 0.0,
                "brand_logo_reference_image": "",
                "logo_visual_match_score": 0.0,
                "logo_visual_match_confidence": 0.0,
                "logo_visual_match_sources": [],
                "ocr_engine_used": "none",
                "ocr_languages_used": [],
                "arabic_ocr_enabled": False,
            })
            report["warnings"].append(
                f"Skipped candidate {candidate_name}: {gate_status} — {gate_reason}"
            )
            continue  # Skip to next candidate

        # Build stable cache key prefix from Platform identifiers if available
        cache_key_prefix = None
        if cand_meta:
            g_file_id = cand_meta.get("platform_file_id") or cand_meta.get("file_id")
            g_post_id = cand_meta.get("platform_post_id") or cand_meta.get("id") or cand_meta.get("post_id") or post_id
            g_media_url = cand_meta.get("media_url")
            
            parts = []
            if g_file_id and str(g_file_id) != "None":
                parts.append(f"file_{g_file_id}")
            if g_post_id and str(g_post_id) != "None":
                parts.append(f"post_{g_post_id}")
            if g_media_url and str(g_media_url) != "None":
                import hashlib
                url_hash = hashlib.md5(g_media_url.encode("utf-8")).hexdigest()
                parts.append(f"url_{url_hash}")
                
            if parts:
                cache_key_prefix = "platform_" + "_".join(parts)

        if not cache_key_prefix:
            import hashlib
            file_hash = hashlib.md5(candidate_name.encode("utf-8")).hexdigest()
            cache_key_prefix = f"local_file_{file_hash}"

        t_cand_start = time.time()
        
        t_wh_start = time.time()
        if skip_whisper:
            transcript = TranscriptResult(
                transcript_status="skipped",
                transcript_source="skipped_by_grand_quick_mode",
                transcript_text="",
                transcript_text_raw="",
                whisper_model_used="skipped",
                transcript_quality_notes="Whisper skipped by Platform quick mode.",
            )
        else:
            transcript = transcribe_video(candidate_path, _candidate_transcript_for(candidate_path, candidate_transcripts, index))
        t_wh_duration = time.time() - t_wh_start
        print(f"CAMPAIGN_TIMING candidate={candidate_name} step=whisper seconds={t_wh_duration:.2f}")
        
        t_ocr_start = time.time()
        ocr = run_ocr(
            candidate_path,
            max_frames=max_ocr_frames if max_ocr_frames is not None else 10,
            required_mentions=req_mentions_for_ocr,
            brand_aliases=brand_aliases,
            cache_key_prefix=cache_key_prefix,
        )
        
        # Preserve raw OCR texts
        raw_ocr = list(ocr.onscreen_texts)
        
        # Clean OCR text using extracted brand_candidates, aliases, and pre-compiled campaign allowed tokens
        ocr.onscreen_texts = clean_ocr_texts(ocr.onscreen_texts, brand_candidates, brand_aliases, allowed_tokens)
        t_ocr_duration = time.time() - t_ocr_start
        print(f"CAMPAIGN_TIMING candidate={candidate_name} step=ocr seconds={t_ocr_duration:.2f}")
        
        t_face_sim_start = time.time()
        face = _face_presence(candidate_path)

        if actual_skip_visual_similarity:
            reference_similarity = {
                "reference_similarity_score": 0,
                "visual_style_match": 0,
                "pacing_match": 0,
                "composition_match": 0,
                "face_presence_match": face["face_presence_score"],
                "notes": "Skipped by Platform quick mode." if skip_visual_similarity else "No reference video was provided.",
            }
        elif reference_profile is not None:
            reference_similarity = _profile_similarity(_video_profile(candidate_path), reference_profile)
            reference_similarity["face_presence_match"] = face["face_presence_score"]
        else:
            reference_similarity = {
                "reference_similarity_score": 0,
                "visual_style_match": 0,
                "pacing_match": 0,
                "composition_match": 0,
                "face_presence_match": face["face_presence_score"],
                "notes": "No reference video was provided.",
            }
        t_face_sim_duration = time.time() - t_face_sim_start
        print(f"CAMPAIGN_TIMING candidate={candidate_name} step=visual_similarity seconds={t_face_sim_duration:.2f}")

        # Determine face requirement from brief
        face_is_required = _check_face_is_required(brief_text)
        
        # face status
        if not face["has_face"] or face["face_presence_score"] == 0:
            face_status = "NO_FACE"
        elif face["face_presence_score"] < 20:
            face_status = "LOW_FACE_VISIBILITY"
        else:
            face_status = "FACE_PRESENT"
            
        # face evaluation note
        if not face_is_required:
            if face_status in ("NO_FACE", "LOW_FACE_VISIBILITY"):
                face_evaluation_note = "Candidate has low/no face visibility, but face was not required by the brief, so this was not treated as a hard failure."
            else:
                face_evaluation_note = "Face was detected but not required by this campaign."
        else:
            if face_status == "FACE_PRESENT":
                face_evaluation_note = "Face was detected and evaluated as required."
            else:
                face_evaluation_note = "Face was required by the brief but not detected in the video."

        # product keywords detected
        product_keywords_detected = []
        combined_lower = _normalize_text(f"{transcript.transcript_text} " + " ".join(ocr.onscreen_texts))
        product_terms = [
            "product", "package", "bottle", "logo", "brand", "gummy", "gummies", 
            "capsule", "capsules", "tablet", "tablets", "cream", "serum", "oil", 
            "shampoo", "tea", "matcha", "drink", "collagen", "vitamin", "vitamins",
            "منتج", "علبة", "علبه", "عبوة", "عبوه", "كرتون", "شعار", "براند", 
            "ماركة", "ماركه", "حلوى", "جميز", "حبوب", "كريم", "سيروم", "زيت", 
            "شامبو", "شاي", "ماتشا", "مشروب", "كولاجين", "فيتامين", "فيتامينات"
        ]
        for b in brand_candidates:
            product_terms.append(b.lower())
        if brand_aliases:
            for val in brand_aliases.values():
                for v in val:
                    product_terms.append(v.lower())
                    
        for term in sorted(set(product_terms), key=len, reverse=True):
            term_norm = _normalize_text(term)
            if not term_norm:
                continue
            pattern = r'(?:^|(?<=\s))' + re.escape(term_norm) + r'(?=$|(?=\s))'
            if re.search(pattern, combined_lower):
                product_keywords_detected.append(term)
        product_keywords_detected = list(dict.fromkeys(product_keywords_detected))

        # Check if the campaign is Dopamine under strict safeguard:
        is_dopamine = False
        dopamine_evidence_arabic = ["دوبامين", "الدوبامين", "دوبامن", "دوبمين", "دوبامبن", "دوباماين", "دوجامين", "دوبسامين"]
        dopamine_evidence_latin = ["dopeamine", "dopamine", "Dopeamine", "Dopamine", "@dopeamine_sa", "dopeamine_sa"]
        dopamine_all_evidence = dopamine_evidence_arabic + dopamine_evidence_latin
        
        canonical_brand_is_dopamine = False
        for cand in brand_candidates:
            if cand == "دوبامين":
                canonical_brand_is_dopamine = True
                
        aliases_contain_dopamine = False
        if brand_aliases:
            for k, v in brand_aliases.items():
                if "dopamine" in k.lower() or "dopeamine" in k.lower():
                    aliases_contain_dopamine = True
                for alias in v:
                    if "dopamine" in alias.lower() or "dopeamine" in alias.lower():
                        aliases_contain_dopamine = True
                        
        raw_brief_contains_dopamine = False
        if raw_text:
            if "dopeamine_sa" in raw_text.lower() or "دوبامين" in raw_text:
                raw_brief_contains_dopamine = True
                
        if canonical_brand_is_dopamine or aliases_contain_dopamine or raw_brief_contains_dopamine:
            is_dopamine = True
            
        # Check if the campaign is Bmore under strict safeguard:
        is_bmore = False
        bmore_evidence_arabic = ["بي مور", "بي_مور", "بيمور", "بلومور"]
        bmore_evidence_latin = ["bmore", "BMORE", "bloomore", "bloomore_shop", "bloomoreshop", "@bloomore_shop", "@bloomoreshop", "خطوتي_مع_بي_مور"]
        bmore_all_evidence = bmore_evidence_arabic + bmore_evidence_latin
        
        canonical_brand_is_bmore = False
        for cand in brand_candidates:
            if cand.lower() == "bmore":
                canonical_brand_is_bmore = True
                
        aliases_contain_bmore = False
        if brand_aliases:
            for k, v in brand_aliases.items():
                if "bmore" in k.lower() or "bloomore" in k.lower():
                    aliases_contain_bmore = True
                for alias in v:
                    if "bmore" in alias.lower() or "bloomore" in alias.lower() or "بي مور" in alias or "بي_مور" in alias or "بيمور" in alias:
                        aliases_contain_bmore = True
                        
        raw_brief_contains_bmore = False
        if raw_text:
            if "bmore" in raw_text.lower() or "بي مور" in raw_text or "بي_مور" in raw_text or "بيمور" in raw_text:
                raw_brief_contains_bmore = True
                
        if canonical_brand_is_bmore or aliases_contain_bmore or raw_brief_contains_bmore:
            is_bmore = True
            
        # Collect all brand names and aliases
        all_campaign_aliases = []
        for cand in brand_candidates:
            all_campaign_aliases.append(cand)
            if brand_aliases:
                for k, v in brand_aliases.items():
                    if k.lower() == cand.lower() or _normalize_for_comparison(k) == _normalize_for_comparison(cand):
                        all_campaign_aliases.extend(v)
                        
        if is_dopamine:
            all_campaign_aliases.extend(dopamine_all_evidence)
        if is_bmore:
            all_campaign_aliases.extend(bmore_all_evidence)
            
        all_campaign_aliases = list(set([a.strip() for a in all_campaign_aliases if a.strip()]))

        # logo_or_brand_text_detected
        logo_or_brand_text_detected = False
        logo_or_brand_text_sources = []
        combined_ocr = "\n".join(ocr.onscreen_texts or [])
        
        # Calculate brand presence score based on calibrated OCR confidence
        max_ocr_conf = 0
        is_arabic_ocr = False
        matched_text = ""
        for candidate in brand_candidates:
            aliases = None
            if brand_aliases:
                for k, v in brand_aliases.items():
                    if k.lower() == candidate.lower() or _normalize_for_comparison(k) == _normalize_for_comparison(candidate):
                        aliases = v
                        break
            ocr_match = _find_brand_in_text(combined_ocr, candidate, aliases)
            if ocr_match:
                is_ar = any('\u0600' <= char <= '\u06FF' for char in candidate)
                matched_alias_ar = ""
                if ocr_match.get("matched_brand_aliases"):
                    for ma in ocr_match["matched_brand_aliases"]:
                        if any('\u0600' <= char <= '\u06FF' for char in ma):
                            is_ar = True
                            matched_alias_ar = ma
                            break
                
                ocr_conf = ocr_match["confidence"]
                ocr_method = ocr_match["method"]
                if is_ar:
                    is_arabic_ocr = True
                    matched_text = matched_alias_ar if matched_alias_ar else candidate
                    if ocr_method in ("exact", "alias"):
                        ocr_conf = 100
                    elif ocr_method in ("substring", "substring_alias"):
                        ocr_conf = 95
                    elif ocr_method == "fuzzy":
                        ocr_conf = max(80, min(90, ocr_conf))
                else:
                    if ocr_method == "fuzzy":
                        ocr_conf = max(75, min(90, ocr_conf))
                    elif ocr_method in ("alias", "substring_alias"):
                        ocr_conf = 85
                    else:
                        ocr_conf = 90
                
                if ocr_conf >= 75:
                    logo_or_brand_text_detected = True
                    logo_or_brand_text_sources = ["ocr"]
                    if ocr_conf > max_ocr_conf:
                        max_ocr_conf = ocr_conf

        # Promote OCR product keywords/onscreen_texts to brand evidence (Fix 1 & 2)
        has_ocr_brand_evidence = False
        matched_evidence_token = None
        norm_aliases = [_normalize_for_comparison(a) for a in all_campaign_aliases]
        
        # Check product_keywords_detected
        for kw in product_keywords_detected:
            norm_kw = _normalize_for_comparison(kw)
            if norm_kw in norm_aliases:
                has_ocr_brand_evidence = True
                matched_evidence_token = kw
                break
                
        # Check onscreen_texts
        if not has_ocr_brand_evidence:
            all_ocr_lines = (ocr.onscreen_texts or []) + (raw_ocr or [])
            for line in all_ocr_lines:
                norm_line = _normalize_for_comparison(line)
                for alias in all_campaign_aliases:
                    norm_a = _normalize_for_comparison(alias)
                    if not norm_a:
                        continue
                    if norm_a in norm_line:
                        has_ocr_brand_evidence = True
                        matched_evidence_token = alias
                        break
                if has_ocr_brand_evidence:
                    break
                    
        if has_ocr_brand_evidence:
            logo_or_brand_text_detected = True
            if "ocr" not in logo_or_brand_text_sources:
                logo_or_brand_text_sources.append("ocr")
                
            is_matched_arabic = any('\u0600' <= char <= '\u06FF' for char in matched_evidence_token) if matched_evidence_token else False
            
            # Visibility boost level (Fix 3)
            boost_val = 80
            if is_matched_arabic:
                is_arabic_ocr = True
                matched_text = matched_evidence_token
                if matched_evidence_token in ("دوبامين", brand_candidates[0] if brand_candidates else ""):
                    boost_val = 100
                else:
                    boost_val = 95
            else:
                boost_val = 80
                
            if boost_val > max_ocr_conf:
                max_ocr_conf = boost_val

        # brand_visual_presence_score
        brand_visual_presence_score = max_ocr_conf
        if reference_profile is not None:
            brand_visual_presence_score += int(reference_similarity.get("visual_style_match", 0) * 0.2)
        brand_visual_presence_score = min(100, brand_visual_presence_score)

        # product_or_logo_visibility_score
        product_or_logo_visibility_score = 0
        product_or_logo_visibility_score += min(50, len(product_keywords_detected) * 15)
        if logo_or_brand_text_detected:
            product_or_logo_visibility_score = max(product_or_logo_visibility_score, brand_visual_presence_score)
        if reference_profile is not None:
            product_or_logo_visibility_score += int(
                (reference_similarity.get("visual_style_match", 0) + reference_similarity.get("composition_match", 0)) / 2 * 0.2
            )
        product_or_logo_visibility_score = min(100, product_or_logo_visibility_score)

        # Now call analyze_campaign_compliance with is_visual_campaign and all visual variables
        compliance = analyze_campaign_compliance(
            campaign_brief=brief_text,
            transcript_text=transcript.transcript_text,
            onscreen_texts=ocr.onscreen_texts,
            reference_transcript=reference_transcript_text,
            brand_aliases=brand_aliases,
            reference_similarity=reference_similarity,
            product_or_logo_visibility_score=product_or_logo_visibility_score,
            reference_profile_provided=reference_profile is not None,
            is_visual_campaign=is_visual_campaign,
            pre_extracted_talking_points=req_pts if req_pts else None,
            campaign_rules=report.get("campaign_rules"),
            pre_extracted_forbidden_claims=report.get("forbidden_claims") if mode != "raw_only" else None,
            raw_onscreen_texts=raw_ocr,
            filename=candidate_name,
            caption=caption,
            candidate_metadata=cand_meta,
            raw_post=raw_post,
            transcript_text_raw=transcript.transcript_text_raw,
        )

        # Early compliance and telemetry propagation (Fix 3 & 6)
        early_consistency_dict = {
            "brand_mention_detected": compliance.get("brand_mention_detected", False),
            "brand_match_type": compliance.get("brand_match_type", ""),
            "decision_reasons": [],
            "top_ocr_campaign_terms": compliance.get("top_ocr_campaign_terms", []),
            "onscreen_texts": ocr.onscreen_texts,
            "raw_onscreen_texts": raw_ocr,
            "content_alignment_explanation": compliance.get("brief_alignment_explanation", ""),
            "logo_or_brand_text_detected": logo_or_brand_text_detected,
            "mention_sources": compliance.get("mention_sources", []),
            "logo_or_brand_text_sources": logo_or_brand_text_sources,
            "brand_match_confidence": compliance.get("brand_match_confidence", 0),
            "matched_brand": compliance.get("matched_brand", ""),
            "matched_brands": compliance.get("matched_brands", []),
            "matched_brand_aliases": compliance.get("matched_brand_aliases", []),
            "product_or_logo_visibility_score": product_or_logo_visibility_score,
            "brand_visual_presence_score": brand_visual_presence_score,
            "reference_product_logo_similarity_score": 0,
            "product_keywords_detected": product_keywords_detected,
            "product_logo_explanation": ""
        }

        _apply_ocr_brand_evidence_consistency(early_consistency_dict, brand_candidates, is_dopamine)

        # Unpack back
        compliance["brand_mention_detected"] = early_consistency_dict["brand_mention_detected"]
        compliance["brand_match_type"] = early_consistency_dict["brand_match_type"]
        compliance["top_ocr_campaign_terms"] = early_consistency_dict["top_ocr_campaign_terms"]
        logo_or_brand_text_detected = early_consistency_dict["logo_or_brand_text_detected"]
        compliance["mention_sources"] = early_consistency_dict["mention_sources"]
        logo_or_brand_text_sources = early_consistency_dict["logo_or_brand_text_sources"]
        compliance["brand_match_confidence"] = early_consistency_dict["brand_match_confidence"]
        compliance["matched_brand"] = early_consistency_dict["matched_brand"]
        compliance["matched_brands"] = early_consistency_dict["matched_brands"]
        compliance["matched_brand_aliases"] = early_consistency_dict["matched_brand_aliases"]
        product_or_logo_visibility_score = early_consistency_dict["product_or_logo_visibility_score"]
        brand_visual_presence_score = early_consistency_dict["brand_visual_presence_score"]
        product_keywords_detected = early_consistency_dict["product_keywords_detected"]
        
        if logo_or_brand_text_detected:
            is_matched_arabic = any('\u0600' <= char <= '\u06FF' for char in (compliance.get("matched_brand", "") or ""))
            if is_matched_arabic:
                is_arabic_ocr = True
                matched_text = compliance.get("matched_brand", "")


        onscreen_text_score = _onscreen_text_score(ocr, compliance)

        # product_logo_explanation
        prod_expl_parts = []
        if logo_or_brand_text_detected:
            if is_arabic_ocr:
                prod_expl_parts.append(f"Arabic OCR detected brand text '{matched_text}' on product/signage.")
            else:
                prod_expl_parts.append("Brand text/logo was detected on screen via OCR.")
        else:
            prod_expl_parts.append("No brand logo or text was detected in OCR frames.")
        if product_keywords_detected:
            prod_expl_parts.append(f"Product keywords detected: {', '.join(product_keywords_detected)}.")
        if reference_profile is not None:
            prod_expl_parts.append(f"Visual resemblance to reference is {reference_similarity.get('visual_style_match', 0)}%.")
        product_logo_explanation = " ".join(prod_expl_parts)

        # reference_visual_style_score
        reference_visual_style_score = reference_similarity.get("visual_style_match", 0)

        # reference_product_logo_similarity_score
        reference_product_logo_similarity_score = 0
        if compliance.get("brand_mention_detected"):
            reference_product_logo_similarity_score += 60
            if "ocr" in compliance.get("mention_sources", []):
                reference_product_logo_similarity_score += 20
            if "transcript" in compliance.get("mention_sources", []):
                reference_product_logo_similarity_score += 20
        else:
            reference_product_logo_similarity_score += min(40, len(product_keywords_detected) * 10)
            
        if logo_or_brand_text_detected:
            reference_product_logo_similarity_score = max(reference_product_logo_similarity_score, brand_visual_presence_score)
            
        reference_product_logo_similarity_score = min(100, reference_product_logo_similarity_score)

        # reference_content_similarity_score
        if reference_profile is not None:
            if bool(reference_transcript_text):
                ref_content_val = (
                    reference_product_logo_similarity_score * 0.50
                    + compliance.get("reference_transcript_similarity_score", 0) * 0.30
                    + reference_visual_style_score * 0.20
                )
            else:
                ref_content_val = (
                    reference_product_logo_similarity_score * 0.70
                    + reference_visual_style_score * 0.30
                )
        else:
            if bool(reference_transcript_text):
                ref_content_val = (
                    reference_product_logo_similarity_score * 0.60
                    + compliance.get("reference_transcript_similarity_score", 0) * 0.40
                )
            else:
                ref_content_val = reference_product_logo_similarity_score
        reference_content_similarity_score = _clamp_score(ref_content_val)

        # reference_similarity_explanation
        ref_expl_parts = []
        if reference_profile is not None:
            ref_expl_parts.append(f"Visual style similarity is {reference_visual_style_score}%.")
        if bool(reference_transcript_text):
            ref_expl_parts.append(f"Script similarity is {compliance.get('reference_transcript_similarity_score', 0)}%.")
        ref_expl_parts.append(f"Product/logo context similarity is {reference_product_logo_similarity_score}%.")
        reference_similarity_explanation = " ".join(ref_expl_parts)

        # Extract mentions from OCR output
        detected_mentions = extract_ocr_mentions(raw_ocr, ocr.onscreen_texts)

        # --- Campaign Membership Scoring (Computed early so we can use campaign_membership_score in visual campaign profile) ---
        membership_result = _compute_campaign_membership(
            brand_mention_detected=compliance["brand_mention_detected"],
            logo_or_brand_text_detected=logo_or_brand_text_detected,
            brief_alignment_score=compliance["brief_alignment_score"],
            product_or_logo_visibility_score=product_or_logo_visibility_score,
            talking_point_coverage=compliance["talking_point_coverage"],
            reference_content_similarity_score=reference_content_similarity_score,
            reference_driven_campaign=reference_driven_campaign,
            reference_similarity_score=reference_similarity.get("reference_similarity_score", 0),
            visual_style_match=reference_similarity.get("visual_style_match", 0),
            composition_match=reference_similarity.get("composition_match", 0),
            pacing_match=reference_similarity.get("pacing_match", 0),
            campaign_mention_detected=compliance["campaign_mention_detected"],
            campaign_mention_score=compliance["campaign_mention_score"],
            mention_match_sources=compliance["mention_match_sources"],
        )
        membership = membership_result["membership"]
        campaign_membership_score = membership_result["campaign_membership_score"]

        # Final score calculation using weights
        if is_visual_campaign:
            scoring_profile = "reference_driven_visual_campaign"
            base_weights = {
                "membership": 0.35,
                "reference_visual": 0.30,
                "product_logo_visibility": 0.15,
                "ocr": 0.10,
                "brief": 0.10,
            }
            # Adjust if low transcript quality
            if transcript.transcript_quality_score < 50:
                base_weights["brief"] = 0.02
                base_weights["membership"] = 0.39
                base_weights["reference_visual"] = 0.34
                
            final_score = (
                campaign_membership_score * base_weights["membership"]
                + reference_similarity.get("reference_similarity_score", 0) * base_weights["reference_visual"]
                + product_or_logo_visibility_score * base_weights["product_logo_visibility"]
                + onscreen_text_score * base_weights["ocr"]
                + compliance["brief_alignment_score"] * base_weights["brief"]
            )
            final_score = _clamp_score(final_score)
            
            # Map visual campaign weights to standard structure for compatibility
            normalized_weights = {
                "brief": base_weights["brief"],
                "reference_content": base_weights["reference_visual"],
                "product_logo_visibility": base_weights["product_logo_visibility"],
                "ocr": base_weights["ocr"],
                "transcript": base_weights["membership"], # Map membership here to ensure total is 100%
                "face": 0.0,
            }
            face_weight_used = 0.0
        else:
            if face_is_required:
                scoring_profile = "face_required_campaign"
                base_weights = {
                    "brief": 0.35,
                    "reference_content": 0.25 if reference_profile is not None else 0.0,
                    "product_logo_visibility": 0.10,
                    "ocr": 0.10,
                    "transcript": 0.10 if bool(reference_transcript_text) else 0.0,
                    "face": 0.10,
                }
            else:
                scoring_profile = "product_campaign_default"
                base_weights = {
                    "brief": 0.35,
                    "reference_content": 0.25 if reference_profile is not None else 0.0,
                    "product_logo_visibility": 0.20,
                    "ocr": 0.10,
                    "transcript": 0.10 if bool(reference_transcript_text) else 0.0,
                    "face": 0.0,
                }
                
            total_base_weight = sum(base_weights.values())
            if total_base_weight > 0:
                normalized_weights = {k: v / total_base_weight for k, v in base_weights.items()}
            else:
                normalized_weights = {k: 0.0 for k in base_weights}

            final_score = (
                compliance["brief_alignment_score"] * normalized_weights["brief"]
                + reference_content_similarity_score * normalized_weights["reference_content"]
                + product_or_logo_visibility_score * normalized_weights["product_logo_visibility"]
                + onscreen_text_score * normalized_weights["ocr"]
                + compliance["reference_transcript_similarity_score"] * normalized_weights["transcript"]
                + face["face_presence_score"] * normalized_weights["face"]
            )
            final_score = _clamp_score(final_score)
            face_weight_used = normalized_weights["face"]

        score_weight_breakdown = {
            "brief_alignment_score": round(normalized_weights["brief"], 4),
            "reference_content_similarity_score": round(normalized_weights["reference_content"], 4),
            "product_or_logo_visibility_score": round(normalized_weights["product_logo_visibility"], 4),
            "onscreen_text_score": round(normalized_weights["ocr"], 4),
            "reference_transcript_similarity_score": round(normalized_weights["transcript"], 4),
            "face_presence_score": round(normalized_weights["face"], 4),
        }
        score_weight_breakdown_pct = {k: f"{round(v * 100)}%" for k, v in score_weight_breakdown.items()}

        content_alignment_explanation = compliance.get("brief_alignment_explanation", "")

        # Extract mentions from OCR output
        detected_mentions = extract_ocr_mentions(raw_ocr, ocr.onscreen_texts)

        # --- Campaign Membership Scoring ---
        membership_result = _compute_campaign_membership(
            brand_mention_detected=compliance["brand_mention_detected"],
            logo_or_brand_text_detected=logo_or_brand_text_detected,
            brief_alignment_score=compliance["brief_alignment_score"],
            product_or_logo_visibility_score=product_or_logo_visibility_score,
            talking_point_coverage=compliance["talking_point_coverage"],
            reference_content_similarity_score=reference_content_similarity_score,
            reference_driven_campaign=reference_driven_campaign,
            reference_similarity_score=reference_similarity.get("reference_similarity_score", 0),
            visual_style_match=reference_similarity.get("visual_style_match", 0),
            composition_match=reference_similarity.get("composition_match", 0),
            pacing_match=reference_similarity.get("pacing_match", 0),
            campaign_mention_detected=compliance["campaign_mention_detected"],
            campaign_mention_score=compliance["campaign_mention_score"],
            mention_match_sources=compliance["mention_match_sources"],
        )
        membership = membership_result["membership"]
        campaign_membership_score = membership_result["campaign_membership_score"]

        # --- Membership-based calibration (boost / penalty) ---
        calibration_adjustments: Dict[str, Any] = {"boost": 0, "penalty": 0, "reason": "no adjustment", "pre_calibration_score": final_score}
        pre_calibration_score = final_score

        if membership == "IN_CAMPAIGN":
            # Boost only when: brand detected, product visibility >= 70, final_score >= 60
            if (compliance["brand_mention_detected"]
                    and product_or_logo_visibility_score >= 70
                    and final_score >= 60):
                # Scale boost +5 to +8 based on membership score (65-100 → 5-8)
                boost = 5 + int(round((campaign_membership_score - 65) / 35 * 3))
                boost = max(5, min(8, boost))
                final_score = min(95, final_score + boost)
                calibration_adjustments = {
                    "boost": boost,
                    "penalty": 0,
                    "reason": f"IN_CAMPAIGN boost +{boost} (brand detected, product visibility {product_or_logo_visibility_score}>=70, base score {pre_calibration_score}>=60)",
                    "pre_calibration_score": pre_calibration_score,
                }
        elif membership == "OUT_OF_CAMPAIGN":
            # FIX 6: Safeguard for reference-driven campaigns
            # Skip OUT_OF_CAMPAIGN penalty when reference-driven and candidate has
            # high reference similarity + reasonable brief alignment, OR high visual metrics
            skip_out_penalty = (
                reference_driven_campaign
                and (
                    (reference_content_similarity_score >= 60 and compliance["brief_alignment_score"] >= 40)
                    or (reference_similarity.get("reference_similarity_score", 0) >= 75 and reference_similarity.get("visual_style_match", 0) >= 70)
                )
            )
            
            if skip_out_penalty:
                calibration_adjustments = {
                    "boost": 0,
                    "penalty": 0,
                    "reason": f"OUT_OF_CAMPAIGN penalty skipped: reference-driven campaign with ref_similarity={reference_content_similarity_score}>=60 or strong visual similarity",
                    "pre_calibration_score": pre_calibration_score,
                    "cap_applied": None,
                    "non_campaign_brand_detected": False,
                }
            else:
                # Penalty -10 to -20, scaled by how low membership score is
                if campaign_membership_score < 15:
                    penalty_val = 20
                elif campaign_membership_score < 25:
                    penalty_val = 15
                else:
                    penalty_val = 10
                final_score = max(0, final_score - penalty_val)

                # Cap at 20, or 10 if a non-campaign brand/handle is detected in OCR
                non_campaign_brand_detected = False
                if detected_mentions:
                    valid_campaign_terms = {b.lower() for b in brand_candidates}
                    if brand_aliases:
                        for canonical, aliases in brand_aliases.items():
                            for alias in aliases:
                                valid_campaign_terms.add(alias.lower())
                                valid_campaign_terms.add(alias.lstrip("@").lower())
                                
                    for mention in detected_mentions:
                        if _is_high_confidence_non_campaign_brand(mention, valid_campaign_terms):
                            non_campaign_brand_detected = True
                            break

                if non_campaign_brand_detected:
                    cap = 10
                else:
                    cap = 20
                final_score = min(final_score, cap)

                calibration_adjustments = {
                    "boost": 0,
                    "penalty": penalty_val,
                    "reason": f"OUT_OF_CAMPAIGN penalty -{penalty_val}, capped at {cap} (membership score {campaign_membership_score})",
                    "pre_calibration_score": pre_calibration_score,
                    "cap_applied": cap,
                    "non_campaign_brand_detected": non_campaign_brand_detected,
                }
        # POSSIBLY_IN_CAMPAIGN: no adjustment

        final_score = _clamp_score(final_score)

        # Decision with membership-aware promotion
        decision = _calibrated_decision(final_score, membership)

        # Apply score floors and decision override for IN_CAMPAIGN candidates:
        if is_visual_campaign and membership == "IN_CAMPAIGN":
            ref_sim_score = reference_similarity.get("reference_similarity_score", 0)
            vis_style_match = reference_similarity.get("visual_style_match", 0)
            
            # Floor 3: similarity >= 75 + visual_style_match >= 70 + OCR brand/logo evidence + no CTA required => score >= 70, APPROVED
            has_brand_logo_evidence = logo_or_brand_text_detected or (compliance.get("brand_mention_detected") and "ocr" in compliance.get("mention_sources", []))
            cta_not_required = not compliance.get("cta_is_required", False)
            
            if ref_sim_score >= 75 and vis_style_match >= 70 and has_brand_logo_evidence and cta_not_required:
                if final_score < 70:
                    final_score = 70
                    calibration_adjustments["reason"] += f" (Floored to 70 due to reference visual alignment and OCR brand evidence)"
                decision = "APPROVED"
            
            # Floor 2: similarity >= 80 + visibility >= 50 => score >= 70, APPROVED
            elif ref_sim_score >= 80 and product_or_logo_visibility_score >= 50:
                if final_score < 70:
                    final_score = 70
                    calibration_adjustments["reason"] += f" (Floored to 70 due to strong visual similarity/visibility)"
                decision = "APPROVED"
            
            # Floor 1: similarity >= 75 + visual_style_match >= 70 => score >= 60, at least APPROVED_REVIEW
            elif ref_sim_score >= 75 and vis_style_match >= 70:
                if final_score < 60:
                    final_score = 60
                    calibration_adjustments["reason"] += f" (Floored to 60 due to high visual similarity)"
                if decision not in ("APPROVED", "APPROVED_REVIEW"):
                    decision = "APPROVED_REVIEW"

        # Apply final score floors and overrides for campaign mentions
        if compliance.get("campaign_mention_detected"):
            # Print diagnostic logs
            print(f"CAMPAIGN_MENTION_MATCH: {compliance.get('matched_campaign_mentions')} in sources {compliance.get('mention_sources')}")
            print(f"CAMPAIGN_MENTION_SCORE: {compliance.get('campaign_mention_score')}")
            
            ocr_m = "ocr" in compliance.get("mention_sources", [])
            tx_m = "transcript" in compliance.get("mention_sources", [])
            meta_m = any(src in compliance.get("mention_sources", []) for src in ("caption", "metadata"))
            
            if ocr_m:
                if final_score < 55:
                    final_score = 55
                    calibration_adjustments["reason"] += " (Floored to 55 due to on-screen campaign mention)"
            elif tx_m:
                if final_score < 50:
                    final_score = 50
                    calibration_adjustments["reason"] += " (Floored to 50 due to transcript campaign mention)"
            elif meta_m:
                if final_score < 45:
                    final_score = 45
                    calibration_adjustments["reason"] += " (Floored to 45 due to metadata campaign mention)"
            
            final_score = _clamp_score(final_score)
            decision = _calibrated_decision(final_score, membership)
            
            # Floor decision override for high confidence on-screen campaign mentions
            if ocr_m and compliance.get("campaign_mention_score", 0) >= 80 and final_score >= 55:
                if decision not in ("APPROVED", "APPROVED_REVIEW"):
                    decision = "APPROVED_REVIEW"
            
            if not ocr_m and not tx_m:
                if decision == "APPROVED":
                    decision = "APPROVED_REVIEW"

        # Compute decision reasons and confidence
        decision_reasons = _compute_decision_reasons(
            compliance=compliance,
            product_or_logo_visibility_score=product_or_logo_visibility_score,
            transcript=transcript,
            has_reference_transcript=bool(reference_transcript_text),
            membership=membership,
            scoring_profile=scoring_profile,
            reference_similarity=reference_similarity,
            campaign_rules=structured_json.get("campaign_rules"),
            campaign_mention_detected=compliance.get("campaign_mention_detected", False),
            mention_match_sources=compliance.get("mention_match_sources", []),
            ocr_unavailable=(ocr.ocr_status != "available"),
            whisper_unavailable=(transcript.transcript_status != "available"),
            decision=decision,
        )
        decision_confidence = _compute_decision_confidence(
            membership=membership,
            product_visibility=product_or_logo_visibility_score,
            has_ref_transcript=bool(reference_transcript_text),
        )

        if is_visual_campaign:
            final_score_explanation = (
                f"Final Score: {final_score}/100 calculated using profile '{scoring_profile}'. "
                f"Weights used: Brief Alignment ({score_weight_breakdown_pct['brief_alignment_score']}), "
                f"Reference Visual Similarity ({score_weight_breakdown_pct['reference_content_similarity_score']}), "
                f"Product/Logo Visibility ({score_weight_breakdown_pct['product_or_logo_visibility_score']}), "
                f"OCR Text ({score_weight_breakdown_pct['onscreen_text_score']}), "
                f"Campaign Membership ({score_weight_breakdown_pct['reference_transcript_similarity_score']}). "
                f"Membership: {membership} (score {campaign_membership_score}). "
                f"Calibration: {calibration_adjustments['reason']}."
            )
        else:
            final_score_explanation = (
                f"Final Score: {final_score}/100 calculated using profile '{scoring_profile}'. "
                f"Weights used: Brief Alignment ({score_weight_breakdown_pct['brief_alignment_score']}), "
                f"Reference Content ({score_weight_breakdown_pct['reference_content_similarity_score']}), "
                f"Product/Logo Visibility ({score_weight_breakdown_pct['product_or_logo_visibility_score']}), "
                f"OCR Text ({score_weight_breakdown_pct['onscreen_text_score']}), "
                f"Transcript Similarity ({score_weight_breakdown_pct['reference_transcript_similarity_score']}), "
                f"Face Presence ({score_weight_breakdown_pct['face_presence_score']}). "
                f"Membership: {membership} (score {campaign_membership_score}). "
                f"Calibration: {calibration_adjustments['reason']}."
            )

        # --- Final Fail-safe Consistency Pass (Fix 6) ---
        late_consistency_dict = {
            "brand_mention_detected": compliance.get("brand_mention_detected", False),
            "brand_match_type": compliance.get("brand_match_type", ""),
            "decision_reasons": decision_reasons,
            "top_ocr_campaign_terms": compliance.get("top_ocr_campaign_terms", []),
            "onscreen_texts": ocr.onscreen_texts,
            "raw_onscreen_texts": raw_ocr,
            "content_alignment_explanation": compliance.get("brief_alignment_explanation", ""),
            "logo_or_brand_text_detected": logo_or_brand_text_detected,
            "mention_sources": compliance.get("mention_sources", []),
            "logo_or_brand_text_sources": logo_or_brand_text_sources,
            "brand_match_confidence": compliance.get("brand_match_confidence", 0),
            "matched_brand": compliance.get("matched_brand", ""),
            "matched_brands": compliance.get("matched_brands", []),
            "matched_brand_aliases": compliance.get("matched_brand_aliases", []),
            "product_or_logo_visibility_score": product_or_logo_visibility_score,
            "brand_visual_presence_score": brand_visual_presence_score,
            "reference_product_logo_similarity_score": reference_product_logo_similarity_score,
            "product_keywords_detected": product_keywords_detected,
            "product_logo_explanation": product_logo_explanation
        }

        _apply_ocr_brand_evidence_consistency(late_consistency_dict, brand_candidates, is_dopamine)

        # Unpack back
        compliance["brand_mention_detected"] = late_consistency_dict["brand_mention_detected"]
        compliance["brand_match_type"] = late_consistency_dict["brand_match_type"]
        decision_reasons = late_consistency_dict["decision_reasons"]
        compliance["top_ocr_campaign_terms"] = late_consistency_dict["top_ocr_campaign_terms"]
        logo_or_brand_text_detected = late_consistency_dict["logo_or_brand_text_detected"]
        compliance["mention_sources"] = late_consistency_dict["mention_sources"]
        logo_or_brand_text_sources = late_consistency_dict["logo_or_brand_text_sources"]
        compliance["brand_match_confidence"] = late_consistency_dict["brand_match_confidence"]
        compliance["matched_brand"] = late_consistency_dict["matched_brand"]
        compliance["matched_brands"] = late_consistency_dict["matched_brands"]
        compliance["matched_brand_aliases"] = late_consistency_dict["matched_brand_aliases"]
        product_or_logo_visibility_score = late_consistency_dict["product_or_logo_visibility_score"]
        brand_visual_presence_score = late_consistency_dict["brand_visual_presence_score"]
        reference_product_logo_similarity_score = late_consistency_dict["reference_product_logo_similarity_score"]
        product_keywords_detected = late_consistency_dict["product_keywords_detected"]
        product_logo_explanation = late_consistency_dict["product_logo_explanation"]

        # Ensure that if brand_mention_detected is True but matched_brand is empty, we fallback
        if compliance.get("brand_mention_detected") and not compliance.get("matched_brand"):
            compliance["matched_brand"] = brand_candidates[0] if brand_candidates else "unknown_brand"


        # Compute OCR recommended fix
        import sys
        rec_fix = ""
        if ocr.ocr_engine_used == "none":
            if "Python311" in ocr.python_executable or "\\venv\\" in ocr.python_executable.lower():
                rec_fix = (
                    "Interpreter mismatch: Running from venv (Python 3.11) which lacks OCR/Whisper dependencies. "
                    "Please execute using the active virtual environment '.venv' (Python 3.12) via: .\\.venv\\Scripts\\python.exe"
                )
            else:
                rec_fix = "OCR engines failed to load. Please verify that easyocr is installed in the active virtual environment: .\\.venv\\Scripts\\pip.exe install easyocr"
        else:
            rec_fix = "No action required. OCR engine loaded successfully."

        summary, recommendations = _candidate_summary(
            candidate_name,
            final_score,
            compliance,
            transcript,
            ocr,
            has_reference_transcript=bool(reference_transcript_text),
            decision=decision,
            campaign_rules=structured_json.get("campaign_rules"),
            membership=membership,
        )

        report["results"].append(
            {
                "candidate_video": candidate_path,
                "rank": 0,
                "final_score": final_score,
                "decision": decision,
                "decision_reasons": decision_reasons,
                "decision_confidence": decision_confidence,
                "confidence": _confidence(transcript, ocr, reference_video_path, reference_transcript_text),
                "reference_similarity_score": reference_similarity["reference_similarity_score"],
                "visual_style_match": reference_similarity["visual_style_match"],
                "pacing_match": reference_similarity["pacing_match"],
                "composition_match": reference_similarity["composition_match"],
                "face_presence_match": reference_similarity["face_presence_match"],
                "reference_similarity_notes": reference_similarity["notes"],
                "reference_similarity_available": False if actual_skip_visual_similarity else bool(reference_video_path),

                # Metadata passing diagnostics
                "metadata_lookup_found": cand_meta is not None,
                "metadata_lookup_post_id": post_id,
                "metadata_keys": list(cand_meta.keys()) if cand_meta is not None else [],
                "raw_post_keys": list(raw_post.keys()) if raw_post is not None else [],
                "caption_preview": caption[:300] if caption else "",
                "raw_post_text_fields_found": _extract_metadata_text_fields(raw_post) if raw_post is not None else {},
                "candidate_metadata_text_fields_found": _extract_metadata_text_fields(cand_meta) if cand_meta is not None else {},

                # OCR diagnostics summary
                "active_python_executable": ocr.python_executable,
                "ocr_available": (ocr.ocr_engine_used != "none"),
                "ocr_dependency_errors": ocr.ocr_error if ocr.ocr_error else ocr.error,
                "recommended_fix": rec_fix,
                
                # Face metrics
                "face_status": face_status,
                "face_is_required": face_is_required,
                "face_weight_used": round(face_weight_used, 4),
                "face_evaluation_note": face_evaluation_note,
                "face_presence_score": face["face_presence_score"],
                "face": face,
                
                # Product / Logo / Brand visibility
                "product_or_logo_visibility_score": product_or_logo_visibility_score,
                "brand_visual_presence_score": brand_visual_presence_score,
                "product_keywords_detected": product_keywords_detected,
                "logo_or_brand_text_detected": logo_or_brand_text_detected,
                "logo_or_brand_text_sources": logo_or_brand_text_sources,
                "product_logo_explanation": product_logo_explanation,
                
                # Architecture placeholder fields for future logo image matching
                "brand_logo_reference_image": brand_logo_reference_image,
                "logo_visual_match_score": 0.0,
                "logo_visual_match_confidence": 0.0,
                "logo_visual_match_sources": [],
                
                # OCR diagnostics and telemetry
                "ocr_engine_used": ocr.ocr_engine_used,
                "ocr_languages_used": ocr.ocr_languages_used,
                "arabic_ocr_enabled": ocr.arabic_ocr_enabled,
                "arabic_ocr_available": ocr.arabic_ocr_available,
                "ocr_fallback_used": ocr.ocr_fallback_used,
                "ocr_preprocessing_used": ocr.ocr_preprocessing_used,
                "ocr_variants_per_frame": ocr.ocr_variants_per_frame,
                "ocr_text_count_before_filter": ocr.ocr_text_count_before_filter,
                "ocr_text_count_after_filter": ocr.ocr_text_count_after_filter,
                "ocr_engine_warning": ocr.ocr_engine_warning,
                "python_executable": ocr.python_executable,
                "ocr_engine_import_path": ocr.ocr_engine_import_path,

                # Reference visual and content comparison
                "reference_content_similarity_score": reference_content_similarity_score,
                "reference_visual_style_score": reference_visual_style_score,
                "reference_product_logo_similarity_score": reference_product_logo_similarity_score,
                "reference_similarity_explanation": reference_similarity_explanation,

                # Scoring Diagnostics
                "scoring_profile": scoring_profile,
                "score_weight_breakdown": score_weight_breakdown,
                "final_score_explanation": final_score_explanation,
                "visual_requirements_score": compliance.get("visual_requirements_score", 0),
                "visual_requirements_explanation": compliance.get("visual_requirements_explanation", ""),
                "content_alignment_explanation": content_alignment_explanation,

                "transcript_status": transcript.transcript_status,
                "transcript_source": transcript.transcript_source,
                "transcript_text": transcript.transcript_text,
                "language": transcript.language,
                "segments": transcript.segments,
                "transcript_error": transcript.error,
                "whisper_model_used": transcript.whisper_model_used,
                "transcription_language_forced": transcript.transcription_language_forced,
                "audio_preprocessing_status": transcript.audio_preprocessing_status,
                "audio_preprocessing_error": transcript.audio_preprocessing_error,
                "whisper_initial_prompt_used": transcript.whisper_initial_prompt_used,
                "transcript_text_raw": transcript.transcript_text_raw,
                "transcript_quality_score": transcript.transcript_quality_score,
                "transcript_quality_notes": transcript.transcript_quality_notes,
                "brief_alignment_score": compliance["brief_alignment_score"],
                "reference_transcript_similarity_score": compliance["reference_transcript_similarity_score"],
                "reference_transcript_available": bool(reference_transcript_text),
                "message_alignment_score": compliance["message_alignment_score"],
                "keyword_overlap_score": compliance["keyword_overlap_score"],
                "structure_similarity_score": compliance["structure_similarity_score"],
                "cta_similarity_score": compliance["cta_similarity_score"],
                "ocr_status": ocr.ocr_status,
                "onscreen_texts": ocr.onscreen_texts,
                "raw_onscreen_texts": raw_ocr,
                "top_ocr_campaign_terms": compliance["top_ocr_campaign_terms"],
                "detected_mentions": detected_mentions,
                "mention_count": len(detected_mentions),
                "campaign_talking_points": compliance["campaign_talking_points"],
                "talking_point_coverage": compliance["talking_point_coverage"],
                "semantic_alignment_available": compliance["semantic_alignment_available"],
                "semantic_alignment_score": compliance["semantic_alignment_score"],
                "brief_alignment_explanation": compliance["brief_alignment_explanation"],
                "sampled_frame_count": ocr.sampled_frame_count,
                "ocr_error": ocr.error,
                "onscreen_text_score": onscreen_text_score,
                "brand_mention_detected": compliance["brand_mention_detected"],
                "mention_sources": compliance["mention_sources"],
                "matched_brand": compliance["matched_brand"],
                "matched_brand_aliases": compliance["matched_brand_aliases"],
                "matched_brands": compliance["matched_brands"],
                "brand_match_confidence": compliance["brand_match_confidence"],
                "brand_match_type": compliance["brand_match_type"],
                "cta_detected": compliance["cta_detected"],
                "offer_or_code_detected": compliance["offer_or_code_detected"],
                "campaign_keywords_detected": compliance["campaign_keywords_detected"],
                "required_points_covered": compliance["required_points_covered"],
                "missing_required_points": compliance["missing_required_points"],
                "off_brief_notes": compliance["off_brief_notes"],
                "campaign_membership_score": campaign_membership_score,
                "membership": membership,
                "membership_explanation": membership_result["membership_explanation"],
                "calibration_adjustments": calibration_adjustments,
                "cta_is_required": compliance.get("cta_is_required", False),
                "cta_weight_used": compliance.get("cta_weight_used", 0.15),
                "summary": summary,
                "recommendations": recommendations,
                "required_mentions": compliance.get("required_mentions", []),
                "required_hashtags": compliance.get("required_hashtags", []),
                "official_handles": compliance.get("official_handles", []),
                "matched_campaign_mentions": compliance.get("matched_campaign_mentions", []),
                "matched_campaign_hashtags": compliance.get("matched_campaign_hashtags", []),
                "campaign_mention_detected": compliance.get("campaign_mention_detected", False),
                "campaign_mention_score": compliance.get("campaign_mention_score", 0),
                "mention_match_sources": compliance.get("mention_match_sources", []),
                # Defensive UI fields
                "filename": candidate_name,
                "score": final_score,
                "decision_reason": ", ".join(r["label"] for r in decision_reasons) if isinstance(decision_reasons, list) else str(decision_reasons),
                "positive_reasons": [r["label"] for r in decision_reasons if isinstance(r, dict) and r.get("type") == "positive"] if isinstance(decision_reasons, list) else [],
                "negative_reasons": [r["label"] for r in decision_reasons if isinstance(r, dict) and r.get("type") == "negative"] if isinstance(decision_reasons, list) else [],
                "brand_aliases": brand_aliases,
                "matched_brand_aliases": compliance["matched_brand_aliases"],
                "mentions": detected_mentions,
                "hashtags": [m for m in detected_mentions if m.startswith("#")],
                "ocr_text": combined_ocr,
                "ocr_matches": [tp["matched_text"] for tp in compliance["talking_point_coverage"] if tp["status"] == "covered" and tp.get("match_source") == "ocr"],
                "transcript": transcript.transcript_text,
                "transcript_matches": [tp["matched_text"] for tp in compliance["talking_point_coverage"] if tp["status"] == "covered" and tp.get("match_source") == "transcript"],
                "talking_points_covered": [tp["label"] for tp in compliance["talking_point_coverage"] if tp["status"] == "covered"],
                "talking_points_missing": [tp["label"] for tp in compliance["talking_point_coverage"] if tp["status"] == "missing"],
                "forbidden_claims_detected": [tp["label"] for tp in compliance["talking_point_coverage"] if tp["category"] == "forbidden/off-brief claims" and tp["status"] in ("covered", "partial")],
                "detailed_evidence": {
                    "matched_brand": compliance["matched_brand"],
                    "matched_brand_aliases": compliance["matched_brand_aliases"],
                    "mention_sources": compliance["mention_sources"],
                    "ocr_matches": [tp["matched_text"] for tp in compliance["talking_point_coverage"] if tp["status"] == "covered" and tp.get("match_source") == "ocr"],
                    "transcript_matches": [tp["matched_text"] for tp in compliance["talking_point_coverage"] if tp["status"] == "covered" and tp.get("match_source") == "transcript"],
                }
            }
        )
        
        t_cand_duration = time.time() - t_cand_start
        print(f"CAMPAIGN_TIMING candidate={candidate_name} total seconds={t_cand_duration:.2f}")

    report = _rank_and_summarize(report)

    if output_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)

    if output_excel_path:
        save_campaign_excel_report(report, output_excel_path)

    return report


def _parse_aliases_from_raw_text(text: str) -> List[str]:
    aliases = []
    if not text:
        return aliases
        
    lines = text.split("\n")
    i = 0
    headers = ["aliases", "brand aliases", "known spellings", "brand variants", "aka", "also known as", "spellings", "الاسماء البديلة", "الاسماء البديله", "الأسماء البديلة", "الأسماء البديله"]
    
    while i < len(lines):
        line = lines[i].strip()
        line_lower = line.lower()
        
        is_header = False
        header_content = ""
        for h in headers:
            m = re.match(r'(?i)^' + re.escape(h) + r'\s*[:\-=]?\s*(.*)', line)
            if m:
                is_header = True
                header_content = m.group(1).strip()
                break
                
        if is_header:
            if header_content:
                parts = re.split(r'[,|;،\n]+', header_content)
                for part in parts:
                    cleaned = part.strip().strip('"\' ')
                    bullet_m = re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•]\s*(.*)', cleaned)
                    if bullet_m:
                        cleaned = bullet_m.group(1).strip().strip('"\' ')
                    if cleaned and any(c.isalnum() for c in cleaned) and cleaned not in ("-", "--", "---", ".", "...", "*", "_", "@"):
                        if cleaned not in aliases:
                            aliases.append(cleaned)
            
            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                if not next_line:
                    j += 1
                    continue
                
                next_line_lower = next_line.lower()
                is_new_section = False
                section_headers = ["brand:", "campaign type:", "campaign rules:", "required:", "forbidden:", "publishing:", "cta:", "visual style:", "rules:", "channels:", "talking points:"]
                if any(next_line_lower.startswith(sh) for sh in section_headers):
                    is_new_section = True
                else:
                    for h in headers:
                        if next_line_lower.startswith(h):
                            after_idx = len(h)
                            if after_idx >= len(next_line_lower) or next_line_lower[after_idx] in (':', '=', '-', ' '):
                                is_new_section = True
                                break
                
                if is_new_section:
                    break
                    
                bullet_match = re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•]\s*(.*)', next_line)
                if bullet_match:
                    val = bullet_match.group(1).strip().strip('"\' ')
                else:
                    val = next_line
                
                if val:
                    parts = re.split(r'[,|;،]+', val)
                    for part in parts:
                        cleaned = part.strip().strip('"\' ')
                        if cleaned and any(c.isalnum() for c in cleaned) and cleaned not in ("-", "--", "---", ".", "...", "*", "_", "@"):
                            if cleaned not in aliases:
                                aliases.append(cleaned)
                j += 1
            i = max(j - 1, i)
        i += 1
        
    return aliases


def _extract_handles_from_text(text: str) -> List[str]:
    if not text:
        return []
    handles = []
    
    # 1. Normal handles (@handle)
    for m in re.finditer(r'@([\w\.]+)', text):
        h = m.group(0)
        start = m.start()
        if start > 0 and text[start-1].isalnum():
            continue
        h = h.rstrip(".")
        if len(h) > 1 and h not in handles:
            handles.append(h)
            
    # 2. Reversed handles (handle@)
    for m in re.finditer(r'([\w\.]+)@', text):
        h = m.group(0)
        end = m.end()
        if end < len(text) and text[end].isalnum():
            continue
        clean_handle = h[:-1].lstrip(".")
        if clean_handle:
            normalized = "@" + clean_handle
            if normalized not in handles:
                handles.append(normalized)
                
    return handles


def _clean_required_talking_points(points: List[str], channels: List[str] = None) -> List[str]:
    cleaned = []
    if not points:
        return cleaned
        
    chan_norms = []
    if channels:
        for ch in channels:
            chan_norms.append(_normalize_text(ch).lower())
            
    channel_keywords = ["النشر", "انستقرام", "تيك توك", "تيكتوك", "سناب شات", "سناب", "يوتيوب", "سوشيال", "instagram", "tiktok", "snapchat", "youtube"]
    
    for pt in points:
        pt_strip = pt.strip()
        if not pt_strip:
            continue
            
        pt_lower = pt_strip.lower()
        
        if pt_lower in ["no", "yes", "none", "null", "true", "false", "لا", "نعم"]:
            continue
            
        if re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•,\s\.]+$', pt_strip):
            continue
            
        if any(h in pt_lower for h in ["required talking points:", "forbidden:", "publishing channels:", "campaign type:", "campaign rules:", "face required:", "cta required:"]):
            continue
            
        pt_norm = _normalize_text(pt_strip).lower()
        is_channel_line = False
        if any(ck in pt_norm for ck in channel_keywords):
            if len(pt_strip.split()) < 5 or "النشر" in pt_strip:
                is_channel_line = True
        if is_channel_line:
            continue
            
        if pt_strip not in cleaned:
            cleaned.append(pt_strip)
            
    return cleaned


def _parse_rules_from_structured_brief(brief: str) -> Optional[Dict[str, str]]:
    if "Campaign Rules:" not in brief:
        return None
        
    rules = {}
    lines = brief.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        line_lower = line.lower()
        if line_lower.startswith("reference driven campaign:"):
            rules["reference_driven_campaign"] = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("brand visibility:"):
            rules["brand_visibility"] = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("product/logo visibility:"):
            rules["product_logo_visibility"] = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("product-only videos allowed:"):
            rules["product_only_allowed"] = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("face required:"):
            rules["face_required"] = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("cta required:"):
            rules["cta_required"] = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("reference style strictness:"):
            rules["reference_style_strictness"] = line_lower.split(":", 1)[1].strip()
            
    for k in ["reference_driven_campaign", "product_only_allowed", "face_required", "cta_required"]:
        if k in rules:
            val = rules[k]
            if "yes" in val:
                rules[k] = "yes"
            elif "no" in val:
                rules[k] = "no"
                
    return rules


def _clean_single_forbidden_claim(claim: str) -> List[str]:
    # Remove markdown chars
    claim = re.sub(r'[\*\_\~\`#]', '', claim)
    
    # Strip spaces and surrounding quotes / punctuation
    claim = claim.strip().strip('":;,.-!?!\u061f\u060c \t')
    
    # Repeatedly strip known prefixes
    prev = None
    while claim != prev:
        prev = claim
        claim = re.sub(
            r'^(?:يرجى ذكر الاتي بطريقتك و اسلوبك المميزين و|يرجى ذكر الآتي بطريقتك وأسلوبك المميزين و|يرجي ذكر الاتي بطريقتك و اسلوبك المميزين و|يرجي ذكر الآتي بطريقتك وأسلوبك المميزين و|الآتي بطريقتك وأسلوبك المميزين و|الاتي بطريقتك و اسلوبك المميزين و|بطريقتك و اسلوبك المميزين و|بطريقتك وأسلوبك المميزين و|عدم التوضيح انه|عدم توضيح انه|عدم ذكر انه|عدم ذكر أنها|عدم ذكر ان|عدم ذكر أن|عدم ذكر|لا تذكر|ممنوع ذكر|تجنب ذكر|بدون ذكر|دون ذكر|ممنوع|تجنب|لا تقولي|لا تقول|لا تقولوا|انه|أنه|ان|أن|أنهما|انهما)\s+', 
            '', 
            claim, 
            flags=re.IGNORECASE
        ).strip()
        
    # Split on "او"/"أو" (or) and commas/slashes
    parts = re.split(r'\s+(?:او|أو)\s+|[,\u060c/]\s*', claim)
    cleaned_parts = []
    for part in parts:
        part = part.strip().strip('":;,.-!?!\u061f\u060c* \t')
        # iterative strip on parts too
        part_prev = None
        while part != part_prev:
            part_prev = part
            part = re.sub(
                r'^(?:عدم ذكر انه|عدم ذكر|لا تذكر|ممنوع ذكر|تجنب ذكر|ممنوع|تجنب|انه|أنه|ان|أن|أنهما|انهما)\s+', 
                '', 
                part, 
                flags=re.IGNORECASE
            ).strip()
            
        part = part.strip().strip('":;,.-!?!\u061f\u060c* \t')
        
        # Normalize spelling
        if part == "دعوه":
            part = "دعوة"
        elif part == "ضيافه":
            part = "ضيافة"
            
        if part and any(c.isalnum() for c in part) and len(part) >= 2:
            if _is_valid_forbidden_claim(part):
                if part not in cleaned_parts:
                    cleaned_parts.append(part)
    return cleaned_parts


def _process_forbidden_line(text: str, forbidden_points: List[str]):
    for part in _clean_single_forbidden_claim(text):
        if part not in forbidden_points:
            forbidden_points.append(part)


def _is_high_confidence_non_campaign_brand(mention: str, valid_campaign_terms: set[str]) -> bool:
    handle = mention.lstrip("@").lower()
    if len(handle) < 5:
        return False
    if handle in valid_campaign_terms:
        return False
    # Count alphabetic characters (including Arabic)
    letter_count = sum(1 for c in handle if c.isalpha())
    if letter_count < 4:
        return False
    # Check if it contains only letters, numbers, and underscores (standard handles)
    if not re.match(r'^[\w\.]+$', handle):
        return False
    return True


def _normalize_reversed_handle(text: str) -> str:
    """Normalize reversed handle names like 'dopeamine_sa@' to '@dopeamine_sa'."""
    text = text.strip()
    if text.endswith("@"):
        return "@" + text[:-1]
    return text


def _dedup_list(lst: List[str]) -> List[str]:
    seen = set()
    deduped = []
    for item in lst:
        item_clean = item.strip()
        if item_clean and item_clean.lower() not in seen:
            seen.add(item_clean.lower())
            deduped.append(item_clean)
    return deduped


def _process_forbidden_line(text: str, forbidden_points: List[str]):
    text = re.sub(r'^[.,;!?\s\-]+|[.,;!?\s\-]+$', '', text).strip()
    if not text:
        return
    parts = re.split(r'\s+(?:او|أو)\s+|[,\u060c]\s*', text)
    for part in parts:
        part_clean = part.strip().strip('"\' ')
        part_clean = re.sub(r'^(?:لا تذكر|عدم ذكر|ممنوع ذكر|تجنب ذكر|ممنوع|تجنب|انه|أنه|ان|أن)\s+', '', part_clean).strip()
        if not part_clean:
            continue
        if re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•,\s\.]+$', part_clean):
            continue
        if part_clean not in forbidden_points:
            forbidden_points.append(part_clean)


def _format_structured_brief_text(
    brand: str,
    brand_aliases: List[str],
    campaign_type: str,
    rules: Dict[str, str],
    required_talking_points: List[str],
    forbidden_points: List[str],
    publishing_channels: List[str],
    cta: str,
    visual_style_instructions: List[str],
    suggested_talking_points: Optional[List[str]] = None
) -> str:
    lines = []
    if brand:
        lines.append(f"Brand: {brand}")
        lines.append("")
        
    if brand_aliases:
        lines.append("Aliases:")
        for alias in brand_aliases:
            lines.append(f"- {alias}")
        lines.append("")
        
    if campaign_type:
        lines.append("Campaign Type:")
        lines.append(campaign_type)
        lines.append("")
        
    if rules:
        lines.append("Campaign Rules:")
        lines.append(f"Reference driven campaign: {rules.get('reference_driven_campaign', 'no')}")
        lines.append(f"Brand visibility: {rules.get('brand_visibility', 'recommended')}")
        lines.append(f"Product/logo visibility: {rules.get('product_logo_visibility', 'recommended')}")
        lines.append(f"Product-only videos allowed: {rules.get('product_only_allowed', 'yes')}")
        lines.append(f"Face required: {rules.get('face_required', 'no')}")
        lines.append(f"CTA required: {rules.get('cta_required', 'no')}")
        lines.append(f"Reference style strictness: {rules.get('reference_style_strictness', 'medium')}")
        lines.append("")
        
    req_text = [p for p in required_talking_points if not _is_visual_requirement(p)]
    vis_req = [p for p in required_talking_points if _is_visual_requirement(p)]
    
    if req_text:
        lines.append("Required Talking Points (Text):")
        for pt in req_text:
            lines.append(f"- {pt}")
        lines.append("")
        
    if vis_req:
        lines.append("Visual Requirements:")
        for pt in vis_req:
            lines.append(f"- {pt}")
        lines.append("")
        
    if suggested_talking_points:
        lines.append("Suggested / Recommended Talking Points:")
        for pt in suggested_talking_points:
            lines.append(f"- {pt}")
        lines.append("")
        
    if forbidden_points:
        lines.append("Forbidden / Do Not Mention:")
        for pt in forbidden_points:
            lines.append(f"- {pt}")
        lines.append("")
        
    if publishing_channels:
        lines.append("Publishing Channels:")
        for ch in publishing_channels:
            lines.append(f"- {ch}")
        lines.append("")
        
    if cta:
        lines.append("CTA:")
        lines.append(cta)
        lines.append("")
        
    if visual_style_instructions:
        lines.append("Visual Style Instructions:")
        for pt in visual_style_instructions:
            lines.append(f"- {pt}")
        lines.append("")
        
    return "\n".join(lines).strip()


def _parse_structured_brief_to_json(structured_text: str) -> Dict[str, Any]:
    res = optimize_brief_rule_based(structured_text)
    res_processed = _post_process_brief_results(res, structured_text)
    return res_processed["campaign_brief_structured_json"]


def _classify_talking_point(pt: str, section_header: str) -> str:
    pt_lower = pt.lower()
    sec_lower = section_header.lower()
    
    mandatory_keywords = [
        "required", "must", "لازم", "يجب", 
        "ضروري", "ضرورة", "ضروره", 
        "مطلوب", "مطلوبة", "مطلوبه", "المطلوبة", "المطلوبه"
    ]
    recommended_keywords = [
        "يرجى", "يرجي", "يفضل", "ملاحظة", "ملاحظات", 
        "please", "recommended", "optional", "notes", "أو"
    ]
    
    has_mandatory_in_line = any(kw in pt_lower for kw in mandatory_keywords)
    has_recommended_in_line = any(kw in pt_lower for kw in recommended_keywords)
    has_mandatory_in_sec = any(kw in sec_lower for kw in mandatory_keywords)
    
    if has_recommended_in_line:
        if has_mandatory_in_line:
            return "required"
        return "suggested"
        
    if has_mandatory_in_line:
        return "required"
        
    if has_mandatory_in_sec:
        return "required"
        
    return "suggested"


def optimize_brief_rule_based(raw_brief: str, reference_video_path: Optional[str] = None) -> Dict[str, Any]:
    raw_brief = raw_brief or ""
    
    brand = ""
    brand_aliases = []
    official_handle = ""
    campaign_type = "Product/Brand awareness campaign"
    
    rules = {
        "reference_driven_campaign": "no",
        "brand_visibility": "recommended",
        "product_logo_visibility": "recommended",
        "product_only_allowed": "yes",
        "face_required": "no",
        "cta_required": "no",
        "reference_style_strictness": "medium"
    }
    
    required_talking_points = []
    suggested_talking_points = []
    forbidden_points = []
    publishing_channels = []
    cta = ""
    visual_style_instructions = []
    notes = []
    
    lines = [line.strip() for line in raw_brief.split("\n") if line.strip()]
    
    # 1. Parse brand name
    brand_match = re.search(r'(?i)(?:brand(?:\s*name)?|company|البراند|الماركة|اسم البراند|اسم الماركة)\s*[:|-]\s*([^\n]+)', raw_brief)
    if brand_match:
        brand = brand_match.group(1).strip()
    else:
        # Check if we can find any brand candidates using _extract_brand_candidates
        candidates = _extract_brand_candidates(raw_brief)
        # Filter out candidates that are common words or part of required points
        valid_candidates = [c for c in candidates if c.lower() not in {"campaign", "brief", "required", "brand", "product", "video"}]
        if valid_candidates:
            brand = valid_candidates[0]
            notes.append(f"Brand '{brand}' inferred from brand candidates list.")
        else:
            generic_match = re.search(r'(?:ل?تجربة|ل?زيارة|ل?تغطية|إعلان|حملة)\s+([^\s\n]+)', raw_brief)
            if generic_match:
                brand = generic_match.group(1).strip()
                brand = re.sub(r'[.,;!?☕🍰@:]', '', brand).strip()
                notes.append(f"Brand '{brand}' inferred from campaign keywords.")
            elif lines:
                first_line = lines[0]
                if len(first_line.split()) <= 3 and ":" not in first_line:
                    brand = first_line
                    notes.append(f"Brand '{brand}' inferred from the first line of the brief.")
                else:
                    words = first_line.split()
                    if words:
                        brand = words[0]
                        notes.append(f"Brand '{brand}' inferred as fallback from first word of brief.")
                    
    if brand:
        brand = re.sub(r'[\[\]\(\)*\-:]', '', brand).strip()
        
    # 2. Parse handles / mentions
    extracted_handles = _extract_handles_from_text(raw_brief)
    if extracted_handles:
        official_handle = extracted_handles[0]
        for h in extracted_handles:
            handle_no_at = h.lstrip("@")
            if h not in brand_aliases:
                brand_aliases.append(h)
            if handle_no_at not in brand_aliases:
                brand_aliases.append(handle_no_at)
        notes.append(f"Official handle '{official_handle}' extracted from brief.")

    # 3. Parse explicit aliases
    raw_aliases = _parse_aliases_from_raw_text(raw_brief)
    for alias in raw_aliases:
        if brand and alias.lower() == brand.lower():
            continue
        if alias not in brand_aliases:
            brand_aliases.append(alias)
            
    # Also add brand name variations to aliases
    if brand:
        if brand not in brand_aliases:
            brand_aliases.append(brand)
        if brand.lower() not in brand_aliases:
            brand_aliases.append(brand.lower())
        if brand.upper() not in brand_aliases:
            brand_aliases.append(brand.upper())

    # 4. Campaign Type
    if any(k in raw_brief.lower() for k in ["قهوة", "ماتشا", "حلى", "حلويات", "مقهى", "cafe", "coffee", "dessert", "desserts"]):
        campaign_type = "Cafe visit / branch experience / coffee and desserts experience"
    elif any(k in raw_brief.lower() for k in ["مطعم", "وجبة", "أكل", "مطاعم", "restaurant", "dining", "food"]):
        campaign_type = "Restaurant visit / branch experience / dining experience"
    elif any(k in raw_brief.lower() for k in ["عناية", "بشرة", "شعر", "جلد", "تجميل", "skin", "hair", "beauty", "cosmetic", "cosmetics"]):
        campaign_type = "Beauty / skincare product campaign"

    # 5. Publishing channels
    channels_detected = []
    channel_keywords = {
        "Instagram": ["instagram", "انستقرام", "الانستقرام", "انستا"],
        "TikTok": ["tiktok", "تيك توك", "تيكتوك", "تيك"],
        "Snapchat": ["snapchat", "سناب شات", "سناب"],
        "YouTube": ["youtube", "اليوتيوب", "يوتيوب"]
    }
    for chan, keywords in channel_keywords.items():
        if any(k in raw_brief.lower() for k in keywords):
            channels_detected.append(chan)
            
    if channels_detected:
        publishing_channels = channels_detected
    else:
        publishing_channels = ["Instagram", "TikTok", "Snapchat"]

    # 6. Campaign Rules parsing
    struct_rules = _parse_rules_from_structured_brief(raw_brief)
    if struct_rules:
        rules.update(struct_rules)
    else:
        if reference_video_path or any(k in raw_brief.lower() for k in ["reference video", "reference driven", "reference-driven", "match reference", "similar to reference", "like the reference", "فيديو مرجعي", "المقطع المرجعي", "فيديو المقارنة", "فيديو مرجع", "مثل الفيديو المرجعي", "same as reference"]):
            rules["reference_driven_campaign"] = "yes"
            
        if any(k in raw_brief.lower() for k in ["must show face", "face required", "ظهور الوجه", "يجب ظهورك", "لازم تظهر", "لازم تظهري", "ظهور المؤثر"]):
            rules["face_required"] = "yes"
            rules["product_only_allowed"] = "no"
            
        if _brief_requires_cta(raw_brief):
            rules["cta_required"] = "yes"
        else:
            rules["cta_required"] = "no"
            
        if any(k in raw_brief.lower() for k in ["logo required", "brand logo required", "شعار البراند إلزامي", "يجب إبراز اللوحة"]):
            rules["brand_visibility"] = "required"
            
        if any(k in raw_brief.lower() for k in ["strict", "دقيق", "تطابق تام", "بشكل متطابق", "high strictness", "strict match"]):
            rules["reference_style_strictness"] = "high"
        elif any(k in raw_brief.lower() for k in ["flexible", "low strictness", "مرن", "تسهيل"]):
            rules["reference_style_strictness"] = "low"

    # 7. Required Talking Points & Forbidden Points
    current_section = "general"
    current_section_header = ""
    for line in raw_brief.split("\n"):
        line_strip = line.strip()
        if not line_strip:
            continue
            
        line_lower = line_strip.lower()
        if any(k in line_lower for k in ["عدم ذكر", "ممنوع ذكر", "تجنب ذكر", "forbidden", "avoid", "do not mention", "do not say", "لا تذكر"]):
            current_section = "forbidden"
            current_section_header = line_strip
            header_text = re.sub(r'(?i)(?:forbidden|avoid|do not mention|do not say|عدم ذكر|ممنوع ذكر|تجنب ذكر|لا تذكر)\s*[:|-]?\s*', '', line_strip).strip()
            
            boundary_match = re.split(r'[\.!\?;\u061f]+', header_text, maxsplit=1)
            forbidden_part = boundary_match[0].strip()
            
            if forbidden_part and forbidden_part not in ["", "الآتي", "الاتي", "الاتي بطريقتك"]:
                _process_forbidden_line(forbidden_part, forbidden_points)
            continue
        elif any(k in line_lower for k in ["يرجى ذكر", "يرجي ذكر", "لازم تذكر", "تكلم عن", "وضح", "تغطية", "إبراز", "صوّر", "تصوير", "ركز على", "required points", "talking points", "must mention", "key messages", "النقاط المطلوبة", "visual requirements", "required talking points"]):
            current_section = "required"
            current_section_header = line_strip
            header_text = re.sub(r'(?i)(?:required points|talking points|must mention|key messages|النقاط المطلوبة|يرجى ذكر|يرجي ذكر|لازم تذكر|تكلم عن|وضح|تغطية|إبراز|صوّر|تصوير|ركز على|visual requirements|required talking points)\s*[:|-]?\s*', '', line_strip).strip()
            
            boundary_match = re.split(r'[\.!\?;\u061f]+', header_text, maxsplit=1)
            req_part = boundary_match[0].strip()
            
            if req_part and req_part not in ["", "الآتي", "الاتي", "الاتي بطريقتك"]:
                tp_type = _classify_talking_point(req_part, current_section_header)
                if tp_type == "required":
                    required_talking_points.append(req_part)
                else:
                    suggested_talking_points.append(req_part)
            continue
            
        is_bullet = False
        bullet_text = line_strip
        bullet_match = re.match(r'^\s*[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•]\s*(.*)', line_strip)
        num_match = re.match(r'^\s*\d+[\.\)]\s*(.*)', line_strip)
        if bullet_match:
            is_bullet = True
            bullet_text = bullet_match.group(1).strip()
        elif num_match:
            is_bullet = True
            bullet_text = num_match.group(1).strip()
            
        if is_bullet:
            if current_section == "forbidden":
                _process_forbidden_line(bullet_text, forbidden_points)
            elif current_section == "required":
                tp_type = _classify_talking_point(bullet_text, current_section_header)
                if tp_type == "required":
                    required_talking_points.append(bullet_text)
                else:
                    suggested_talking_points.append(bullet_text)
            else:
                if any(k in bullet_text for k in ["عدم ذكر", "لا تذكر", "ممنوع", "تجنب", "don't mention", "do not mention", "don't say", "do not say"]):
                    cleaned = re.sub(r'^(?:عدم ذكر|لا تذكر|ممنوع|تجنب|don\'t mention|do not mention|don\'t say|do not say)\s*[:|-]?\s*', '', bullet_text).strip()
                    _process_forbidden_line(cleaned, forbidden_points)
                else:
                    tp_type = _classify_talking_point(bullet_text, current_section_header)
                    if tp_type == "required":
                        required_talking_points.append(bullet_text)
                    else:
                        suggested_talking_points.append(bullet_text)
        else:
            if current_section == "forbidden":
                _process_forbidden_line(line_strip, forbidden_points)
            elif current_section == "required":
                if len(line_strip.split()) > 2:
                    tp_type = _classify_talking_point(line_strip, current_section_header)
                    if tp_type == "required":
                        required_talking_points.append(line_strip)
                    else:
                        suggested_talking_points.append(line_strip)

    # Filter and clean talking points and forbidden points to remove noise
    required_talking_points = _clean_required_talking_points(required_talking_points, publishing_channels)
    required_talking_points = _dedup_list(required_talking_points)
    suggested_talking_points = _clean_required_talking_points(suggested_talking_points, publishing_channels)
    suggested_talking_points = _dedup_list(suggested_talking_points)
    
    cleaned_forb = []
    for f in forbidden_points:
        f_strip = f.strip()
        if not f_strip:
            continue
        if f_strip.lower() in ["no", "yes", "none", "null", "true", "false", "لا", "نعم"]:
            continue
        if re.match(r'^[\-\*\u2022\+\u2023\u25e6\u2043\u2055\u224b~•,\s\.]+$', f_strip):
            continue
        if f_strip not in cleaned_forb:
            cleaned_forb.append(f_strip)
    forbidden_points = cleaned_forb
    
    forbidden_points = _dedup_list(forbidden_points)
    
    # 8. CTA
    cta_match = re.search(r'(?i)(?:cta|call to action|رابط البايو|كود الخصم)\s*[:|-]\s*([^\n]+)', raw_brief)
    if cta_match:
        cta = cta_match.group(1).strip()
    else:
        for tp in required_talking_points + suggested_talking_points:
            if any(k in tp.lower() for k in ["رابط في البايو", "link in bio", "كود الخصم", "استخدم الكود", "coupon code"]):
                cta = tp
                break

    # 9. Visual Style instructions
    visual_keywords = ["تصوير", "ديكور", "إضاءة", "اللوحة", "شكل", "المكان", "شعار", "ديكورات", "أجواء", "lighting", "visual", "look", "atmosphere", "shoot", "decor", "logo", "exterior"]
    for line in lines:
        if any(k in line.lower() for k in visual_keywords):
            visual_style_instructions.append(line)
            
    required_talking_points = [x for x in required_talking_points if x]
    suggested_talking_points = [x for x in suggested_talking_points if x]
    forbidden_points = [x for x in forbidden_points if x]
    visual_style_instructions = [x for x in visual_style_instructions if x]
    
    if not required_talking_points and not suggested_talking_points and lines:
        for line in lines:
            if len(line.split()) > 3 and not any(h in line.lower() for h in ["brand:", "aliases:", "rules:", "channels:", "publishing:"]):
                if not any(sh in line.lower() for sh in ["required talking points:", "forbidden:", "publishing channels:", "campaign type:", "campaign rules:", "face required:", "cta required:"]):
                    tp_type = _classify_talking_point(line, "")
                    if tp_type == "required":
                        required_talking_points.append(line)
                    else:
                        suggested_talking_points.append(line)
        required_talking_points = _clean_required_talking_points(required_talking_points, publishing_channels)
        required_talking_points = _dedup_list(required_talking_points)
        suggested_talking_points = _clean_required_talking_points(suggested_talking_points, publishing_channels)
        suggested_talking_points = _dedup_list(suggested_talking_points)
        
    structured_brief_text = _format_structured_brief_text(
        brand, brand_aliases, campaign_type, rules, required_talking_points, forbidden_points, publishing_channels, cta, visual_style_instructions, suggested_talking_points
    )
    
    structured_json = {
        "brand": brand,
        "brand_aliases": brand_aliases,
        "official_handle": official_handle,
        "campaign_type": campaign_type,
        "campaign_rules": rules,
        "required_talking_points": required_talking_points,
        "suggested_talking_points": suggested_talking_points,
        "forbidden_points": forbidden_points,
        "publishing_channels": publishing_channels,
        "cta": cta,
        "visual_style_instructions": visual_style_instructions
    }
    
    return {
        "campaign_brief_raw": raw_brief,
        "campaign_brief_structured": structured_brief_text,
        "campaign_brief_structured_json": structured_json,
        "brief_optimization_notes": "; ".join(notes) if notes else "Brief optimized using rule-based parser."
    }



def optimize_brief_gemini(raw_brief: str) -> Dict[str, Any]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
        
    import httpx
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    
    prompt = f"""
You are an expert campaign analyst. Optimize the following raw campaign brief into a clean, structured JSON object designed for automated evaluation.
Do not invent requirements. If a field is not specified, leave it as default or empty.

Raw Brief:
\"\"\"
{raw_brief}
\"\"\"

The JSON object must strictly match this schema:
{{
  "brand": "Canonical brand name (string)",
  "brand_aliases": ["List of spelling variations, aliases, and official handles found (array of strings)"],
  "official_handle": "The official campaign username/handle if mentioned, e.g., @handle (string)",
  "campaign_type": "Campaign category like Cafe/Restaurant visit or general Product campaign (string)",
  "campaign_rules": {{
    "reference_driven_campaign": "yes" or "no" (string, default "no"),
    "brand_visibility": "required" or "recommended" or "optional" (string, default "recommended"),
    "product_logo_visibility": "required" or "recommended" or "optional" (string, default "recommended"),
    "product_only_allowed": "yes" or "no" (string, default "yes"),
    "face_required": "yes" or "no" (string, default "no"),
    "cta_required": "yes" or "no" (string, default "no"),
    "reference_style_strictness": "high" or "medium" or "low" (string, default "medium")
  }},
  "required_talking_points": ["List of key points that MUST be mentioned, i.e. containing mandatory keywords like required, must, لازم, يجب, ضروري (array of strings)"],
  "suggested_talking_points": ["List of suggested/recommended points that are NOT strictly mandatory, e.g. starting with polite requests/notes like يرجى, please, recommended, notes, ملاحظات (array of strings)"],
  "forbidden_points": ["List of things that MUST NOT be mentioned. Format each as: 'لا تذكر ...' or 'عدم ذكر ...' (array of strings)"],
  "publishing_channels": ["Publishing networks, e.g., Instagram, TikTok, Snapchat (array of strings)"],
  "cta": "Explicit CTA required (string, empty if none)",
  "visual_style_instructions": ["List of visual requirements like Decor, Exterior, Pacing, etc. (array of strings)"]
}}

Return ONLY the raw JSON object. Do not wrap it in markdown code blocks or add any additional text.
"""
    
    payload = {
        "contents": [{
            "parts": [{
                "text": prompt
            }]
        }],
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }
    
    headers = {
        "Content-Type": "application/json"
    }
    
    with httpx.Client(timeout=15.0) as client:
        response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
    result_json = response.json()
    candidates = result_json.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini API returned no candidates.")
    
    content = candidates[0].get("content", {})
    parts = content.get("parts", [])
    if not parts:
        raise ValueError("Gemini API candidate content has no parts.")
        
    json_text = parts[0].get("text", "").strip()
    if json_text.startswith("```"):
        lines = json_text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        json_text = "\n".join(lines).strip()
        
    parsed_json = json.loads(json_text)
    
    required_keys = ["brand", "brand_aliases", "official_handle", "campaign_type", "campaign_rules", 
                     "required_talking_points", "forbidden_points", "publishing_channels", "cta", "visual_style_instructions"]
    for key in required_keys:
        if key not in parsed_json:
            raise KeyError(f"Missing required field in Gemini JSON output: {key}")
            
    required_rule_keys = ["reference_driven_campaign", "brand_visibility", "product_logo_visibility", 
                          "product_only_allowed", "face_required", "cta_required", "reference_style_strictness"]
    rules_dict = parsed_json["campaign_rules"]
    if not isinstance(rules_dict, dict):
        raise TypeError("campaign_rules must be a dictionary")
    for rkey in required_rule_keys:
        if rkey not in rules_dict:
            raise KeyError(f"Missing required rule field in Gemini JSON output: {rkey}")
            
    raw_aliases = parsed_json.get("brand_aliases", [])
    if not isinstance(raw_aliases, list):
        raw_aliases = []
    normalized_aliases = []
    
    official_handle = parsed_json.get("official_handle", "").strip()
    if official_handle:
        official_handle = _normalize_reversed_handle(official_handle)
        parsed_json["official_handle"] = official_handle
        
    for alias in raw_aliases:
        alias = str(alias).strip()
        if not alias:
            continue
        norm_alias = _normalize_reversed_handle(alias)
        if norm_alias not in normalized_aliases:
            normalized_aliases.append(norm_alias)
        if norm_alias.startswith("@"):
            no_at = norm_alias[1:]
            if no_at not in normalized_aliases:
                normalized_aliases.append(no_at)
                
    if official_handle:
        if official_handle not in normalized_aliases:
            normalized_aliases.append(official_handle)
        no_at = official_handle[1:] if official_handle.startswith("@") else official_handle
        if no_at not in normalized_aliases:
            normalized_aliases.append(no_at)
            
    parsed_json["brand_aliases"] = normalized_aliases
    
    suggested_pts = parsed_json.get("suggested_talking_points", [])
    
    structured_text = _format_structured_brief_text(
        parsed_json["brand"],
        parsed_json["brand_aliases"],
        parsed_json["campaign_type"],
        parsed_json["campaign_rules"],
        parsed_json["required_talking_points"],
        parsed_json["forbidden_points"],
        parsed_json["publishing_channels"],
        parsed_json["cta"],
        parsed_json["visual_style_instructions"],
        suggested_pts
    )
    
    return {
        "campaign_brief_raw": raw_brief,
        "campaign_brief_structured": structured_text,
        "campaign_brief_structured_json": parsed_json,
        "brief_optimizer_engine": "gemini",
        "brief_optimizer_llm_used": True,
        "brief_optimizer_llm_provider": "gemini",
        "brief_optimizer_fallback_used": False,
        "brief_optimizer_error": "",
        "brief_optimization_notes": "Brief optimized successfully using Gemini LLM."
    }


def _post_process_brief_results(res: Dict[str, Any], raw_brief: str) -> Dict[str, Any]:
    structured_json = res.get("campaign_brief_structured_json", {})
    brand = structured_json.get("brand", "").strip()
    
    # Clean up brand
    if brand:
        brand = re.sub(r'[\[\]\(\)*\-:]', '', brand).strip()
        structured_json["brand"] = brand

    official_handle = structured_json.get("official_handle", "").strip()
    if official_handle:
        if official_handle.endswith("@"):
            official_handle = "@" + official_handle[:-1]
        if not official_handle.startswith("@"):
            official_handle = "@" + official_handle
        structured_json["official_handle"] = official_handle
        
    all_extracted_handles = _extract_handles_from_text(raw_brief)
    if all_extracted_handles:
        if not official_handle:
            official_handle = all_extracted_handles[0]
            structured_json["official_handle"] = official_handle
            
    # Clean up brand aliases
    raw_aliases = structured_json.get("brand_aliases", [])
    brief_raw_aliases = _parse_aliases_from_raw_text(raw_brief)
    combined_raw_aliases = list(raw_aliases)
    for a in brief_raw_aliases + all_extracted_handles:
        if a not in combined_raw_aliases:
            combined_raw_aliases.append(a)
            
    clean_aliases = []
    for alias in combined_raw_aliases:
        alias_str = str(alias).strip()
        if alias_str.endswith("@"):
            alias_str = "@" + alias_str[:-1]
        
        if not alias_str:
            continue
        has_alnum = any(c.isalnum() for c in alias_str)
        if not has_alnum:
            continue
        if alias_str in ("-", "--", "---", ".", "...", "*", "_", "@"):
            continue
            
        is_handle = alias_str.startswith("@")
        if not is_handle:
            if any(h.lower() == "@" + alias_str.lower() or h.lower() == alias_str.lower() for h in all_extracted_handles):
                is_handle = True
                
        if brand and alias_str == brand and not is_handle:
            continue
            
        if alias_str not in clean_aliases:
            clean_aliases.append(alias_str)
            
        if alias_str.startswith("@"):
            no_at = alias_str[1:]
            if no_at not in clean_aliases:
                clean_aliases.append(no_at)
                
    for h in all_extracted_handles:
        h_norm = h
        if h_norm.endswith("@"):
            h_norm = "@" + h_norm[:-1]
        if not h_norm.startswith("@"):
            h_norm = "@" + h_norm
        
        if h_norm not in clean_aliases:
            clean_aliases.append(h_norm)
        no_at = h_norm[1:]
        if no_at not in clean_aliases:
            clean_aliases.append(no_at)
            
    # FIX 6: Derive brand aliases from handle
    derived_aliases_from_handle = []
    if official_handle:
        handle_clean = official_handle.lstrip("@")
        if handle_clean:
            derived_aliases_from_handle.append(official_handle)
            derived_aliases_from_handle.append(handle_clean)
            
            # Extract base Latin name
            base_latin = handle_clean
            if base_latin.endswith("_sa"):
                base_latin = base_latin[:-3]
            elif base_latin.endswith("sa"):
                base_latin = base_latin[:-2]
            
            base_latin = base_latin.strip("_")
            if base_latin and base_latin not in derived_aliases_from_handle:
                derived_aliases_from_handle.append(base_latin)
                derived_aliases_from_handle.append(base_latin.capitalize())
            
            # Explicit Dopamine/Dopeamine handling (typos/transliterations)
            if "dopeamine" in base_latin.lower() or "dopamine" in base_latin.lower():
                for var in ["dopeamine", "dopamine", "Dopeamine", "Dopamine"]:
                    if var not in derived_aliases_from_handle:
                        derived_aliases_from_handle.append(var)
                        
    for da in derived_aliases_from_handle:
        if da not in clean_aliases:
            clean_aliases.append(da)
            
    # Explicit Dopamine / دوبامين handling (both Arabic & Latin variants)
    is_dopamine_campaign = False
    if brand:
        brand_norm = _normalize_arabic_text(brand).strip()
        if brand_norm in ("دوبامين", "الدوبامين", "دوبمين", "دوبامن", "دوبامبن", "dopamine", "dopeamine"):
            is_dopamine_campaign = True
    if not is_dopamine_campaign:
        for a in clean_aliases:
            a_norm = _normalize_arabic_text(a).lower()
            if a_norm in ("دوبامين", "الدوبامين", "دوبمين", "دوبامن", "دوبامبن") or "dopeamine" in a.lower() or "dopamine" in a.lower():
                is_dopamine_campaign = True
                break
                
    if is_dopamine_campaign:
        dopamine_vars = [
            "دوبامين", "الدوبامين", "دوبمين", "دوبامن", "دوبامبن",
            "dopeamine", "dopamine", "Dopeamine", "Dopamine",
            "@dopeamine_sa", "dopeamine_sa"
        ]
        for var in dopamine_vars:
            if var not in clean_aliases:
                clean_aliases.append(var)
                 
    # Extra check for forbidden claims spelling corrections using _clean_single_forbidden_claim
    raw_forbid = structured_json.get("forbidden_points", [])
    cleaned_forbid = []
    for f in raw_forbid:
        for clean_p in _clean_single_forbidden_claim(f):
            if clean_p not in cleaned_forbid:
                cleaned_forbid.append(clean_p)
    structured_json["forbidden_points"] = cleaned_forbid

    structured_json["brand_aliases"] = clean_aliases
    
    # Clean suggested talking points
    raw_sug = structured_json.get("suggested_talking_points", [])
    cleaned_sug = []
    for s in raw_sug:
        s_clean = s.strip().strip('"\' ')
        if s_clean and s_clean not in cleaned_sug:
            cleaned_sug.append(s_clean)
    structured_json["suggested_talking_points"] = cleaned_sug

    # Rule Consistency Validation (Fix 3)
    raw_cta_required = _brief_requires_cta(raw_brief)
    campaign_rules = structured_json.get("campaign_rules", {})
    struct_cta_required_str = campaign_rules.get("cta_required", "no")
    struct_cta_required = (struct_cta_required_str == "yes")
    
    if raw_cta_required != struct_cta_required:
        resolved_cta_required = raw_cta_required
        campaign_rules["cta_required"] = "yes" if resolved_cta_required else "no"
        structured_json["campaign_rules"] = campaign_rules
    
    # Classify required talking points
    req_pts = structured_json.get("required_talking_points", [])
    structured_json["required_talking_points_text"] = [p for p in req_pts if not _is_visual_requirement(p)]
    structured_json["visual_requirements"] = [p for p in req_pts if _is_visual_requirement(p) and not _is_section_header(p)]
    
    # FIX 3: Derive visual requirements from visual_style_instructions and suggested talking points
    if not structured_json["visual_requirements"]:
        derived_vis = []
        for inst in structured_json.get("visual_style_instructions", []):
            inst_clean = inst.strip()
            if inst_clean and not _is_section_header(inst_clean) and inst_clean not in derived_vis:
                derived_vis.append(inst_clean)
        
        # Include suggested talking points that contain visual keywords
        visual_kws = ["تصوير", "تغطية", "إبراز", "إظهار", "أجواء", "ديكور", "إضاءة", "إضاءه", "فرع", "قهوة", "قهوه", "حلويات", "حلى", "المنيو", "التفاصيل", "المكان", "الشعار"]
        for pt in structured_json.get("suggested_talking_points", []):
            pt_clean = pt.strip()
            if pt_clean and not _is_section_header(pt_clean):
                pt_norm = _normalize_text(pt_clean)
                if any(kw in pt_clean or kw in pt_norm for kw in visual_kws):
                    if pt_clean not in derived_vis:
                        derived_vis.append(pt_clean)
                    
        structured_json["visual_requirements"] = derived_vis
    else:
        # Filter existing visual requirements as well
        structured_json["visual_requirements"] = [p for p in structured_json["visual_requirements"] if not _is_section_header(p)]
    
    res["campaign_brief_structured_json"] = structured_json
    
    res["campaign_brief_structured"] = _format_structured_brief_text(
        brand=structured_json.get("brand", ""),
        brand_aliases=structured_json.get("brand_aliases", []),
        campaign_type=structured_json.get("campaign_type", ""),
        rules=structured_json.get("campaign_rules", {}),
        required_talking_points=structured_json.get("required_talking_points", []),
        forbidden_points=structured_json.get("forbidden_points", []),
        publishing_channels=structured_json.get("publishing_channels", []),
        cta=structured_json.get("cta", ""),
        visual_style_instructions=structured_json.get("visual_style_instructions", []),
        suggested_talking_points=structured_json.get("suggested_talking_points", [])
    )
    return res



def optimize_brief(raw_brief: str, reference_video_path: Optional[str] = None) -> Dict[str, Any]:
    raw_brief = raw_brief or ""
    
    use_llm = os.environ.get("SMART_BRIEF_USE_LLM", "").lower() == "true"
    engine = os.environ.get("SMART_BRIEF_OPTIMIZER_ENGINE", "").lower()
    api_key = os.environ.get("GEMINI_API_KEY", "")
    
    if use_llm and engine == "gemini" and api_key:
        try:
            res = optimize_brief_gemini(raw_brief)
            return _post_process_brief_results(res, raw_brief)
        except Exception as exc:
            err_msg = str(exc)
            fallback_res = optimize_brief_rule_based(raw_brief, reference_video_path)
            fallback_res["brief_optimizer_engine"] = "rule_based"
            fallback_res["brief_optimizer_llm_used"] = True
            fallback_res["brief_optimizer_llm_provider"] = "gemini"
            fallback_res["brief_optimizer_fallback_used"] = True
            fallback_res["brief_optimizer_error"] = err_msg
            fallback_res["brief_optimization_notes"] = f"Gemini optimization failed, fell back to Rule-based parser. Gemini error: {err_msg}"
            return _post_process_brief_results(fallback_res, raw_brief)
            
    res = optimize_brief_rule_based(raw_brief, reference_video_path)
    res["brief_optimizer_engine"] = "rule_based"
    res["brief_optimizer_llm_used"] = False
    res["brief_optimizer_llm_provider"] = ""
    res["brief_optimizer_fallback_used"] = False
    res["brief_optimizer_error"] = ""
    return _post_process_brief_results(res, raw_brief)

