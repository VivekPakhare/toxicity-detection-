"""Rule-based Hinglish noise detectors operating on cleaned and raw text.

All detectors return `(fired: bool, spans: list[str])` except `detect_all`,
which returns a dictionary of results per detector.
"""

from __future__ import annotations

import pathlib
import re
from functools import lru_cache

import yaml

from src.data.text_utils import DEVANAGARI_RE, LATIN_RE, clean_for_flags

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPELLING_VARIANTS_PATH = ROOT / "configs" / "spelling_variants.yaml"

# Alphabetic word >=3 letters containing >=3 identical consecutive letters.
ELONGATION_RE = re.compile(r"\b(?=[A-Za-z]{3,}\b)[A-Za-z]*([A-Za-z])\1{2,}[A-Za-z]*\b")

# Masking: internal mask symbol (*, #, •) between letters, or short censored stem like m**, c***, chu**.
MASK_SHORT_STEM_RE = re.compile(r"^[A-Za-z]{1,3}\*+$|^\*+[A-Za-z]{1,2}$")

# Leet: only @, $, or digits 0, 1, 3, 4, 5, 7 between letters; no 2+ digit runs or alternating handle patterns.
LEET_CORE_RE = re.compile(r"^[A-Za-z]+[013457@$]+[A-Za-z013457@$]*$")
LEET_BETWEEN_RE = re.compile(r"[A-Za-z][013457@$][A-Za-z013457@$]*[A-Za-z]")
LEET_MULTI_DIGIT_RE = re.compile(r"\d{2,}")
LEET_ALTERNATING_RE = re.compile(r"(?:[A-Za-z]+\d+[A-Za-z]+\d+|\d+[A-Za-z]+\d+)")
LEET_TRANS = str.maketrans({"@": "a", "$": "s", "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)$", re.IGNORECASE)

# Missing space: letters + [! ? . ,] + letters; exclude emails, domains, and dot-abbreviations (a.m., e.g.).
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
DOMAIN_RE = re.compile(r"\b[A-Za-z0-9-]+\.(?:com|in|org|net|edu|gov|co|io|uk|ly)\b", re.IGNORECASE)
DOT_ABBR_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}[A-Za-z]?\b")
MISSING_SPACE_RE = re.compile(r"\b(?:[A-Za-z]{2,}[!?.,][A-Za-z]+|[A-Za-z]+[!?.,][A-Za-z]{2,})\b")

REPEATED_PUNCT_RE = re.compile(r"!{3,}|\?{3,}|\.{4,}")
ALLCAPS_RE = re.compile(r"\b[A-Z]{4,}\b")
ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")

_EMOJI_RANGE = (
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF"
    "\U00002700-\U000027BF"
    "\U00002300-\U000023FF"
    "\U00002B50\U00002B55\U0000203C\U00002049"
)
EMOJI_RE = re.compile(f"[{_EMOJI_RANGE}]+", re.UNICODE)
EMOJI_GLUED_RE = re.compile(
    rf"(?:[A-Za-z\u0900-\u097F][{_EMOJI_RANGE}]+|[{_EMOJI_RANGE}]+[A-Za-z\u0900-\u097F])",
    re.UNICODE,
)

ANGLE_TAG_RE = re.compile(r"<([a-zA-Z0-9_]+)>")
HIFOX_EMOJI_TAGS = {
    "laugh",
    "sad",
    "anger",
    "request",
    "doubt",
    "emphasis",
    "face",
    "approval",
    "flag",
    "point",
    "symbol",
    "love",
    "neutral",
    "shock",
    "disapproval",
    "celebrate",
}
STRUCTURAL_TAGS = {"user"}

ABUSE_ABBREVS = {"bc", "mc", "bsdk", "mkc", "bkl"}


@lru_cache(maxsize=1)
def load_spelling_variants(path: pathlib.Path = SPELLING_VARIANTS_PATH) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Load canonical -> variants mapping and non-canonical variant -> canonical lookup."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    canon_map: dict[str, list[str]] = {k.lower(): [f.lower() for f in v] for k, v in data.items()}
    non_canon: dict[str, str] = {}
    for canon, forms in canon_map.items():
        for form in forms[1:]:
            non_canon[form] = canon
    return canon_map, non_canon


def _strip_outer_punct(tok: str) -> str:
    """Strip common sentence punctuation from token edges without removing * or leet symbols."""
    return tok.strip(".,;:!?\"'()[]{}-~")


def detect_elongation(cleaned: str) -> tuple[bool, list[str]]:
    """Detect >=3 consecutive identical letters in an alphabetic word of >=3 letters."""
    spans = [m.group(0) for m in ELONGATION_RE.finditer(cleaned)]
    return bool(spans), spans


def detect_masking(cleaned: str) -> tuple[bool, list[str]]:
    """Detect letters mixed with * or mask symbols inside a word, ignoring *emphasis*."""
    spans: list[str] = []
    for raw_tok in cleaned.split():
        tok = _strip_outer_punct(raw_tok)
        if not tok or not re.search(r"[A-Za-z]", tok):
            continue
        if (tok.startswith("*") and tok.endswith("*") and "*" not in tok[1:-1]) or (
            tok.startswith("**") and tok.endswith("**") and "*" not in tok[2:-2]
        ):
            continue
        if ("*" in tok or "#" in tok or "•" in tok) and (
            re.search(r"[A-Za-z][*#•]+[A-Za-z]", tok) or MASK_SHORT_STEM_RE.match(tok)
        ):
            spans.append(tok)
    return bool(spans), spans


def detect_leet(cleaned: str, vocab: set[str] | None = None) -> tuple[bool, list[str]]:
    """Detect @ $ 0 1 3 4 5 7 between letters, excluding multi-digits, 24x7-like runs, and optionally checking vocab."""
    spans: list[str] = []
    for raw_tok in cleaned.split():
        tok = _strip_outer_punct(raw_tok)
        if not tok or ORDINAL_RE.match(tok):
            continue
        if LEET_MULTI_DIGIT_RE.search(tok) or LEET_ALTERNATING_RE.search(tok):
            continue
        if LEET_CORE_RE.match(tok) and LEET_BETWEEN_RE.search(tok):
            mapped = tok.lower().translate(LEET_TRANS)
            if not (mapped.isalpha() and len(mapped) >= 3):
                continue
            if vocab is not None and mapped not in vocab:
                continue
            spans.append(tok)
    return bool(spans), spans


def detect_missing_space(cleaned: str) -> tuple[bool, list[str]]:
    """Detect letters + [! ? . ,] + letters with no space, excluding emails, domains, and abbreviations."""
    s = EMAIL_RE.sub(" ", cleaned)
    s = DOMAIN_RE.sub(" ", s)
    s = DOT_ABBR_RE.sub(" ", s)
    spans = MISSING_SPACE_RE.findall(s)
    return bool(spans), spans


def detect_script_mix(cleaned: str) -> tuple[bool, list[str]]:
    """Detect Devanagari script plus at least 2 Latin letters in the same text."""
    dev = DEVANAGARI_RE.findall(cleaned)
    lat = LATIN_RE.findall(cleaned)
    if dev and len(lat) >= 2:
        return True, [f"dev={len(dev)},lat={len(lat)}"]
    return False, []


def detect_repeated_punct(cleaned: str) -> tuple[bool, list[str]]:
    """Detect 3+ ! or ?, or 4+ dots."""
    spans = [m.group(0) for m in REPEATED_PUNCT_RE.finditer(cleaned)]
    return bool(spans), spans


def detect_allcaps(cleaned: str) -> tuple[bool, list[str]]:
    """Detect all-uppercase alphabetic words of at least 4 letters."""
    spans = ALLCAPS_RE.findall(cleaned)
    return bool(spans), spans


def detect_emoji(raw_text: str) -> tuple[bool, list[str]]:
    """Detect Unicode emoji sequences in raw text."""
    spans = EMOJI_RE.findall(raw_text)
    return bool(spans), spans


def detect_emoji_tag(raw_text: str) -> tuple[bool, list[str]]:
    """Detect only the 16 known HiFoX emoji placeholder tags in raw text."""
    spans = [f"<{m.group(1).lower()}>" for m in ANGLE_TAG_RE.finditer(raw_text) if m.group(1).lower() in HIFOX_EMOJI_TAGS]
    return bool(spans), spans


def detect_other_tag(raw_text: str) -> tuple[bool, list[str]]:
    """Detect non-HiFoX-emoji <tag> tokens in raw text (excluding <user>)."""
    spans = [
        f"<{m.group(1).lower()}>"
        for m in ANGLE_TAG_RE.finditer(raw_text)
        if m.group(1).lower() not in HIFOX_EMOJI_TAGS and m.group(1).lower() not in STRUCTURAL_TAGS
    ]
    return bool(spans), spans


def detect_emoji_glued(raw_text: str) -> tuple[bool, list[str]]:
    """Detect an emoji directly attached to a Latin or Devanagari letter without whitespace."""
    spans = EMOJI_GLUED_RE.findall(raw_text)
    return bool(spans), spans


def detect_spelling_variant(cleaned: str) -> tuple[bool, list[str]]:
    """Detect non-canonical Hinglish spelling variants defined in configs/spelling_variants.yaml."""
    _, non_canon = load_spelling_variants()
    spans = [tok.lower() for tok in ALPHA_TOKEN_RE.findall(cleaned) if tok.lower() in non_canon]
    return bool(spans), spans


def detect_abuse_abbrev(cleaned: str) -> tuple[bool, list[str]]:
    """Detect common Hinglish abusive abbreviations {bc, mc, bsdk, mkc, bkl}."""
    spans = [tok.lower() for tok in ALPHA_TOKEN_RE.findall(cleaned) if tok.lower() in ABUSE_ABBREVS]
    return bool(spans), spans


def detect_all(raw_text: str, leet_vocab: set[str] | None = None) -> dict[str, tuple[bool, list[str]]]:
    """Run all noise detectors on raw text and its cleaned copy (via clean_for_flags)."""
    cleaned = clean_for_flags(raw_text)
    return {
        "elongation": detect_elongation(cleaned),
        "masking": detect_masking(cleaned),
        "leet": detect_leet(cleaned, vocab=leet_vocab),
        "missing_space": detect_missing_space(cleaned),
        "script_mix": detect_script_mix(cleaned),
        "repeated_punct": detect_repeated_punct(cleaned),
        "allcaps": detect_allcaps(cleaned),
        "emoji": detect_emoji(raw_text),
        "emoji_tag": detect_emoji_tag(raw_text),
        "other_tag": detect_other_tag(raw_text),
        "emoji_glued": detect_emoji_glued(raw_text),
        "spelling_variant": detect_spelling_variant(cleaned),
        "abuse_abbrev": detect_abuse_abbrev(cleaned),
    }
