"""Shared text cleaning, normalization, script detection, and heuristic language flags."""

from __future__ import annotations

import pathlib
import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<!\w)@\w+", re.UNICODE)
HASHTAG_RE = re.compile(r"#\w+", re.UNICODE)
TAG_TOKEN_RE = re.compile(r"<[a-zA-Z0-9_]+>")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")
ALPHA_WORD_RE = re.compile(r"[a-z]+")
MULTI_WS_RE = re.compile(r"\s+")


def load_word_list(path: pathlib.Path) -> set[str]:
    """Load lowercase cue words from a newline-delimited file."""
    words = path.read_text(encoding="utf-8").splitlines()
    return {w.strip().lower() for w in words if w.strip()}


def clean_for_flags(text: str) -> str:
    """Clean a copy of text for length, script, and lang_flag checks (never modifies raw text)."""
    s = URL_RE.sub(" ", text)
    s = HANDLE_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = TAG_TOKEN_RE.sub(" ", s)
    return MULTI_WS_RE.sub(" ", s).strip()


def normalize_for_dedup(text: str, strip_social: bool = False) -> str:
    """Normalize text for duplicate/conflict/overlap checks (lowercase, strip punctuation)."""
    s = str(text)
    if strip_social:
        s = URL_RE.sub(" ", s)
        s = HANDLE_RE.sub(" ", s)
        s = TAG_TOKEN_RE.sub(" ", s)
    s = s.lower()
    s = "".join(ch if not unicodedata.category(ch).startswith("P") else " " for ch in s)
    return MULTI_WS_RE.sub(" ", s).strip()


def detect_script(cleaned: str) -> str:
    """Classify script into devanagari, roman, mixed (Devanagari + >=2 Latin letters), or none."""
    dev_count = len(DEVANAGARI_RE.findall(cleaned))
    lat_count = len(LATIN_RE.findall(cleaned))
    if dev_count > 0 and lat_count >= 2:
        return "mixed"
    if dev_count > 0:
        return "devanagari"
    if lat_count > 0:
        return "roman"
    return "none"


def compute_text_flags(text: str, hindi_words: set[str]) -> dict[str, object]:
    """Compute length, script, and heuristic lang_flag on a cleaned copy of text."""
    cleaned = clean_for_flags(str(text))
    words = cleaned.split()
    n_words = len(words)
    n_chars = len(cleaned)
    is_empty = n_chars == 0
    script = detect_script(cleaned)

    if script in ("devanagari", "mixed"):
        lang_flag = "devanagari_or_mixed"
    elif script == "none":
        lang_flag = "no_letters"
    else:
        tokens = set(ALPHA_WORD_RE.findall(cleaned.lower()))
        matches = len(tokens & hindi_words)
        if matches >= 2:
            lang_flag = "roman_hinglish"
        elif matches == 1:
            lang_flag = "roman_ambiguous"
        else:
            lang_flag = "roman_likely_english"

    return {
        "n_words": n_words,
        "n_chars": n_chars,
        "is_empty": is_empty,
        "script": script,
        "lang_flag": lang_flag,
    }


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]
