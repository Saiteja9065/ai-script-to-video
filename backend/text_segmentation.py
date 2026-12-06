"""Shared abbreviation-aware sentence segmentation across planning, analysis, and captions."""

from __future__ import annotations

import re

_DOT_SENTINEL = "\uE000"

# Titles, currency markers, and common abbreviations that must not trigger sentence breaks.
_NON_TERMINAL_ABBR_RE = re.compile(
    r"\b(Rs|Re|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Co|Inc|Ltd|Pvt|No|Nos|approx|etc|vs|Fig|fig|Sec|sec|Ch|ch|Vol|vol|Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_MULTI_DOT_ABBR_RE = re.compile(r"\b(?:[A-Za-z]\.){2,}")
_CHAINED_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z]\.)")
_DECIMAL_OR_PCT_ABBR_SPLIT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")

_TRAILING_CONTINUATION_LINE_RE = re.compile(
    r"(?:₹|\$|\b(?:Rs|Re|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|No|Nos|approx|Fig)\.?)\s*$",
    re.IGNORECASE,
)
_TRAILING_ABBR_FRAGMENT_RE = re.compile(
    r"(?:\b(?:Rs|Re|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|No|Nos|approx|Fig)\.?|₹|\$)\s*$",
    re.IGNORECASE,
)
_STANDALONE_ABBR_ONLY_RE = re.compile(
    r"^(?:(?:Rs|Re|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|No|Nos|approx|etc|vs|Fig|Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s*|(?:[A-Za-z]\.){2,}\s*)$",
    re.IGNORECASE,
)
_ONLY_NUM_CURRENCY_RE = re.compile(
    r"^(?:(?:Rs|Re|No|Nos|approx|Dr|Mr|Mrs|Ms)\.?\s*|₹\s*|\$\s*)*[\d,]+(?:\.\d+)?\s*%?[.!?।]*$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9\u0C00-\u0C7F]+(?:[.'’-][A-Za-z0-9\u0C00-\u0C7F]+)*")
_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9\u0C00-\u0C7F]")


def _protect_dots(text: str) -> str:
    protected = _MULTI_DOT_ABBR_RE.sub(lambda m: m.group(0).replace(".", _DOT_SENTINEL), text)
    protected = _CHAINED_INITIAL_RE.sub(lambda m: f"{m.group(1)}{_DOT_SENTINEL}", protected)
    protected = _NON_TERMINAL_ABBR_RE.sub(lambda m: f"{m.group(1)}{_DOT_SENTINEL}", protected)
    protected = _DECIMAL_OR_PCT_ABBR_SPLIT_RE.sub(_DOT_SENTINEL, protected)
    return protected


def _restore_dots(text: str) -> str:
    return text.replace(_DOT_SENTINEL, ".")


def _collapse_continuation_lines(script: str) -> list[str]:
    raw_lines = [ln.strip() for ln in str(script or "").strip().splitlines() if ln.strip()]
    if not raw_lines:
        return []
    merged_lines: list[str] = []
    for line in raw_lines:
        if merged_lines and (
            _TRAILING_CONTINUATION_LINE_RE.search(merged_lines[-1])
            or not _WORD_CHAR_RE.search(line)
        ):
            merged_lines[-1] = f"{merged_lines[-1]} {line}".strip()
        else:
            merged_lines.append(line)
    return merged_lines


def _is_non_standalone_fragment(fragment: str, min_fragment_words: int) -> bool:
    cleaned = fragment.strip()
    if not cleaned or not _WORD_CHAR_RE.search(cleaned):
        return True
    if _ONLY_NUM_CURRENCY_RE.match(cleaned):
        return True
    if _STANDALONE_ABBR_ONLY_RE.match(cleaned):
        return True
    words = _WORD_RE.findall(cleaned)
    if len(words) < min_fragment_words:
        return True
    if _TRAILING_ABBR_FRAGMENT_RE.search(cleaned) and len(words) <= 2:
        return True
    return False


def _merge_small_fragments(fragments: list[str], *, min_fragment_words: int) -> list[str]:
    if len(fragments) <= 1:
        return fragments

    merged: list[str] = []
    pending_prefix = ""

    for frag in fragments:
        candidate = f"{pending_prefix} {frag}".strip() if pending_prefix else frag.strip()
        pending_prefix = ""
        if not candidate:
            continue

        if _TRAILING_ABBR_FRAGMENT_RE.search(candidate) or not _WORD_CHAR_RE.search(candidate):
            if _is_non_standalone_fragment(candidate, min_fragment_words):
                pending_prefix = candidate
                continue

        if _is_non_standalone_fragment(candidate, min_fragment_words):
            if merged:
                merged[-1] = f"{merged[-1]} {candidate}".strip()
            else:
                pending_prefix = candidate
            continue

        merged.append(candidate)

    if pending_prefix:
        if merged:
            merged[-1] = f"{merged[-1]} {pending_prefix}".strip()
        else:
            merged.append(pending_prefix)

    return merged


def split_sentences(text: str, *, min_fragment_words: int = 1) -> list[str]:
    """Deterministically split text into complete sentences while preserving abbreviations and decimals."""
    raw = str(text or "").strip()
    if not raw:
        return []

    lines = _collapse_continuation_lines(raw)
    raw_fragments: list[str] = []
    for line in lines:
        protected = _protect_dots(line)
        parts = [_restore_dots(p).strip() for p in _SENTENCE_SPLIT_RE.split(protected) if p.strip()]
        raw_fragments.extend(parts)

    merged = _merge_small_fragments(raw_fragments, min_fragment_words=max(1, int(min_fragment_words)))
    if not merged and raw:
        return [raw]
    return merged
