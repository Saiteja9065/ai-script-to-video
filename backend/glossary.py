"""Centralized English-to-Telugu financial terminology glossary and safe normalization."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    """Single English-to-Telugu terminology mapping."""

    term_en: str
    preferred_te: str
    preserve_context: str = ""


FINANCIAL_GLOSSARY: tuple[GlossaryEntry, ...] = (
    GlossaryEntry("RBI", "ఆర్‌బీఐ", "Reserve Bank of India acronym"),
    GlossaryEntry("Repo rate", "రెపో రేటు", "Policy benchmark interest rate"),
    GlossaryEntry("EMI", "ఈఎంఐ", "Equated Monthly Installment acronym"),
    GlossaryEntry("MCLR", "ఎంసీఎల్ఆర్", "Marginal Cost of Funds based Lending Rate acronym"),
    GlossaryEntry("Basis points", "బేసిస్ పాయింట్లు", "Percentage rate increment unit"),
    GlossaryEntry("Floating-rate loan", "ఫ్లోటింగ్ వడ్డీ రేటు రుణం", "Variable benchmark-linked loan"),
    GlossaryEntry("Fixed-rate loan", "స్థిర వడ్డీ రేటు రుణం", "Fixed-interest period loan"),
    GlossaryEntry("Benchmark", "బెంచ్‌మార్క్", "Reference lending rate index"),
    GlossaryEntry("Reset date", "రీసెట్ తేదీ", "Date when lender updates rate"),
    GlossaryEntry("Home loan", "గృహ రుణం", "Housing mortgage loan"),
    GlossaryEntry("Borrower", "రుణగ్రహీత", "Person who borrows money"),
    GlossaryEntry("Repayment period", "రుణ చెల్లింపు కాలవ్యవధి", "Loan tenure / repayment duration"),
    GlossaryEntry("Interest cost", "వడ్డీ ఖర్చు", "Cost of interest paid on loan"),
    GlossaryEntry("Total interest", "మొత్తం వడ్డీ", "Cumulative interest over tenure"),
)

_LEAD_BOUNDARY = r"(?<![A-Za-z0-9\u0C00-\u0C7F\u200C\u200D])"
_SUFFIX_CAPTURE = r"([\u200C\u200D]?(?:కి|కు|ను|ని|పై|లో|తో|వల్ల|గ|గా|లు|ల|యొక్క))?(?=(?:[^A-Za-z0-9\u0C00-\u0C7F\u200C\u200D]|$))"


def get_active_glossary(extra_entries: dict[str, str] | None = None) -> tuple[GlossaryEntry, ...]:
    """Return the centralized financial glossary merged with optional overrides."""
    if not extra_entries:
        return FINANCIAL_GLOSSARY
    merged: dict[str, GlossaryEntry] = {entry.term_en.lower(): entry for entry in FINANCIAL_GLOSSARY}
    for term_en, preferred_te in extra_entries.items():
        clean_en = str(term_en or "").strip()
        clean_te = str(preferred_te or "").strip()
        if clean_en and clean_te:
            merged[clean_en.lower()] = GlossaryEntry(clean_en, clean_te)
    return tuple(merged.values())


def _term_matches_english(term_en: str, text_en_lower: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9]){re.escape(term_en.lower()).replace(r'\-', r'[-\s]')}(?![A-Za-z0-9])"
    return bool(re.search(pattern, text_en_lower))


def matching_glossary_entries(
    english_texts: str | Iterable[str],
    glossary: Iterable[GlossaryEntry] | None = None,
) -> list[GlossaryEntry]:
    """Return glossary entries whose English term appears in the supplied English text(s)."""
    combined = english_texts if isinstance(english_texts, str) else " ".join(str(t or "") for t in english_texts)
    lower = combined.lower()
    active = tuple(glossary) if glossary is not None else FINANCIAL_GLOSSARY
    if not lower.strip():
        return list(active)
    return [entry for entry in active if _term_matches_english(entry.term_en, lower)]


def format_glossary_prompt_block(
    english_texts: str | Iterable[str],
    glossary: Iterable[GlossaryEntry] | None = None,
) -> str:
    """Format concise glossary constraints for injection into Ollama Telugu prompts."""
    matched = matching_glossary_entries(english_texts, glossary=glossary)
    if not matched:
        return ""
    pairs = "; ".join(f"{entry.term_en} -> {entry.preferred_te}" for entry in matched)
    return (
        "Mandatory Telugu glossary (use these exact Telugu terms/acronyms cleanly when the English concepts appear): "
        f"{pairs}."
    )


def _sub_with_suffix(pattern: str, target_te: str, text: str, *, flags: int = 0) -> str:
    compiled = re.compile(f"{_LEAD_BOUNDARY}(?:{pattern}){_SUFFIX_CAPTURE}", flags=flags)

    def _repl(match: re.Match[str]) -> str:
        suffix = match.group(1) or ""
        return f"{target_te}{suffix}"

    return compiled.sub(_repl, text)


def normalize_telugu_terminology(
    text_te: str | None,
    source_en: str = "",
    *,
    glossary: Iterable[GlossaryEntry] | None = None,
) -> str:
    """Normalize machine-generated Telugu financial terms using token boundaries and English context.

    Intentionally avoids blind substring replacement inside unrelated Telugu words and never
    alters terms unless the English source or exact token boundary warrants normalization.
    """
    text = str(text_te or "").strip()
    if not text:
        return ""

    src_lower = str(source_en or "").lower()
    out = text

    # Safe acronym/transliteration normalization with strict token boundaries.
    if not source_en or "rbi" in src_lower:
        out = _sub_with_suffix(r"RBI|ఆర్[\u200C\u200D\s]*బి[\u200C\u200D\s]*ఐ|ఆర్బీఐ", "ఆర్‌బీఐ", out)

    if not source_en or "emi" in src_lower:
        out = _sub_with_suffix(
            r"EMI|ఎమ్[\u200C\u200D\s]*ఐ|ఎం[\u200C\u200D\s]*ఐ|ఇఎమ్[\u200C\u200D\s]*ఐ|ఇఎంఐ|ఈఎమ్ఐ",
            "ఈఎంఐ",
            out,
        )

    if not source_en or "mclr" in src_lower:
        out = _sub_with_suffix(
            r"MCLR|ఎం[\u200C\u200D\s]*సీ[\u200C\u200D\s]*ఎల్[\u200C\u200D\s]*ఆర్|ఎంఎల్ఆర్|ఎంసీఎల్‌ఆర్",
            "ఎంసీఎల్ఆర్",
            out,
        )

    if not source_en or "repo" in src_lower:
        out = _sub_with_suffix(r"రిపో\s+రేటు|రిపో\s+రేట్|రెపో\s+రేట్", "రెపో రేటు", out)

    if not source_en or "basis point" in src_lower:
        out = _sub_with_suffix(r"బేసిస్\s+పాయింట్స్", "బేసిస్ పాయింట్లు", out)

    if not source_en or "benchmark" in src_lower:
        out = _sub_with_suffix(r"బెంచ్\s*మార్కెట్|బెంచ్\s*మార్క్", "బెంచ్‌మార్క్", out)

    if not source_en or "reset date" in src_lower:
        out = _sub_with_suffix(r"రీసెట్\s+డేట్|రిసెట్\s+డేట్", "రీసెట్ తేదీ", out)

    if not source_en or "home loan" in src_lower or "home-loan" in src_lower:
        out = _sub_with_suffix(r"ఇంటి\s+లోను|ఇంటి\s+లోన్|హోమ్\s+లోన్|హోం\s+లోన్", "గృహ రుణం", out)

    if not source_en or "floating" in src_lower:
        out = _sub_with_suffix(
            r"ఫ్లాటింగ్\s+రేటు(?:\s+(?:గృహ\s+రుణం|ఇంటి\s+లోను|లోన్))?|ఫ్లోటింగ్\s+రేటు(?:\s+లోన్)?|ఫ్లాటింగ్\s+రేట్\s+లోన్",
            "ఫ్లోటింగ్ వడ్డీ రేటు రుణం",
            out,
        )

    if not source_en or "fixed-rate" in src_lower or "fixed rate" in src_lower:
        out = _sub_with_suffix(
            r"ఫిక్స్డ్\s+రేట్\s+లోన్|ఫిక్స్డ్\s+రేటు\s+లోన్|ఫిక్స్డ్\s+రేట్",
            "స్థిర వడ్డీ రేటు రుణం",
            out,
        )

    if "repayment" in src_lower:
        # Correct known Ollama mistranslation ("చొరబాటు" = infiltration) back to repayment period.
        out = _sub_with_suffix(r"చొరబాటు\s+కాలా(?:న్ని|నికి)?|చొరబాటు\s+కాలం?", "రుణ చెల్లింపు కాలవ్యవధి", out)

    if "borrower" in src_lower and "not every borrower" in src_lower:
        out = re.sub(r"అన్ని\s+[ఋర]ుణదాతలు", "ప్రతి రుణగ్రహీత", out)
    elif "borrower" in src_lower and "lender" not in src_lower:
        out = _sub_with_suffix(r"[ఋర]ుణదాత(?:లు)?", "రుణగ్రహీత", out)

    if not source_en or "interest cost" in src_lower:
        out = _sub_with_suffix(r"వడ్డీ\s+ఖర్చులు", "వడ్డీ ఖర్చు", out)

    if not source_en or "total interest" in src_lower:
        out = _sub_with_suffix(r"మొత్తం\s+వడ్డీలు", "మొత్తం వడ్డీ", out)

    # Support any custom glossary overrides matching exact source terms cleanly.
    if glossary is not None:
        for entry in glossary:
            if _term_matches_english(entry.term_en, src_lower) and re.fullmatch(r"[A-Za-z0-9-]+", entry.term_en):
                out = _sub_with_suffix(re.escape(entry.term_en), entry.preferred_te, out, flags=re.IGNORECASE)

    return re.sub(r"\s{2,}", " ", out).strip()
