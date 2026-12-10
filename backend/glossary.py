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
    validation_stems: tuple[str, ...] = ()

    def matches_telugu(self, text: str) -> bool:
        return self.preferred_te in text or any(stem in text for stem in self.validation_stems)


FINANCIAL_GLOSSARY: tuple[GlossaryEntry, ...] = (
    GlossaryEntry("RBI", "ఆర్‌బీఐ", "Reserve Bank of India acronym"),
    GlossaryEntry("Repo rate", "రెపో రేటు", "Policy benchmark interest rate", ("రెపో రేట్", "రెపో")),
    GlossaryEntry("EMI", "ఈఎంఐ", "Equated Monthly Installment acronym"),
    GlossaryEntry("MCLR", "ఎంసీఎల్ఆర్", "Marginal Cost of Funds based Lending Rate acronym"),
    GlossaryEntry("Basis points", "బేసిస్ పాయింట్లు", "Percentage rate increment unit", ("బేసిస్ పాయింట్",)),
    GlossaryEntry("Floating-rate loan", "ఫ్లోటింగ్ వడ్డీ రేటు రుణం", "Variable benchmark-linked loan", ("ఫ్లోటింగ్ వడ్డీ", "ఫ్లోటింగ్ రుణ", "ఫ్లోటింగ్")),
    GlossaryEntry("Floating-rate home loan", "ఫ్లోటింగ్ వడ్డీ రేటు గృహ రుణం", "Variable-rate housing loan", ("ఫ్లోటింగ్",)),
    GlossaryEntry("Fixed-rate loan", "స్థిర వడ్డీ రేటు రుణం", "Fixed-interest period loan", ("స్థిర వడ్డీ", "స్థిర రుణ")),
    GlossaryEntry("Benchmark", "బెంచ్‌మార్క్", "Reference lending rate index"),
    GlossaryEntry("Reset date", "రీసెట్ తేదీ", "Date when lender updates rate"),
    GlossaryEntry("Home loan", "గృహ రుణం", "Housing mortgage loan", ("గృహ రుణ", "గృహరుణ")),
    GlossaryEntry("Borrower", "రుణగ్రహీత", "Person who borrows money"),
    GlossaryEntry("Lender", "రుణదాత", "Person or institution lending money", ("ఋణదాత",)),
    GlossaryEntry("Repayment period", "రుణ చెల్లింపు కాలవ్యవధి", "Loan tenure / repayment duration", ("రుణ చెల్లింపు", "కాలవ్యవధి")),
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
    term = re.escape(term_en.lower()).replace(r"\-", r"[-\s]").replace(r"\ ", r"[-\s]+")
    if term_en.lower() in {"borrower", "lender"} or term_en.lower().endswith("loan"):
        term += "s?"
    pattern = rf"(?<![A-Za-z0-9]){term}(?![A-Za-z0-9])"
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


_GLOSSARY_BY_KEY: dict[str, str] = {entry.term_en.lower(): entry.preferred_te for entry in FINANCIAL_GLOSSARY}


def _sub_with_suffix(
    pattern: str,
    target_te: str,
    text: str,
    *,
    flags: int = 0,
    term_en: str = "",
    scene_number: int | None = None,
    field: str = "",
    stage: str = "",
    operations: list[dict] | None = None,
) -> str:
    compiled = re.compile(f"{_LEAD_BOUNDARY}(?:{pattern}){_SUFFIX_CAPTURE}", flags=flags)

    def _repl(match: re.Match[str]) -> str:
        original = match.group(0)
        suffix = match.group(1) or ""
        replaced = f"{target_te}{suffix}"
        if operations is not None and replaced != original:
            entry: dict = {
                "term_en": term_en,
                "original": original,
                "normalized": replaced,
            }
            if scene_number is not None:
                entry["scene_number"] = int(scene_number)
            if field:
                entry["field"] = field
            if stage:
                entry["stage"] = stage
            operations.append(entry)
        return replaced

    return compiled.sub(_repl, text)


def normalize_telugu_terminology(
    text_te: str | None,
    source_en: str = "",
    *,
    glossary: Iterable[GlossaryEntry] | None = None,
    scene_number: int | None = None,
    field: str = "",
    stage: str = "",
    operations: list[dict] | None = None,
) -> str:
    """Normalize machine-generated Telugu financial terms using token boundaries and English context.

    Restricted strictly to safe acronym, spelling, and transliteration variants derived from
    FINANCIAL_GLOSSARY so unrelated words, borrower/lender roles, and rate vs loan distinctions
    are never semantically altered or inverted.
    """
    text = str(text_te or "").strip()
    if not text:
        return ""

    src_lower = str(source_en or "").lower()
    out = text
    custom_entries = tuple(glossary or ())
    targets = _GLOSSARY_BY_KEY
    if custom_entries:
        targets = {**targets, **{entry.term_en.lower(): entry.preferred_te for entry in custom_entries}}
    op_kw = {
        "scene_number": scene_number,
        "field": field,
        "stage": stage,
        "operations": operations,
    }

    def _has(term_pattern: str) -> bool:
        return (not source_en) or bool(re.search(term_pattern, src_lower))

    # Safe acronym/transliteration normalization with strict English & Telugu word boundaries.
    if _has(r"(?<![a-z0-9])rbi(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"RBI|ఆర్[\u200C\u200D\s]*బి[\u200C\u200D\s]*ఐ|ఆర్బీఐ",
            targets["rbi"],
            out,
            term_en="RBI",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])emis?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"EMI|ఎమ్[\u200C\u200D\s]*ఐ|ఎం[\u200C\u200D\s]*ఐ|ఇఎమ్[\u200C\u200D\s]*ఐ|ఇఎంఐ|ఈఎమ్ఐ",
            targets["emi"],
            out,
            term_en="EMI",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])mclr(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"MCLR|ఎం[\u200C\u200D\s]*సీ[\u200C\u200D\s]*ఎల్[\u200C\u200D\s]*ఆర్|ఎంఎల్ఆర్|ఎంసీఎల్‌ఆర్",
            targets["mclr"],
            out,
            term_en="MCLR",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])repo(?:\s+rate)?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"రిపో\s+రేటు|రిపో\s+రేట్|రెపో\s+రేట్",
            targets["repo rate"],
            out,
            term_en="Repo rate",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])basis\s+points?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"బేసిస్\s+పాయింట్స్",
            targets["basis points"],
            out,
            term_en="Basis points",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])benchmarks?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"బెంచ్\s*మార్కెట్|బెంచ్\s*మార్క్",
            targets["benchmark"],
            out,
            term_en="Benchmark",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])reset\s+dates?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"రీసెట్\s+డేట్|రిసెట్\s+డేట్",
            targets["reset date"],
            out,
            term_en="Reset date",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])home[-\s]loans?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"ఇంటి\s+లోను|ఇంటి\s+లోన్|హోమ్\s+లోన్|హోం\s+లోన్",
            targets["home loan"],
            out,
            term_en="Home loan",
            **op_kw,
        )

    # Never rewrite a rate into a loan: only normalize explicit loan forms when loan noun is present.
    if _has(r"(?<![a-z0-9])floating(?:[-\s]+(?:interest\s+)?rate)?\s+(?:home\s+)?loans?(?![a-z0-9])"):
        floating_rate = r"(?:ఫ్లాటింగ్|ఫ్లోటింగ్)\s+(?:వడ్డీ\s+)?(?:రేటు|రేట్)"
        # Match the explicit housing noun before the generic loan rule.
        out = _sub_with_suffix(
            rf"{floating_rate}\s+(?:గృహ\s+రుణం|ఇంటి\s+లోను)",
            targets["floating-rate home loan"],
            out,
            term_en="Floating-rate home loan",
            **op_kw,
        )
        out = _sub_with_suffix(
            rf"{floating_rate}\s+(?:లోన్|లోను|రుణం)",
            targets["floating-rate loan"],
            out,
            term_en="Floating-rate loan",
            **op_kw,
        )
    elif _has(r"(?<![a-z0-9])floating\s+rates?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"ఫ్లాటింగ్\s+రేటు|ఫ్లాటింగ్\s+రేట్|ఫ్లోటింగ్\s+రేట్",
            "ఫ్లోటింగ్ వడ్డీ రేటు",
            out,
            term_en="Floating rate",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])fixed[-\s]+(?:interest\s+)?rate\s+(?:home\s+)?loans?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"ఫిక్స్డ్\s+రేట్\s+లోన్|ఫిక్స్డ్\s+రేటు\s+లోన్|ఫిక్స్డ్\s+(?:వడ్డీ\s+)?రేటు\s+(?:రుణం|లోను)",
            targets["fixed-rate loan"],
            out,
            term_en="Fixed-rate loan",
            **op_kw,
        )
    elif _has(r"(?<![a-z0-9])fixed[-\s]rates?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"ఫిక్స్డ్\s+రేట్|ఫిక్స్డ్\s+రేటు",
            "స్థిర వడ్డీ రేటు",
            out,
            term_en="Fixed rate",
            **op_kw,
        )

    # Safe inflection/variant normalization only (never rewrite semantically distinct roles like lender <-> borrower).
    if _has(r"(?<![a-z0-9])interest\s+costs?(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"వడ్డీ\s+ఖర్చులు",
            targets["interest cost"],
            out,
            term_en="Interest cost",
            **op_kw,
        )

    if _has(r"(?<![a-z0-9])total\s+interest(?![a-z0-9])"):
        out = _sub_with_suffix(
            r"మొత్తం\s+వడ్డీలు",
            targets["total interest"],
            out,
            term_en="Total interest",
            **op_kw,
        )

    # Support any custom glossary overrides matching exact ASCII acronyms/tokens cleanly.
    if custom_entries:
        for entry in custom_entries:
            if _term_matches_english(entry.term_en, src_lower) and re.fullmatch(r"[A-Za-z0-9-]+", entry.term_en):
                out = _sub_with_suffix(
                    re.escape(entry.term_en),
                    entry.preferred_te,
                    out,
                    flags=re.IGNORECASE,
                    term_en=entry.term_en,
                    **op_kw,
                )

    return re.sub(r"\s{2,}", " ", out).strip()


def validate_telugu_glossary_compliance(
    narration_en: str,
    narration_te: str,
    *,
    source_en: str = "",
    glossary: Iterable[GlossaryEntry] | None = None,
) -> tuple[bool, str]:
    """Validate that required FINANCIAL_GLOSSARY terms and roles are preserved cleanly in Telugu."""
    en = str(narration_en or "").strip()
    te = str(narration_te or "").strip()
    if not en or not te:
        return True, "ok"

    en_lower = en.lower()
    if "చొరబాటు" in te:
        return False, "glossary_hallucination_infiltration"
    active = tuple(glossary) if glossary is not None else FINANCIAL_GLOSSARY
    roles = {entry.term_en.lower(): entry for entry in active if entry.term_en.lower() in {"borrower", "lender"}}
    for expected, opposite in (("borrower", "lender"), ("lender", "borrower")):
        if (_term_matches_english(expected, en_lower) and not _term_matches_english(opposite, en_lower)
                and opposite in roles and roles[opposite].matches_telugu(te)):
            return False, f"glossary_semantic_role_reversal_{expected}_{opposite}"

    strict_src_lower = (str(source_en or "").strip() or en).lower()
    for entry in active:
        check_target_lower = strict_src_lower if entry.term_en.lower() in roles else en_lower
        if _term_matches_english(entry.term_en, check_target_lower) and not entry.matches_telugu(te):
            return False, f"missing_glossary_term:{entry.term_en}"

    return True, "ok"
