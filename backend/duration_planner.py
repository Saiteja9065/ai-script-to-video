from dataclasses import dataclass, field
import re
import time

from backend.config import DURATION_TOLERANCE_RATIO, ENGLISH_VOICE, TELUGU_VOICE
from backend.glossary import validate_telugu_glossary_compliance
from backend.text_segmentation import split_sentences


@dataclass(frozen=True)
class VoiceRateProfile:
    voice: str
    language: str
    words_per_second: float
    chars_per_second: float
    scene_pause_seconds: float = 0.15


# Calibrated against real Edge TTS synthesis on this environment:
# en-IN-NeerjaNeural ~ 1.98-2.20 wps (mean ~2.05 wps, ~12.6 chars/s)
# te-IN-ShrutiNeural ~ 1.63-1.85 wps (mean ~1.65 wps, ~12.5 chars/s)
VOICE_PROFILES: dict[str, VoiceRateProfile] = {
    "en-IN-NeerjaNeural": VoiceRateProfile("en-IN-NeerjaNeural", "en", 2.05, 12.6, 0.15),
    "en-IN-PrabhatNeural": VoiceRateProfile("en-IN-PrabhatNeural", "en", 2.10, 12.8, 0.15),
    "en-US-AriaNeural": VoiceRateProfile("en-US-AriaNeural", "en", 2.35, 14.0, 0.15),
    "en-US-JennyNeural": VoiceRateProfile("en-US-JennyNeural", "en", 2.35, 14.0, 0.15),
    "te-IN-ShrutiNeural": VoiceRateProfile("te-IN-ShrutiNeural", "te", 1.65, 12.5, 0.15),
    "te-IN-MohanNeural": VoiceRateProfile("te-IN-MohanNeural", "te", 1.70, 12.7, 0.15),
}

DEFAULT_PROFILES: dict[str, VoiceRateProfile] = {
    "en": VoiceRateProfile("default-en", "en", 2.10, 12.8, 0.15),
    "te": VoiceRateProfile("default-te", "te", 1.65, 12.5, 0.15),
}

_UNSUPPORTED_STAT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?%|\$\s*\d+|\b(?:19|20)\d{2}\b|\b\d+\s+(?:percent|million|billion|thousand|years?|months?|days?|people|percent)\b)",
    re.IGNORECASE,
)


def get_voice_profile(voice_name: str | None, language: str) -> VoiceRateProfile:
    """Return calibrated speaking-rate metadata for the configured Edge TTS voice."""
    if voice_name and voice_name in VOICE_PROFILES:
        return VOICE_PROFILES[voice_name]
    lang = "te" if str(language).lower().startswith("te") else "en"
    return DEFAULT_PROFILES[lang]


def count_words(text: str | None) -> int:
    return len(str(text or "").split())


def estimate_text_duration(text: str | None, language: str, voice_name: str | None = None) -> float:
    """Estimate spoken duration in seconds for a scene text using voice-calibrated rates."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return 0.0
    resolved_voice = voice_name or (TELUGU_VOICE if language == "te" else ENGLISH_VOICE)
    profile = get_voice_profile(resolved_voice, language)
    words = count_words(cleaned)
    chars = len(re.sub(r"\s+", "", cleaned))
    by_words = words / profile.words_per_second
    by_chars = chars / profile.chars_per_second
    # Blend word and character estimates for agglutinative languages like Telugu.
    base = (0.55 * by_words + 0.45 * by_chars) if language == "te" else (0.75 * by_words + 0.25 * by_chars)
    return round(base + profile.scene_pause_seconds, 3)


def estimate_scenes_duration(scenes: list[dict], language: str, voice_name: str | None = None) -> float:
    key = "narration_te" if language == "te" else "narration_en"
    return round(sum(estimate_text_duration(s.get(key, ""), language, voice_name) for s in scenes), 3)


def compute_scene_word_budgets(
    base_scenes: list[dict],
    target_duration_seconds: int,
    en_voice: str = ENGLISH_VOICE,
    observed_wps: float | None = None,
) -> list[dict]:
    """Distribute target English word budget across scenes while preserving source floors."""
    if not base_scenes:
        return []
    profile = get_voice_profile(en_voice, "en")
    wps = observed_wps if (observed_wps and 1.0 <= observed_wps <= 4.0) else profile.words_per_second
    speech_seconds = max(5.0, float(target_duration_seconds) - len(base_scenes) * profile.scene_pause_seconds)
    source_counts = [count_words(s.get("source_text_en") or s.get("narration_en", "")) for s in base_scenes]
    total_source = sum(source_counts)
    total_target = max(total_source, round(speech_seconds * wps))
    total_additional = max(0, total_target - total_source)

    # Distribute additional words evenly so narration spans all scenes instead of crowding scene 1.
    n = len(base_scenes)
    base_add, rem = divmod(total_additional, n)
    budgets: list[dict] = []
    for idx, src_words in enumerate(source_counts):
        add_words = base_add + (1 if idx < rem else 0)
        budgets.append({
            "scene_number": base_scenes[idx]["scene_number"],
            "source_words": src_words,
            "additional_words": add_words,
            "target_words": src_words + add_words,
        })
    return budgets


def sanitize_expansion(source_text_en: str, expansion_en: str, existing_expansion_en: str = "") -> str:
    """Remove duplicate source sentences, filler repetition, and unsupported statistics."""
    raw = str(expansion_en or "").strip()
    if not raw:
        return ""
    existing_text = f"{source_text_en} {existing_expansion_en}".strip()
    existing_sentences = {
        re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        for s in split_sentences(existing_text)
        if s.strip()
    }
    source_stems = [s for s in existing_sentences if len(s.split()) >= 4]
    source_has_stats = bool(_UNSUPPORTED_STAT_RE.search(source_text_en))
    source_words = set(re.findall(r"[a-z]+", source_text_en.lower()))

    kept: list[str] = []
    seen_local: set[str] = set()
    for sentence in split_sentences(raw):
        clean = sentence.strip()
        if not clean:
            continue
        norm = re.sub(r"[^a-z0-9]+", " ", clean.lower()).strip()
        if not norm or norm in existing_sentences or norm in seen_local:
            continue
        # Reject comma-extended echoes that repeat a full source sentence verbatim as a prefix/clause.
        if any(stem in norm for stem in source_stems):
            continue
        if not source_has_stats and _UNSUPPORTED_STAT_RE.search(clean):
            continue
        # Reject sentences that mostly echo the source words with almost no new content.
        s_words = re.findall(r"[a-z]+", clean.lower())
        if len(s_words) >= 4:
            novel = [w for w in s_words if w not in source_words]
            if len(novel) / len(s_words) < 0.25:
                continue
        seen_local.add(norm)
        kept.append(clean)

    return " ".join(kept).strip()


def evaluate_duration_against_target(
    actual_duration: float,
    target_duration: int | None,
    tolerance_ratio: float = DURATION_TOLERANCE_RATIO,
) -> dict:
    """Evaluate measured audio duration against the target ± tolerance window."""
    if not target_duration:
        return {
            "target_seconds": None,
            "actual_seconds": round(actual_duration, 3),
            "deviation_seconds": 0.0,
            "deviation_ratio": 0.0,
            "within_tolerance": True,
            "status": "no_target",
        }
    target = float(target_duration)
    min_ok = target * (1.0 - tolerance_ratio)
    max_ok = target * (1.0 + tolerance_ratio)
    deviation = actual_duration - target
    within = min_ok <= actual_duration <= max_ok
    if within:
        status = "within_target"
    elif actual_duration < min_ok:
        status = "below_target"
    else:
        status = "above_target"
    return {
        "target_seconds": int(target_duration),
        "actual_seconds": round(actual_duration, 3),
        "min_acceptable_seconds": round(min_ok, 3),
        "max_acceptable_seconds": round(max_ok, 3),
        "deviation_seconds": round(deviation, 3),
        "deviation_ratio": round(deviation / target, 4),
        "within_tolerance": within,
        "status": status,
    }


def compute_condense_word_budgets(
    scenes: list[dict],
    target_duration_seconds: int,
    actual_en_duration: float,
    en_voice: str = ENGLISH_VOICE,
) -> list[dict]:
    """Compute target expansion word counts when trimming overshoot without altering source_text_en."""
    if not scenes:
        return []
    total_words = sum(count_words(s.get("narration_en", "")) for s in scenes)
    profile = get_voice_profile(en_voice, "en")
    observed_wps = (
        total_words / max(0.5, actual_en_duration)
        if actual_en_duration > 0
        else profile.words_per_second
    )
    speech_seconds = max(5.0, float(target_duration_seconds) - len(scenes) * profile.scene_pause_seconds)
    target_total_words = max(1, round(speech_seconds * observed_wps))

    source_counts = [count_words(s.get("source_text_en") or s.get("narration_en", "")) for s in scenes]
    exp_counts = [count_words(s.get("expansion_en", "")) for s in scenes]
    total_source = sum(source_counts)
    total_exp = sum(exp_counts)
    # Never delete original source_text_en; only trim generated expansion_en proportionally.
    allowed_total_exp = max(0, target_total_words - total_source)
    scale = (allowed_total_exp / total_exp) if total_exp > 0 else 0.0

    budgets: list[dict] = []
    for idx, (src_w, exp_w) in enumerate(zip(source_counts, exp_counts)):
        target_exp_w = max(0, round(exp_w * min(1.0, scale))) if exp_w > 0 else 0
        budgets.append({
            "scene_number": scenes[idx].get("scene_number", idx + 1),
            "source_words": src_w,
            "current_expansion_words": exp_w,
            "target_expansion_words": target_exp_w,
            "target_total_words": src_w + target_exp_w,
        })
    return budgets


_ORDINAL_LABEL_RE = re.compile(
    r"\b(?:scene|sentence(?:\s+number)?|part|step|item|chapter)\s+\d+\b",
    re.IGNORECASE,
)
_TELUGU_DIGITS_MAP = str.maketrans("౦౧౨౩౪౫౬౭౮౯", "0123456789")
_NUMBER_OR_PCT_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?%?")
_NAMED_CHARACTER_MAP: dict[str, tuple[str, ...]] = {
    "ravi": ("రవి",),
    "meena": ("మీనా",),
    "rao": ("రావు",),
    "sharma": ("శర్మ",),
    "priya": ("ప్రియా", "ప్రియ"),
    "anil": ("అనిల్",),
    "sita": ("సీత",),
    "raju": ("రాజు",),
}


def _extract_numeric_tokens(text: str) -> tuple[set[str], set[str]]:
    """Return (percentages, plain_numbers) normalized cleanly across commas/Telugu digits."""
    normalized = str(text or "").translate(_TELUGU_DIGITS_MAP)
    percentages: set[str] = set()
    numbers: set[str] = set()
    for match in _NUMBER_OR_PCT_RE.findall(normalized):
        clean = match.replace(",", "")
        if clean.endswith("%"):
            raw_num = clean[:-1]
            try:
                percentages.add(f"{float(raw_num):g}")
            except ValueError:
                percentages.add(raw_num)
        else:
            try:
                numbers.add(f"{float(clean):g}")
            except ValueError:
                numbers.add(clean)
    return percentages, numbers


def validate_telugu_scene_alignment(
    narration_en: str,
    narration_te: str,
    source_text_en: str = "",
) -> tuple[bool, str]:
    """Validate Telugu script, sentence coverage, numbers, percentages, character names, and glossary.

    Designed to gate machine-generated translations before TTS without conflating quality with
    exact English-to-Telugu word-count equality.
    """
    te = str(narration_te or "").strip()
    en = str(narration_en or "").strip()
    if not te:
        return False, "empty_translation"
    te_chars = re.findall(r"[\u0C00-\u0C7F]", te)
    if not te_chars:
        return False, "no_telugu_script"
    if en and te.lower() == en.lower():
        return False, "copied_english"

    en_words = count_words(en)
    te_words = count_words(te)
    en_sentences = split_sentences(en)
    te_sentences = split_sentences(te)
    en_non_ws = len(re.sub(r"\s+", "", en))

    # Minimum completeness checks across ALL scene lengths without enforcing word-count equality.
    if en_words >= 4 and te_words < 2:
        return False, f"word_count_short ({te_words} vs {en_words} en words)"
    if en_words == 3 and te_words == 1 and len(te_chars) < 8:
        return False, f"word_count_short ({te_words} vs {en_words} en words)"
    if 5 <= en_words <= 9 and (te_words < 2 or len(te_chars) < max(10, int(en_non_ws * 0.30))):
        return False, f"char_count_short ({len(te_chars)} te chars vs {en_non_ws} en chars)"
    if 10 <= en_words <= 11 and te_words < max(4, int(en_words * 0.38)):
        return False, f"word_count_short ({te_words} vs {en_words} en words)"
    if en_words >= 12:
        if te_words < max(5, int(en_words * 0.38)):
            return False, f"word_count_short ({te_words} vs {en_words} en words)"
        if en_non_ws >= 40 and len(te_chars) < int(en_non_ws * 0.35):
            return False, f"char_count_short ({len(te_chars)} te chars vs {en_non_ws} en chars)"

    # Sentence coverage validation applied across ALL multi-sentence scenes regardless of word count.
    if len(en_sentences) >= 2:
        has_compound_join = (
            len(en_sentences) == 2
            and len(te_sentences) == 1
            and any(conj in te for conj in ("మరియు", "కానీ", "అయితే", "అందువల్ల", ",", ";"))
            and te_words >= max(4, int(en_words * 0.40))
            and len(te_chars) >= int(en_non_ws * 0.50)
        )
        if len(te_sentences) < max(2, len(en_sentences) - 1) and not has_compound_join:
            return False, f"missing_sentences ({len(te_sentences)} vs {len(en_sentences)} en sentences)"
        if len(en_sentences) >= 2 and len(te_sentences) < len(en_sentences) and not has_compound_join:
            # Verify the trailing sentence did not lose characters, quantities, or glossary concepts.
            last_en = en_sentences[-1]
            last_pcts, last_nums = _extract_numeric_tokens(_ORDINAL_LABEL_RE.sub("", last_en))
            te_norm_last = te.translate(_TELUGU_DIGITS_MAP)
            te_pcts_last, te_nums_last = _extract_numeric_tokens(te_norm_last)
            for num in last_nums | last_pcts:
                if num not in te_nums_last and num not in te_pcts_last:
                    return False, f"missing_trailing_sentence_number:{num}"
            last_ok, last_reason = validate_telugu_glossary_compliance(
                last_en, te, source_en=last_en
            )
            if not last_ok:
                return False, f"missing_trailing_sentence_{last_reason}"

    # Verify important quantitative numbers and percentages from English are preserved in Telugu.
    en_quant_source = _ORDINAL_LABEL_RE.sub("", en)
    en_pcts, en_nums = _extract_numeric_tokens(en_quant_source)
    if en_pcts or en_nums:
        te_norm = te.translate(_TELUGU_DIGITS_MAP)
        te_pcts, te_nums = _extract_numeric_tokens(te_norm)
        for pct in sorted(en_pcts):
            if pct not in te_pcts and not (pct in te_nums and ("%" in te_norm or "శాతం" in te_norm)):
                return False, f"missing_percentage:{pct}%"
        for num in sorted(en_nums):
            if num not in te_nums and num not in te_pcts:
                return False, f"missing_number:{num}"

    # Verify named story characters present in English remain accurately named in Telugu.
    for en_name, te_forms in _NAMED_CHARACTER_MAP.items():
        if re.search(rf"\b{re.escape(en_name)}\b", en, flags=re.IGNORECASE):
            if not any(form in te for form in te_forms):
                return False, f"missing_character_name:{en_name}"

    glossary_ok, glossary_reason = validate_telugu_glossary_compliance(
        en,
        te,
        source_en=source_text_en,
    )
    if not glossary_ok:
        return False, glossary_reason

    return True, "ok"


@dataclass
class StageProfiler:
    """Tracks per-stage elapsed seconds and call counts across a generation job."""

    stages: dict[str, dict] = field(default_factory=dict)

    def record(self, stage: str, elapsed_seconds: float, calls: int = 1):
        entry = self.stages.setdefault(stage, {"seconds": 0.0, "calls": 0})
        entry["seconds"] = round(entry["seconds"] + max(0.0, float(elapsed_seconds)), 4)
        entry["calls"] += int(calls)

    def measure(self, stage: str, fn, *args, calls: int = 1, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.record(stage, time.perf_counter() - t0, calls=calls)

    def to_dict(self) -> dict[str, dict]:
        total = round(sum(v["seconds"] for v in self.stages.values()), 4)
        return {
            "stages": {k: dict(v) for k, v in self.stages.items()},
            "total_measured_seconds": total,
        }
