"""Word-level bilingual caption normalization, timeline alignment, and ASS karaoke generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Literal

from PIL import ImageFont

from backend.config import (
    FONT_EN,
    FONT_EN_BOLD_FILE,
    FONT_EN_FILE,
    FONT_TE,
    FONT_TE_FILE,
    HEADLINE_MARGIN_X,
    HEADLINE_MAX_FONT_SIZE_EN,
    HEADLINE_MAX_FONT_SIZE_TE,
    HEADLINE_MAX_LINES,
    HEADLINE_MAX_WIDTH_PX,
    HEADLINE_MIN_FONT_SIZE,
    HEADLINE_OUTLINE_PX,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)

# Edge TTS WordBoundary offset/duration ticks are measured in 100-nanosecond units.
TICKS_PER_SECOND = 10_000_000

CueSource = Literal["word_boundary", "sentence_fallback", "proportional_fallback"]
SceneTimingStrategy = Literal[
    "word_boundary",
    "partial_word_fallback",
    "sentence_fallback",
    "proportional_fallback",
]

_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_PHRASE_PAUSE_THRESHOLD_SEC = 0.35
_MID_PHRASE_PAUSE_TAG_THRESHOLD_CS = 10


@dataclass(slots=True)
class WordCue:
    """Normalized word-level caption cue along the global or scene timeline.

    Attributes:
        text: Surface word token rendered cleanly without splitting Indic script clusters.
        start_sec: Start timestamp in seconds (>= 0.0).
        end_sec: End timestamp in seconds (>= start_sec).
        source: Provenance of this cue's timing ("word_boundary", "sentence_fallback",
            or "proportional_fallback").
        scene_number: 1-based scene index owning this cue.
    """

    text: str
    start_sec: float
    end_sec: float
    source: CueSource = "word_boundary"
    scene_number: int = 1

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass(slots=True)
class CaptionPhrase:
    """A grouped multi-word subtitle line displayed as one synchronized ASS Dialogue event."""

    scene_number: int
    start_sec: float
    end_sec: float
    cues: list[WordCue] = field(default_factory=list)
    strategy: str = "word_boundary"


@dataclass(slots=True)
class SceneCaptionTiming:
    """Scene-level caption timing result after normalizing Edge TTS boundaries."""

    scene_number: int
    audio_duration_sec: float
    cues: list[WordCue]
    strategy: SceneTimingStrategy
    raw_event_count: int = 0
    valid_event_count: int = 0


@dataclass(slots=True)
class VideoCaptionPlan:
    """Global video caption plan aggregated sequentially across concatenated scene audio."""

    language: str
    strategy: str
    cues: list[WordCue]
    phrases: list[CaptionPhrase]
    scene_timings: list[SceneCaptionTiming]


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS H:MM:SS.cc timestamp rounded cleanly to centiseconds."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    """Escape ASS override control characters while keeping Unicode script intact."""
    cleaned = str(text or "").replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")
    return cleaned.replace("\r\n", "\n").replace("\n", r"\N").strip()


def _load_headline_font(is_telugu: bool, font_size: int, font_path: str | None = None):
    candidates = (
        [font_path]
        if font_path
        else ([FONT_TE_FILE] if is_telugu else [FONT_EN_BOLD_FILE, FONT_EN_FILE])
    )
    for path in candidates:
        if not path:
            continue
        for idx in ((1, 0) if is_telugu else (0,)):
            try:
                return ImageFont.truetype(path, font_size, index=idx)
            except OSError:
                continue
    return None


def measure_text_width_px(text: str, font_size: int, *, is_telugu: bool, font_path: str | None = None) -> float:
    """Measure approximate rendered pixel width using Pillow FreeType metrics (with bold/shaping margin)."""
    clean = str(text or "").strip()
    if not clean:
        return 0.0
    font = _load_headline_font(is_telugu, font_size, font_path=font_path)
    if font is not None:
        # 1.06 safety margin accounts for HarfBuzz bold ligature/conjunct width in libass.
        factor = 1.06 if is_telugu else 1.02
        return float(font.getlength(clean)) * factor
    avg_glyph_ratio = 0.68 if is_telugu else 0.56
    return len(clean) * font_size * avg_glyph_ratio


def fit_headline_layout(
    text: str,
    *,
    is_telugu: bool,
    max_width_px: int = HEADLINE_MAX_WIDTH_PX,
    min_font: int = HEADLINE_MIN_FONT_SIZE,
    max_font: int | None = None,
    max_lines: int = HEADLINE_MAX_LINES,
    font_path: str | None = None,
) -> tuple[str, int] | None:
    """Fit a headline onto <= max_lines within safe horizontal width; return None if it cannot fit."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return None
    words = clean.split(" ")
    upper_font = max_font if max_font is not None else (
        HEADLINE_MAX_FONT_SIZE_TE if is_telugu else HEADLINE_MAX_FONT_SIZE_EN
    )
    lower_font = min(upper_font, min_font)

    for size in range(upper_font, lower_font - 1, -2):
        single_w = measure_text_width_px(clean, size, is_telugu=is_telugu, font_path=font_path)
        if single_w <= max_width_px:
            return escape_ass_text(clean), size

        if max_lines >= 2 and len(words) >= 2:
            best_split: tuple[float, str, str] | None = None
            for split_idx in range(1, len(words)):
                line1 = " ".join(words[:split_idx])
                line2 = " ".join(words[split_idx:])
                w1 = measure_text_width_px(line1, size, is_telugu=is_telugu, font_path=font_path)
                w2 = measure_text_width_px(line2, size, is_telugu=is_telugu, font_path=font_path)
                if w1 <= max_width_px and w2 <= max_width_px:
                    score = max(w1, w2) + abs(w1 - w2) * 0.15
                    if best_split is None or score < best_split[0]:
                        best_split = (score, line1, line2)
            if best_split is not None:
                return f"{escape_ass_text(best_split[1])}\\N{escape_ass_text(best_split[2])}", size

    return None


def _ticks_to_seconds(ticks: object) -> float | None:
    if isinstance(ticks, bool):
        return None
    try:
        value = float(ticks)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value / TICKS_PER_SECOND


def _generate_fallback_cues(
    text: str,
    start_sec: float,
    end_sec: float,
    *,
    scene_number: int,
    prefer_sentence_split: bool = True,
) -> tuple[list[WordCue], CueSource]:
    """Allocate monotonic fallback timings across [start_sec, end_sec] by sentence/word length."""
    cleaned = str(text or "").strip()
    total_dur = max(0.05, end_sec - start_sec)
    if not cleaned:
        return [], "proportional_fallback"

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()] if prefer_sentence_split else [cleaned]
    if not sentences:
        sentences = [cleaned]

    source: CueSource = "sentence_fallback" if len(sentences) >= 2 else "proportional_fallback"
    weights = [max(1, len(re.sub(r"\s+", "", s))) for s in sentences]
    total_weight = sum(weights)

    cues: list[WordCue] = []
    sent_cursor = start_sec
    for s_idx, (sentence, s_weight) in enumerate(zip(sentences, weights)):
        is_last_sent = s_idx == len(sentences) - 1
        sent_end = end_sec if is_last_sent else sent_cursor + total_dur * (s_weight / total_weight)
        words = [w for w in sentence.split() if w.strip()]
        if not words:
            sent_cursor = sent_end
            continue
        w_weights = [max(1, len(re.sub(r"[^\w\u0C00-\u0C7F]+", "", w)) or len(w)) for w in words]
        w_total = sum(w_weights)
        sent_span = max(0.02 * len(words), sent_end - sent_cursor)
        word_cursor = sent_cursor
        for w_idx, (word, w_weight) in enumerate(zip(words, w_weights)):
            is_last_w = w_idx == len(words) - 1
            w_end = sent_end if is_last_w else min(sent_end, word_cursor + sent_span * (w_weight / w_total))
            w_end = max(word_cursor + 0.01, w_end)
            cues.append(WordCue(
                text=word,
                start_sec=round(word_cursor, 4),
                end_sec=round(w_end, 4),
                source=source,
                scene_number=scene_number,
            ))
            word_cursor = w_end
        sent_cursor = max(sent_cursor, word_cursor)

    # Ensure strictly monotonic boundaries clamped inside [start_sec, end_sec].
    prev_end = start_sec
    for idx, cue in enumerate(cues):
        cue.start_sec = round(min(end_sec, max(prev_end, cue.start_sec)), 4)
        min_end = min(end_sec, cue.start_sec + 0.01)
        if idx == len(cues) - 1:
            cue.end_sec = round(max(min_end, end_sec), 4)
        else:
            cue.end_sec = round(min(end_sec, max(min_end, cue.end_sec)), 4)
        prev_end = cue.end_sec
    return cues, source


def _reattach_display_punctuation(cues: list[WordCue], narration_text: str) -> list[WordCue]:
    """Attach trailing punctuation from source words to cues when word count matches."""
    source_words = [w for w in str(narration_text or "").split() if w.strip()]
    if len(source_words) != len(cues):
        return cues
    updated: list[WordCue] = []
    for cue, src_word in zip(cues, source_words):
        cue_copy = WordCue(
            text=src_word,
            start_sec=cue.start_sec,
            end_sec=cue.end_sec,
            source=cue.source,
            scene_number=cue.scene_number,
        )
        updated.append(cue_copy)
    return updated


def normalize_scene_word_boundaries(
    narration_text: str,
    audio_duration_sec: float,
    raw_events: list[dict] | None,
    *,
    scene_number: int = 1,
) -> SceneCaptionTiming:
    """Convert raw Edge TTS 100ns WordBoundary events into validated monotonic scene-relative cues."""
    duration = max(0.1, float(audio_duration_sec))
    cleaned_text = str(narration_text or "").strip()
    source_words = [w for w in cleaned_text.split() if w.strip()]
    events = list(raw_events or [])
    word_events = [ev for ev in events if isinstance(ev, dict) and ev.get("type", "WordBoundary") == "WordBoundary"]

    accepted: list[WordCue] = []
    for ev in word_events:
        token = str(ev.get("text") or "").strip()
        start_s = _ticks_to_seconds(ev.get("offset"))
        dur_s = _ticks_to_seconds(ev.get("duration"))
        if not token or start_s is None or dur_s is None or dur_s <= 0:
            continue
        # Reject wildly out-of-range timestamps beyond the clip timeline (+0.5s tolerance).
        if start_s > duration + 0.5:
            continue
        clamped_start = min(duration - 0.02, max(0.0, start_s))
        clamped_end = min(duration, max(clamped_start + 0.02, clamped_start + dur_s))
        accepted.append(WordCue(
            text=token,
            start_sec=round(clamped_start, 4),
            end_sec=round(clamped_end, 4),
            source="word_boundary",
            scene_number=scene_number,
        ))

    if not accepted:
        fallback_cues, fb_source = _generate_fallback_cues(
            cleaned_text, 0.0, duration, scene_number=scene_number, prefer_sentence_split=True
        )
        return SceneCaptionTiming(
            scene_number=scene_number,
            audio_duration_sec=duration,
            cues=fallback_cues,
            strategy=fb_source,
            raw_event_count=len(word_events),
            valid_event_count=0,
        )

    # Repair out-of-order / non-monotonic timestamps cleanly without dropping events.
    if any(accepted[i].start_sec < accepted[i - 1].start_sec for i in range(1, len(accepted))):
        accepted.sort(key=lambda c: (c.start_sec, c.end_sec))

    monotonic: list[WordCue] = []
    prev_end = 0.0
    for cue in accepted:
        orig_dur = max(0.02, cue.duration_sec)
        start_s = max(prev_end, cue.start_sec)
        if start_s >= duration:
            start_s = max(0.0, duration - 0.02)
        end_s = min(duration, max(start_s + 0.02, start_s + orig_dur))
        # Clamp prior cue overlap cleanly if start_s shifted slightly below prev_end near clip tail.
        if monotonic and start_s < monotonic[-1].end_sec:
            monotonic[-1].end_sec = round(max(monotonic[-1].start_sec + 0.01, start_s), 4)
        monotonic.append(WordCue(
            text=cue.text,
            start_sec=round(start_s, 4),
            end_sec=round(end_s, 4),
            source="word_boundary",
            scene_number=scene_number,
        ))
        prev_end = monotonic[-1].end_sec

    expected_min = max(1, int(math.floor(len(source_words) * 0.70))) if source_words else 1
    last_end = monotonic[-1].end_sec if monotonic else 0.0
    missing_count = max(0, len(source_words) - len(monotonic))
    large_trailing_gap = (duration - last_end) > 1.5 and missing_count >= 1

    if source_words and (len(monotonic) < expected_min or large_trailing_gap):
        # Partial coverage: keep valid WordBoundary cues and fill uncovered trailing words via fallback.
        if missing_count >= 1 and last_end < duration - 0.05:
            remaining_text = " ".join(source_words[len(monotonic):])
            tail_start = min(duration - 0.05, last_end + 0.04)
            tail_cues, _ = _generate_fallback_cues(
                remaining_text,
                tail_start,
                duration,
                scene_number=scene_number,
                prefer_sentence_split=True,
            )
            combined = monotonic + tail_cues
        else:
            combined = monotonic
        return SceneCaptionTiming(
            scene_number=scene_number,
            audio_duration_sec=duration,
            cues=combined,
            strategy="partial_word_fallback",
            raw_event_count=len(word_events),
            valid_event_count=len(monotonic),
        )

    final_cues = _reattach_display_punctuation(monotonic, cleaned_text)
    return SceneCaptionTiming(
        scene_number=scene_number,
        audio_duration_sec=duration,
        cues=final_cues,
        strategy="word_boundary",
        raw_event_count=len(word_events),
        valid_event_count=len(final_cues),
    )


def _aggregate_video_strategy(scene_timings: list[SceneCaptionTiming]) -> str:
    strategies = {st.strategy for st in scene_timings}
    if not strategies:
        return "proportional_fallback"
    if strategies == {"word_boundary"}:
        return "word_boundary"
    if "word_boundary" in strategies or "partial_word_fallback" in strategies:
        return "partial_word_fallback"
    if strategies == {"sentence_fallback"}:
        return "sentence_fallback"
    return "proportional_fallback"


def group_cues_into_phrases(
    cues: list[WordCue],
    *,
    language: str,
    max_words: int | None = None,
    max_chars: int = 38,
) -> list[CaptionPhrase]:
    """Group word cues into readable vertical-video phrases without breaking on word internals."""
    if not cues:
        return []
    word_limit = max_words if max_words is not None else (4 if language == "te" else 5)
    phrases: list[CaptionPhrase] = []
    bucket: list[WordCue] = []
    bucket_chars = 0

    def _flush(next_cue: WordCue | None = None):
        nonlocal bucket, bucket_chars
        if not bucket:
            return
        start_s = bucket[0].start_sec
        raw_end = bucket[-1].end_sec
        if next_cue is not None and next_cue.scene_number == bucket[-1].scene_number:
            gap = next_cue.start_sec - raw_end
            # Close right at next phrase start if micro-gap, or hold briefly before a long pause.
            end_s = min(next_cue.start_sec, raw_end + min(0.12, max(0.0, gap)))
        else:
            end_s = raw_end + 0.08
        end_s = max(start_s + 0.05, end_s)

        cue_sources = {c.source for c in bucket}
        p_strategy = "word_boundary" if cue_sources == {"word_boundary"} else (
            "partial_word_fallback" if "word_boundary" in cue_sources else next(iter(cue_sources))
        )
        phrases.append(CaptionPhrase(
            scene_number=bucket[0].scene_number,
            start_sec=round(start_s, 4),
            end_sec=round(end_s, 4),
            cues=list(bucket),
            strategy=p_strategy,
        ))
        bucket = []
        bucket_chars = 0

    for idx, cue in enumerate(cues):
        if bucket:
            prev = bucket[-1]
            pause_sec = cue.start_sec - prev.end_sec
            scene_changed = cue.scene_number != prev.scene_number
            exceeds_words = len(bucket) >= word_limit
            exceeds_chars = (bucket_chars + 1 + len(cue.text)) > max_chars
            sentence_end = bool(re.search(r"[.!?।]$", prev.text))
            long_pause = pause_sec >= _PHRASE_PAUSE_THRESHOLD_SEC
            if scene_changed or long_pause or exceeds_words or exceeds_chars or sentence_end:
                _flush(cue)
        bucket.append(cue)
        bucket_chars += (1 if bucket_chars else 0) + len(cue.text)

    _flush(None)
    return phrases


def build_video_captions(
    scenes: list[dict],
    audio_durations: list[float],
    raw_boundaries_per_scene: list[list[dict]] | None,
    language: str,
) -> VideoCaptionPlan:
    """Build global timeline-aligned cues and karaoke phrases from sequential scene audio."""
    lang = "te" if str(language).strip().lower() == "te" else "en"
    scene_timings: list[SceneCaptionTiming] = []
    global_cues: list[WordCue] = []
    cursor_sec = 0.0

    for idx, (scene, clip_dur) in enumerate(zip(scenes, audio_durations), start=1):
        duration = max(0.1, float(clip_dur))
        text_key = "narration_te" if lang == "te" else "narration_en"
        narration_text = str(scene.get(text_key) or "").strip()
        raw_events = (
            raw_boundaries_per_scene[idx - 1]
            if raw_boundaries_per_scene is not None and idx - 1 < len(raw_boundaries_per_scene)
            else None
        )
        scene_result = normalize_scene_word_boundaries(
            narration_text,
            duration,
            raw_events,
            scene_number=int(scene.get("scene_number") or idx),
        )
        scene_timings.append(scene_result)

        for cue in scene_result.cues:
            global_cues.append(WordCue(
                text=cue.text,
                start_sec=round(cursor_sec + cue.start_sec, 4),
                end_sec=round(min(cursor_sec + duration, cursor_sec + cue.end_sec), 4),
                source=cue.source,
                scene_number=scene_result.scene_number,
            ))
        cursor_sec += duration

    phrases = group_cues_into_phrases(global_cues, language=lang)
    # Clamp final phrase end strictly to cumulative audio duration.
    for p_idx, phrase in enumerate(phrases):
        if p_idx < len(phrases) - 1:
            phrase.end_sec = min(phrase.end_sec, phrases[p_idx + 1].start_sec)
        else:
            phrase.end_sec = min(phrase.end_sec, cursor_sec)
        phrase.end_sec = max(phrase.start_sec + 0.05, round(phrase.end_sec, 4))

    strategy = _aggregate_video_strategy(scene_timings)
    return VideoCaptionPlan(
        language=lang,
        strategy=strategy,
        cues=global_cues,
        phrases=phrases,
        scene_timings=scene_timings,
    )


def format_karaoke_phrase(phrase: CaptionPhrase) -> str:
    """Format a CaptionPhrase into ASS karaoke text anchored to absolute timeline centiseconds.

    Cumulative rounding (end_cs = round(abs_end_sec * 100)) guarantees that centisecond
    truncation errors never accumulate across words, and visible inter-word pauses >= 100ms
    become explicit silent wait tags rather than accelerating later word highlights.
    """
    if not phrase.cues:
        return ""
    start_cs = round(phrase.start_sec * 100)
    end_cs = max(start_cs + 1, round(phrase.end_sec * 100))
    cursor_cs = start_cs
    parts: list[str] = []

    count = len(phrase.cues)
    for idx, cue in enumerate(phrase.cues):
        word_start_cs = max(cursor_cs, round(cue.start_sec * 100))
        gap_cs = word_start_cs - cursor_cs
        if gap_cs >= _MID_PHRASE_PAUSE_TAG_THRESHOLD_CS:
            parts.append(f"{{\\k{gap_cs}}}")
            cursor_cs = word_start_cs

        is_last = idx == count - 1
        if is_last:
            target_end_cs = end_cs
        else:
            next_start_cs = round(phrase.cues[idx + 1].start_sec * 100)
            word_end_cs = round(cue.end_sec * 100)
            next_gap_cs = next_start_cs - word_end_cs
            # Small inter-word gaps (<100ms) fold cleanly into this word's slot so timing stays locked.
            target_end_cs = word_end_cs if next_gap_cs >= _MID_PHRASE_PAUSE_TAG_THRESHOLD_CS else next_start_cs

        remaining_words = count - idx - 1
        max_allowed = end_cs - remaining_words
        target_end_cs = min(max_allowed, max(cursor_cs + 1, target_end_cs))
        dur_cs = max(1, target_end_cs - cursor_cs)
        cursor_cs += dur_cs

        escaped = escape_ass_text(cue.text)
        sep = " " if not is_last else ""
        parts.append(f"{{\\kf{dur_cs}}}{escaped}{sep}")

    return "".join(parts)


def write_bilingual_ass(
    scenes: list[dict],
    audio_durations: list[float],
    ass_path: Path,
    *,
    caption_plan: VideoCaptionPlan | None = None,
) -> bool:
    """Write an ASS file containing language-routed headlines and synchronized karaoke captions."""
    events: list[str] = []
    cursor = 0.0
    for scene, dur in zip(scenes, audio_durations):
        if "_render_headline" in scene:
            headline = str(scene.get("_render_headline") or "").strip()
        else:
            headline = str(scene.get("headline") or "").strip()
        lang = str(scene.get("_render_language") or "").strip().lower()
        if headline:
            is_te = lang == "te" or bool(_TELUGU_RE.search(headline))
            default_size = HEADLINE_MAX_FONT_SIZE_TE if is_te else HEADLINE_MAX_FONT_SIZE_EN
            fitted = fit_headline_layout(headline, is_telugu=is_te, max_font=default_size)
            if fitted is not None:
                fitted_text, fitted_size = fitted
                style = "HeadlineTE" if is_te else "HeadlineEN"
                start_s = cursor
                end_s = cursor + max(0.2, dur)
                fs_override = f"\\fs{fitted_size}" if fitted_size < default_size else ""
                events.append(
                    f"Dialogue: 0,{format_ass_time(start_s)},{format_ass_time(end_s)},{style},,0,0,0,,"
                    f"{{\\fad(220,220){fs_override}}}{fitted_text}"
                )
        cursor += dur

    if caption_plan is not None:
        cap_style = "CaptionTE" if caption_plan.language == "te" else "CaptionEN"
        for phrase in caption_plan.phrases:
            karaoke_text = format_karaoke_phrase(phrase)
            if not karaoke_text:
                continue
            events.append(
                f"Dialogue: 1,{format_ass_time(phrase.start_sec)},{format_ass_time(phrase.end_sec)},{cap_style},,0,0,0,,"
                f"{karaoke_text}"
            )

    if not events:
        return False

    # SecondaryColour (&H00FFFFFF) renders upcoming words crisp white;
    # PrimaryColour (&H0000EAFF) sweeps bright gold across the active spoken word via \kf.
    content = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {VIDEO_WIDTH}\n"
        f"PlayResY: {VIDEO_HEIGHT}\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: HeadlineEN,{FONT_EN},{HEADLINE_MAX_FONT_SIZE_EN},&H00FFFFFF,&H000000FF,&H00000000,&H99080F1E,-1,0,0,0,100,100,0,0,3,{HEADLINE_OUTLINE_PX},0,2,{HEADLINE_MARGIN_X},{HEADLINE_MARGIN_X},240,1\n"
        f"Style: HeadlineTE,{FONT_TE},{HEADLINE_MAX_FONT_SIZE_TE},&H00FFFFFF,&H000000FF,&H00000000,&H99080F1E,-1,0,0,0,100,100,0,0,3,{HEADLINE_OUTLINE_PX},0,2,{HEADLINE_MARGIN_X},{HEADLINE_MARGIN_X},240,1\n"
        f"Style: CaptionEN,{FONT_EN},64,&H0000EAFF,&H00FFFFFF,&H00121212,&HB0060B16,-1,0,0,0,100,100,0,0,1,4,2,2,80,80,450,1\n"
        f"Style: CaptionTE,{FONT_TE},62,&H0000EAFF,&H00FFFFFF,&H00121212,&HB0060B16,-1,0,0,0,100,100,0,0,1,4,2,2,80,80,450,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events)
        + "\n"
    )
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(content, encoding="utf-8-sig")
    return True
