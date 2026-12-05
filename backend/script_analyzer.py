import json
import re
import time
import requests
from backend.config import (
    DEFAULT_MOTION,
    DEFAULT_TRANSITION,
    ENGLISH_VOICE,
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    TELUGU_TRANSLATION_BATCH_SIZE,
    TELUGU_VOICE,
)
from backend.duration_planner import (
    StageProfiler,
    compute_condense_word_budgets,
    compute_scene_word_budgets,
    count_words,
    estimate_text_duration,
    sanitize_expansion,
    validate_telugu_scene_alignment,
)

MOTION_CYCLE = (
    "ken_burns",
    "zoom_in",
    "pan_right",
    "zoom_out",
    "pan_left",
    "pan_up",
    "pan_down",
)

MOTION_ALIASES = {
    "zoom_in": "zoom_in",
    "slow_zoom": "zoom_in",
    "zoom_out": "zoom_out",
    "pan_left": "pan_left",
    "pan_right": "pan_right",
    "pan_up": "pan_up",
    "pan_down": "pan_down",
    "ken_burns": "ken_burns",
}

TRANSITION_ALIASES = {
    "fade": "fade",
    "dissolve": "dissolve",
    "slide_left": "slideleft",
    "slideleft": "slideleft",
    "slide_right": "slideright",
    "slideright": "slideright",
    "wipe": "wipeleft",
    "wipe_left": "wipeleft",
    "wipeleft": "wipeleft",
    "wipe_right": "wiperight",
    "wiperight": "wiperight",
}

_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


class ScenePlanningWarning(RuntimeError):
    """Raised when a scene plan cannot provide the requested Telugu translation."""


def contains_telugu(text: str | None) -> bool:
    return bool(_TELUGU_RE.search(str(text or "")))


def is_valid_english_headline(text: str | None) -> bool:
    """Return True if text is non-empty Latin-script English without Telugu/non-Latin letters."""
    s = str(text or "").strip()
    if not s or contains_telugu(s) or not _LATIN_LETTER_RE.search(s):
        return False
    return not any(ch.isalpha() and ord(ch) > 0x024F for ch in s)


def is_valid_telugu_headline(text: str | None) -> bool:
    """Return True if text contains Telugu-script characters."""
    s = str(text or "").strip()
    return bool(s and contains_telugu(s))


def is_valid_telugu_translation(text: str | None, source_en: str = "") -> bool:
    """Ensure Telugu narration is non-empty, contains Telugu script, and is not copied English."""
    s = str(text or "").strip()
    if not s or not contains_telugu(s):
        return False
    if source_en and s.lower() == source_en.strip().lower():
        return False
    return True


def derive_english_headline(narration_en: str, scene_index: int = 1) -> str:
    """Derive a concise English headline from narration_en when the LLM headline is invalid."""
    text = str(narration_en or "").strip()
    if text:
        clause = re.split(r"[.!?,;:\n]+", text, maxsplit=1)[0].strip()
        words = [w for w in clause.split() if _LATIN_LETTER_RE.search(w) or w.isalnum()]
        selected: list[str] = []
        for word in words:
            candidate = " ".join([*selected, word])
            if len(candidate) > 38 and selected:
                break
            selected.append(word)
            if len(selected) >= 5:
                break
        if selected:
            headline = " ".join(selected).strip(" -–—,:;.")
            if is_valid_english_headline(headline):
                return headline
    return f"Scene {scene_index}"


def derive_telugu_headline(narration_te: str, scene_index: int = 1, skip_words: int = 0) -> str:
    """Derive a concise Telugu headline from narration_te when missing or duplicated."""
    text = str(narration_te or "").strip()
    if text and contains_telugu(text):
        clauses = [c.strip() for c in re.split(r"[.!?,।\n]+", text) if c.strip() and contains_telugu(c)]
        words = (clauses[0] if clauses else text).split()
        if skip_words and len(words) > skip_words:
            words = words[skip_words:]
        selected: list[str] = []
        for word in words:
            candidate = " ".join([*selected, word])
            if len(candidate) > 38 and selected:
                break
            selected.append(word)
            if len(selected) >= 5:
                break
        if selected:
            candidate = " ".join(selected).strip(" -–—,:;.।")
            if contains_telugu(candidate):
                return candidate
    return f"దృశ్యం {scene_index}"


def normalize_motion(value: str | None, scene_index: int = 1) -> str:
    """Normalize a motion label to a supported camera preset."""
    key = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in MOTION_ALIASES:
        # Cycle varied motion presets when LLM returns the generic legacy label.
        if key == "slow_zoom":
            return MOTION_CYCLE[(scene_index - 1) % len(MOTION_CYCLE)]
        return MOTION_ALIASES[key]
    if DEFAULT_MOTION in MOTION_ALIASES:
        return MOTION_CYCLE[(scene_index - 1) % len(MOTION_CYCLE)]
    return "ken_burns"


def normalize_transition(value: str | None) -> str:
    """Normalize a transition name to a supported FFmpeg xfade transition."""
    key = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return TRANSITION_ALIASES.get(key, TRANSITION_ALIASES.get(DEFAULT_TRANSITION, "fade"))


def split_sentences(script: str) -> list[str]:
    """Deterministically split a script into ordered non-empty sentences."""
    lines = [ln.strip() for ln in script.strip().splitlines() if ln.strip()]
    sentences: list[str] = []
    for line in lines:
        parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", line) if p.strip()]
        sentences.extend(parts)
    if not sentences and script.strip():
        sentences = [script.strip()]
    return sentences


def _fallback_plan(script: str, max_scenes: int) -> list[dict]:
    """Deterministically distribute all original sentences in order across <= max_scenes."""
    sentences = split_sentences(script)
    target_scenes = max(1, min(max_scenes, len(sentences)))
    base_count, remainder = divmod(len(sentences), target_scenes)
    chunks: list[str] = []
    cursor = 0
    for idx in range(target_scenes):
        count = base_count + (1 if idx < remainder else 0)
        chunks.append(" ".join(sentences[cursor:cursor + count]))
        cursor += count

    return [{
        "scene_number": i + 1,
        "source_text_en": chunk,
        "expansion_en": "",
        "narration_en": chunk,
        "narration_te": "",
        "visual_prompt": f"Vertical cinematic illustration representing: {chunk[:220]}",
        "headline": derive_english_headline(chunk, i + 1),
        "headline_te": "",
        "motion": MOTION_CYCLE[i % len(MOTION_CYCLE)],
        "transition": normalize_transition(DEFAULT_TRANSITION),
        "estimated_duration_en": estimate_text_duration(chunk, "en", ENGLISH_VOICE),
        "estimated_duration_te": 0.0,
    } for i, chunk in enumerate(chunks)]


def deduplicate_telugu_headlines(scenes: list[dict]) -> list[dict]:
    """Replace repeated Telugu headlines across scenes that have distinct narrations."""
    seen: dict[str, tuple[str, str]] = {}
    result: list[dict] = []
    for index, scene in enumerate(scenes, start=1):
        copy = dict(scene)
        te_narration = str(copy.get("narration_te") or "").strip()
        en_narration = str(copy.get("narration_en") or "").strip()
        headline_te = str(copy.get("headline_te") or "").strip()

        if not is_valid_telugu_headline(headline_te):
            headline_te = derive_telugu_headline(te_narration, index) if te_narration else ""

        if headline_te:
            norm_key = headline_te.casefold()
            narration_sig = (en_narration.casefold(), te_narration.casefold())
            if norm_key in seen and seen[norm_key] != narration_sig and te_narration:
                # Generate a distinct fallback from this scene's own Telugu narration.
                alt = derive_telugu_headline(te_narration, index)
                if alt.casefold() in seen:
                    alt = derive_telugu_headline(te_narration, index, skip_words=2)
                if alt.casefold() in seen:
                    alt = f"{alt} ({index})"
                headline_te = alt
            seen[headline_te.casefold()] = narration_sig

        copy["headline_te"] = headline_te
        result.append(copy)
    return result


def _extract_scene_items(data) -> list[dict]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        scenes = data.get("scenes")
        if isinstance(scenes, list) and scenes:
            return [item for item in scenes if isinstance(item, dict)]
        if any(k in data for k in ("narration_te", "telugu", "translation", "headline_te", "expansion_en")):
            return [data]
    return []


def _parse_ollama_json(raw: str):
    """Parse Ollama JSON output, stripping markdown code fences if present."""
    text = str(raw or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        if fenced != text:
            return json.loads(fenced)
        raise


def _post_ollama(
    prompt: str,
    temperature: float,
    num_predict: int,
    profiler: StageProfiler | None = None,
    stage: str = "ollama_call",
) -> dict:
    """Execute one Ollama JSON generation request with keep_alive and stage timing."""
    t0 = time.perf_counter()
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"temperature": temperature, "num_predict": num_predict},
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        raw = response.json().get("response", "")
        return _parse_ollama_json(raw)
    finally:
        if profiler is not None:
            profiler.record(stage, time.perf_counter() - t0, calls=1)


def _call_ollama_for_scenes(
    base_scenes: list[dict],
    require_telugu: bool,
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Ask Ollama to enrich fixed deterministic scenes without altering narration_en."""
    scene_input = [
        {"scene_number": s["scene_number"], "narration_en": s["narration_en"]}
        for s in base_scenes
    ]
    telugu_rule = (
        "Translate every scene's narration_en completely into natural Telugu script in narration_te "
        "(never empty, never English) and provide headline_te in Telugu script."
        if require_telugu
        else "English-only mode: leave narration_te and headline_te as empty strings."
    )
    prompt = (
        f'Return JSON {{"scenes":[...]}} with {len(scene_input)} items matching scene_number in order.\n'
        "Keys per item: scene_number, narration_te (natural Telugu script translation), "
        "headline (2-4 English words in Latin letters), headline_te (2-4 Telugu words in Telugu script), "
        "visual_prompt (short concrete scene art description without text).\n"
        f"{telugu_rule}\n"
        f"Scenes: {json.dumps(scene_input, ensure_ascii=False)}"
    )
    num_predict = min(1600, max(500, len(base_scenes) * 260))
    data = _post_ollama(
        prompt,
        temperature=0.2,
        num_predict=num_predict,
        profiler=profiler,
        stage="ollama_scene_planning",
    )
    returned = _extract_scene_items(data)
    if not returned:
        raise ValueError("Ollama returned an empty scene list")
    return returned


def _call_ollama_for_expansion(
    base_scenes: list[dict],
    budgets: list[dict],
    require_telugu: bool,
    existing_expansions: list[str] | None = None,
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Ask Ollama for meaningful per-scene English expansion (separated from Telugu translation)."""
    scene_input = []
    for idx, (s, b) in enumerate(zip(base_scenes, budgets)):
        src = s.get("source_text_en") or s["narration_en"]
        cur = s.get("narration_en") or src
        target_words = max(14, b["additional_words"] + 2)
        target_sentences = max(2 if target_words >= 18 else 1, min(3, round(target_words / 11)))
        item = {
            "scene_number": s["scene_number"],
            "source_text_en": cur if (existing_expansions and existing_expansions[idx]) else src,
            "new_sentences_needed": target_sentences,
            "new_words_target": target_words,
        }
        scene_input.append(item)

    total_add = sum(item["new_words_target"] for item in scene_input)
    translation_note = (
        "- Keep English wording clear and natural so a subsequent Telugu translation preserves every idea."
        if require_telugu
        else "- English-only mode: do not generate Telugu text."
    )
    prompt = (
        f'Return JSON {{"scenes":[...]}} with {len(scene_input)} items matching scene_number in order.\n'
        "Keys per item: scene_number, expansion_en, headline (2-4 English words), "
        "visual_prompt (short scene art description without text).\n"
        "Rules for expansion_en:\n"
        "- Write new_sentences_needed complete, original English sentences (about new_words_target words) that naturally follow source_text_en.\n"
        "- Start with a fresh subject or perspective; NEVER start with or repeat the words of source_text_en.\n"
        "- Do NOT invent statistics, percentages, years, dollar amounts, or unsupported facts.\n"
        "- Keep the original narrative tone and scene meaning.\n"
        f"{translation_note}\n"
        f"Scenes: {json.dumps(scene_input, ensure_ascii=False)}"
    )
    num_predict = min(1100, max(350, len(base_scenes) * 120 + int(total_add * 3)))
    data = _post_ollama(
        prompt,
        temperature=0.3,
        num_predict=num_predict,
        profiler=profiler,
        stage="english_expansion",
    )
    returned = _extract_scene_items(data)
    if not returned:
        raise ValueError("Ollama returned an empty expansion scene list")
    return returned


def _translate_scenes_batch(
    scenes: list[dict],
    profiler: StageProfiler | None = None,
    concise_mode: bool = False,
    batch_size: int | None = None,
) -> list[dict]:
    """Dedicated sequential Telugu translation stage using bounded chunks for CPU reliability."""
    if not scenes:
        return scenes

    chunk_limit = max(1, int(batch_size or TELUGU_TRANSLATION_BATCH_SIZE))
    style_note = (
        "Keep every sentence's meaning intact while phrasing the Telugu concisely and naturally (avoid wordy repetition)."
        if concise_mode
        else "Translate EVERY sentence of narration_en completely and naturally into Telugu script (do not omit expanded sentences)."
    )

    updated = [dict(scene) for scene in scenes]
    for start in range(0, len(updated), chunk_limit):
        chunk = updated[start:start + chunk_limit]
        chunk_input = [
            {"scene_number": s["scene_number"], "narration_en": s["narration_en"]}
            for s in chunk
        ]
        prompt = (
            f'Translate all {len(chunk_input)} scenes into Telugu. Return JSON {{"scenes":[...]}} matching scene_number in order.\n'
            "Keys per item: scene_number, narration_te (complete Telugu script translation), headline_te (2-4 Telugu words in Telugu script).\n"
            f"Rule: {style_note}\n"
            f"Scenes: {json.dumps(chunk_input, ensure_ascii=False)}"
        )
        chunk_en_words = sum(count_words(s.get("narration_en", "")) for s in chunk)
        if len(chunk) == 1:
            # CPU Telugu BPE expansion can exceed 17 tokens/EN word; keep floor >=800 to avoid truncation.
            num_predict = min(1200, max(800, chunk_en_words * 28))
        else:
            num_predict = min(1800, max(950, chunk_en_words * 24))

        try:
            data = _post_ollama(
                prompt,
                temperature=0.2,
                num_predict=num_predict,
                profiler=profiler,
                stage="telugu_translation",
            )
            returned = _extract_scene_items(data)
            if not returned:
                continue
            merged_chunk = _merge_ollama_enrichment(chunk, returned, allow_expansion=False)
            for offset, merged_scene in enumerate(merged_chunk):
                if is_valid_telugu_translation(merged_scene.get("narration_te"), merged_scene.get("narration_en", "")):
                    updated[start + offset] = merged_scene
        except Exception as exc:
            scene_nums = [s.get("scene_number") for s in chunk]
            print(f"Batch Telugu translation chunk failed for scene(s) {scene_nums}: {exc}")

    return updated


def _translate_single_scene(
    scene: dict,
    require_telugu: bool,
    profiler: StageProfiler | None = None,
    stage: str = "translation_repair",
) -> dict:
    """Focused minimal-key single-scene Ollama call used when a scene failed or misaligned."""
    prompt = (
        f"Translate EVERY sentence of scene {scene['scene_number']} into complete, natural Telugu script.\n"
        "Return a JSON object with ONLY keys: scene_number, narration_te (complete Telugu script translation of ALL English sentences), "
        "headline_te (2-4 Telugu words in Telugu script).\n"
        f"English narration: {json.dumps(scene['narration_en'], ensure_ascii=False)}"
    )
    num_predict = min(1200, max(800, count_words(scene["narration_en"]) * 28))
    last_err: Exception | None = None
    for attempt in range(2):
        try:
            data = _post_ollama(
                prompt,
                temperature=0.2,
                num_predict=min(1400, num_predict + attempt * 250),
                profiler=profiler,
                stage=stage,
            )
            items = _extract_scene_items(data)
            if not items:
                raise ValueError(f"Ollama returned empty data for scene {scene['scene_number']}")
            raw_te = str(items[0].get("narration_te") or items[0].get("telugu") or items[0].get("translation") or "").strip()
            if require_telugu and not is_valid_telugu_translation(raw_te, scene["narration_en"]):
                raise ValueError(
                    f"Invalid Telugu translation for scene {scene['scene_number']} (empty_or_invalid): {raw_te!r}"
                )
            merged = _merge_ollama_enrichment([scene], items, allow_expansion=False)
            result = merged[0]
            if require_telugu:
                ok, reason = validate_telugu_scene_alignment(result["narration_en"], result["narration_te"])
                if not is_valid_telugu_translation(result["narration_te"], result["narration_en"]):
                    raise ValueError(
                        f"Invalid Telugu translation for scene {scene['scene_number']} ({reason}): {result['narration_te']!r}"
                    )
            return result
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
    raise last_err or ValueError(f"Translation failed for scene {scene['scene_number']}")


def _merge_ollama_enrichment(
    base_scenes: list[dict],
    returned: list[dict],
    allow_expansion: bool = False,
) -> list[dict]:
    """Merge Ollama enrichment onto deterministic base_scenes while keeping source_text_en verbatim."""
    by_num: dict[int, dict] = {}
    for pos, item in enumerate(returned):
        if not isinstance(item, dict):
            continue
        raw_num = item.get("scene_number")
        try:
            num = int(raw_num) if raw_num is not None else (pos + 1)
        except (TypeError, ValueError):
            num = pos + 1
        if num not in by_num:
            by_num[num] = item

    merged: list[dict] = []
    for pos, base in enumerate(base_scenes):
        num = base["scene_number"]
        raw = by_num.get(num)
        if raw is None and pos < len(returned) and isinstance(returned[pos], dict):
            if len(returned) == len(base_scenes) or not any(
                isinstance(r, dict) and r.get("scene_number") is not None for r in returned
            ):
                raw = returned[pos]
        raw = raw or {}

        source_en = base.get("source_text_en") or base["narration_en"]
        prior_expansion = base.get("expansion_en", "")
        if allow_expansion:
            new_part = sanitize_expansion(
                source_en,
                str(raw.get("expansion_en") or "").strip(),
                existing_expansion_en=prior_expansion,
            )
            expansion_en = f"{prior_expansion} {new_part}".strip() if prior_expansion else new_part
            en = f"{source_en} {expansion_en}".strip()
        else:
            expansion_en = prior_expansion
            en = base["narration_en"]

        te = str(raw.get("narration_te") or raw.get("telugu") or raw.get("translation") or "").strip()
        if not te and (not allow_expansion or en == base.get("narration_en")):
            te = str(base.get("narration_te") or "").strip()
        raw_headline_en = str(raw.get("headline") or "").strip()
        raw_headline_te = str(raw.get("headline_te") or "").strip()
        if not raw_headline_en and is_valid_english_headline(base.get("headline")):
            raw_headline_en = str(base.get("headline") or "").strip()
        if not raw_headline_te and (not allow_expansion or en == base.get("narration_en")):
            raw_headline_te = str(base.get("headline_te") or "").strip()

        # Rescue Telugu headline if Ollama accidentally wrote Telugu into the English headline slot.
        if contains_telugu(raw_headline_en) and not is_valid_telugu_headline(raw_headline_te):
            raw_headline_te = raw_headline_en

        headline_en = (
            raw_headline_en
            if is_valid_english_headline(raw_headline_en)
            else derive_english_headline(en, num)
        )
        headline_te = (
            raw_headline_te
            if is_valid_telugu_headline(raw_headline_te)
            else (derive_telugu_headline(te, num) if contains_telugu(te) else "")
        )

        raw_vp = str(raw.get("visual_prompt") or "").strip()
        if not raw_vp or "detailed visual description" in raw_vp.lower() or raw_vp.startswith("<"):
            raw_vp = base["visual_prompt"]

        merged.append({
            "scene_number": num,
            "source_text_en": source_en,
            "expansion_en": expansion_en,
            "narration_en": en,
            "narration_te": te,
            "visual_prompt": raw_vp,
            "headline": headline_en,
            "headline_te": headline_te,
            "motion": normalize_motion(raw.get("motion") or base.get("motion"), num),
            "transition": normalize_transition(raw.get("transition") or base.get("transition")),
            "estimated_duration_en": estimate_text_duration(en, "en", ENGLISH_VOICE),
            "estimated_duration_te": estimate_text_duration(te, "te", TELUGU_VOICE) if te else 0.0,
        })
    return merged


def _ensure_complete_telugu(
    merged: list[dict],
    require_telugu: bool,
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Translate only pending scenes in sequential chunks and selectively repair failed scenes."""
    if not require_telugu:
        return merged

    out = list(merged)
    pending_indices = [
        i
        for i, scene in enumerate(out)
        if not is_valid_telugu_translation(scene.get("narration_te"), scene.get("narration_en", ""))
        or not validate_telugu_scene_alignment(scene.get("narration_en", ""), scene.get("narration_te", ""))[0]
    ]
    if pending_indices:
        try:
            batch_subset = [out[i] for i in pending_indices]
            translated_subset = _translate_scenes_batch(batch_subset, profiler=profiler)
            for idx, translated_scene in zip(pending_indices, translated_subset):
                new_te = translated_scene.get("narration_te", "")
                en_text = translated_scene.get("narration_en", "")
                if not is_valid_telugu_translation(new_te, en_text):
                    continue
                was_valid = is_valid_telugu_translation(out[idx].get("narration_te"), en_text)
                now_aligned = validate_telugu_scene_alignment(en_text, new_te)[0]
                if not was_valid or now_aligned or count_words(new_te) >= count_words(out[idx].get("narration_te", "")):
                    out[idx] = translated_scene
        except Exception as exc:
            print(f"Batch Telugu translation fallback triggered: {exc}")

    for i, scene in enumerate(out):
        if (
            is_valid_telugu_translation(scene.get("narration_te"), scene.get("narration_en", ""))
            and validate_telugu_scene_alignment(scene.get("narration_en", ""), scene.get("narration_te", ""))[0]
        ):
            continue
        ok, reason = validate_telugu_scene_alignment(scene.get("narration_en", ""), scene.get("narration_te", ""))
        try:
            repaired = _translate_single_scene(
                scene,
                require_telugu=True,
                profiler=profiler,
                stage="translation_repair",
            )
            prev_words = count_words(scene.get("narration_te", ""))
            if not is_valid_telugu_translation(scene["narration_te"], scene["narration_en"]) or count_words(repaired["narration_te"]) >= prev_words:
                out[i] = repaired
        except Exception as exc:
            print(f"Per-scene Telugu translation failed for scene {scene['scene_number']} ({reason}): {exc}")
            if not is_valid_telugu_translation(scene["narration_te"], scene["narration_en"]):
                break
    return out


def analyze_script(
    script: str,
    max_scenes: int = 6,
    require_telugu: bool = True,
    duration_mode: str = "preserve_script",
    target_duration_seconds: int | None = 60,
    profiler: StageProfiler | None = None,
) -> list[dict]:
    t0_plan = time.perf_counter()
    base_scenes = _fallback_plan(script, max_scenes)
    if profiler is not None:
        profiler.record("ollama_scene_planning", time.perf_counter() - t0_plan, calls=0)

    merged: list[dict] = list(base_scenes)
    batch_error: Exception | None = None

    wants_expansion = duration_mode == "expand_to_target" and bool(target_duration_seconds)
    budgets = (
        compute_scene_word_budgets(base_scenes, int(target_duration_seconds or 60), ENGLISH_VOICE)
        if wants_expansion
        else []
    )
    needs_words = wants_expansion and sum(b["additional_words"] for b in budgets) > 0

    try:
        if needs_words:
            returned = _call_ollama_for_expansion(
                base_scenes,
                budgets,
                require_telugu=require_telugu,
                profiler=profiler,
            )
            merged = _merge_ollama_enrichment(base_scenes, returned, allow_expansion=True)
        else:
            returned = _call_ollama_for_scenes(
                base_scenes,
                require_telugu=require_telugu,
                profiler=profiler,
            )
            merged = _merge_ollama_enrichment(base_scenes, returned, allow_expansion=False)
    except Exception as exc:
        batch_error = exc
        print(f"Batch scene analysis incomplete; attempting per-scene fallback: {exc}")

    merged = _ensure_complete_telugu(merged, require_telugu=require_telugu, profiler=profiler)
    merged = deduplicate_telugu_headlines(merged)
    if not require_telugu or all(
        is_valid_telugu_translation(s["narration_te"], s["narration_en"]) for s in merged
    ):
        return merged

    if batch_error is not None:
        print(f"Scene analysis unavailable; using fallback plan: {batch_error}")
    raise ScenePlanningWarning(
        "Telugu translation is unavailable. Ollama must return a Telugu translation "
        "for every scene; no Telugu audio was generated. "
        f"English fallback plan contains {len(base_scenes)} scene(s)."
    )


def expand_scenes_further(
    scenes: list[dict],
    target_duration_seconds: int,
    actual_en_duration: float,
    require_telugu: bool = True,
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Perform at most one closed-loop expansion pass calibrated from measured audio speed."""
    total_words = sum(count_words(s.get("narration_en", "")) for s in scenes)
    observed_wps = total_words / max(0.5, actual_en_duration) if actual_en_duration > 0 else None
    budgets = compute_scene_word_budgets(
        scenes,
        target_duration_seconds,
        ENGLISH_VOICE,
        observed_wps=observed_wps,
    )
    if sum(b["additional_words"] for b in budgets) <= 0:
        return scenes

    existing_expansions = [str(s.get("expansion_en") or "") for s in scenes]
    returned = _call_ollama_for_expansion(
        scenes,
        budgets,
        require_telugu=require_telugu,
        existing_expansions=existing_expansions,
        profiler=profiler,
    )
    expanded = _merge_ollama_enrichment(scenes, returned, allow_expansion=True)
    # Force re-translation for scenes whose English narration actually grew.
    for idx, (old_s, new_s) in enumerate(zip(scenes, expanded)):
        if new_s["narration_en"] != old_s.get("narration_en"):
            if new_s.get("narration_te") == old_s.get("narration_te"):
                expanded[idx]["narration_te"] = ""
    expanded = _ensure_complete_telugu(expanded, require_telugu=require_telugu, profiler=profiler)
    expanded = deduplicate_telugu_headlines(expanded)
    if require_telugu and any(
        not is_valid_telugu_translation(s["narration_te"], s["narration_en"]) for s in expanded
    ):
        raise ScenePlanningWarning(
            "Telugu translation is unavailable after expansion pass."
        )
    return expanded


def _call_ollama_for_condense(
    scenes_to_condense: list[tuple[dict, int]],
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Ask Ollama to tighten ONLY expansion_en without altering source_text_en."""
    scene_input = [
        {
            "scene_number": s["scene_number"],
            "source_text_en": s["source_text_en"],
            "current_expansion_en": s["expansion_en"],
            "target_expansion_words": max(6, target_w),
        }
        for s, target_w in scenes_to_condense
    ]
    prompt = (
        f'Return JSON {{"scenes":[...]}} with {len(scene_input)} items matching scene_number.\n'
        "Keys per item: scene_number, expansion_en (tighter English continuation of source_text_en around target_expansion_words words).\n"
        "Rules:\n"
        "- Preserve the scene's meaning without repeating source_text_en.\n"
        "- Do not invent numbers or facts.\n"
        f"Scenes: {json.dumps(scene_input, ensure_ascii=False)}"
    )
    data = _post_ollama(
        prompt,
        temperature=0.2,
        num_predict=min(900, max(260, len(scene_input) * 140)),
        profiler=profiler,
        stage="english_expansion",
    )
    return _extract_scene_items(data)


def condense_expansion_scenes(
    scenes: list[dict],
    target_duration_seconds: int,
    actual_en_duration: float,
    require_telugu: bool = True,
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Tighten generated expansion_en (never source_text_en) when English overshoots target."""
    if not any(str(s.get("expansion_en") or "").strip() for s in scenes):
        return scenes

    budgets = compute_condense_word_budgets(
        scenes,
        target_duration_seconds,
        actual_en_duration,
        ENGLISH_VOICE,
    )
    updated: list[dict] = []
    llm_needed: list[tuple[dict, int]] = []

    for scene, budget in zip(scenes, budgets):
        copy = dict(scene)
        src = str(copy.get("source_text_en") or copy.get("narration_en") or "").strip()
        exp = str(copy.get("expansion_en") or "").strip()
        target_exp_w = budget["target_expansion_words"]
        if not exp or count_words(exp) <= target_exp_w:
            updated.append(copy)
            continue

        # Step 1: Try deterministic trimming of trailing expansion sentences (zero LLM cost).
        exp_sentences = split_sentences(exp)
        if len(exp_sentences) > 1:
            kept: list[str] = []
            for sent in exp_sentences:
                cand = " ".join([*kept, sent])
                if target_exp_w == 0:
                    break
                if count_words(cand) <= target_exp_w or not kept:
                    kept.append(sent)
                else:
                    break
            trimmed_exp = " ".join(kept).strip()
            copy["expansion_en"] = trimmed_exp
            copy["narration_en"] = f"{src} {trimmed_exp}".strip()
            copy["estimated_duration_en"] = estimate_text_duration(copy["narration_en"], "en", ENGLISH_VOICE)
            if copy["narration_en"] != scene.get("narration_en"):
                copy["narration_te"] = ""
            updated.append(copy)
            continue

        if target_exp_w == 0:
            copy["expansion_en"] = ""
            copy["narration_en"] = src
            copy["estimated_duration_en"] = estimate_text_duration(src, "en", ENGLISH_VOICE)
            if copy["narration_en"] != scene.get("narration_en"):
                copy["narration_te"] = ""
            updated.append(copy)
        else:
            updated.append(copy)
            llm_needed.append((copy, target_exp_w))

    if llm_needed:
        try:
            condensed_items = _call_ollama_for_condense(llm_needed, profiler=profiler)
            by_num = {int(it["scene_number"]): it for it in condensed_items if isinstance(it, dict) and "scene_number" in it}
            for idx, copy in enumerate(updated):
                num = copy["scene_number"]
                if num in by_num:
                    src = copy["source_text_en"]
                    new_exp = sanitize_expansion(src, str(by_num[num].get("expansion_en") or "").strip())
                    if new_exp and count_words(new_exp) < count_words(copy["expansion_en"]):
                        copy["expansion_en"] = new_exp
                        copy["narration_en"] = f"{src} {new_exp}".strip()
                        copy["estimated_duration_en"] = estimate_text_duration(copy["narration_en"], "en", ENGLISH_VOICE)
                        copy["narration_te"] = ""
                        updated[idx] = copy
        except Exception as exc:
            print(f"Expansion condense pass failed; keeping current expansion: {exc}")

    if require_telugu:
        updated = _ensure_complete_telugu(updated, require_telugu=True, profiler=profiler)
        updated = deduplicate_telugu_headlines(updated)
    return updated


def adjust_telugu_concise(
    scenes: list[dict],
    profiler: StageProfiler | None = None,
) -> list[dict]:
    """Tighten verbose Telugu phrasing while keeping full English meaning aligned."""
    if not scenes:
        return scenes
    adjusted = _translate_scenes_batch(scenes, profiler=profiler, concise_mode=True)
    adjusted = _ensure_complete_telugu(adjusted, require_telugu=True, profiler=profiler)
    adjusted = deduplicate_telugu_headlines(adjusted)
    return adjusted
