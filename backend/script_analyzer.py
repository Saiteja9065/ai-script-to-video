import json
import re
import requests
from backend.config import (
    DEFAULT_MOTION,
    DEFAULT_TRANSITION,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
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
        "narration_en": chunk,
        "narration_te": "",
        "visual_prompt": f"Vertical cinematic illustration representing: {chunk[:220]}",
        "headline": derive_english_headline(chunk, i + 1),
        "headline_te": "",
        "motion": MOTION_CYCLE[i % len(MOTION_CYCLE)],
        "transition": normalize_transition(DEFAULT_TRANSITION),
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
        if any(k in data for k in ("narration_te", "telugu", "translation", "headline_te")):
            return [data]
    return []


def _call_ollama_for_scenes(base_scenes: list[dict], require_telugu: bool) -> list[dict]:
    """Ask Ollama to enrich fixed deterministic scenes without altering narration_en."""
    scene_input = [
        {"scene_number": s["scene_number"], "narration_en": s["narration_en"]}
        for s in base_scenes
    ]
    telugu_rule = (
        "Translate every scene's narration_en completely into natural Telugu script in narration_te "
        "(never empty, never English)."
        if require_telugu
        else "Provide narration_te in Telugu if helpful, or empty string."
    )
    prompt = (
        f'Return JSON {{"scenes":[...]}} with {len(scene_input)} items matching scene_number in order.\n'
        "Keys per item: scene_number, narration_te (natural Telugu script translation), "
        "headline (2-4 English words in Latin letters), headline_te (2-4 Telugu words in Telugu script), "
        "visual_prompt (short concrete scene art description without text).\n"
        f"{telugu_rule}\n"
        f"Scenes: {json.dumps(scene_input, ensure_ascii=False)}"
    )
    num_predict = max(250, len(base_scenes) * 200)
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": num_predict},
        },
        timeout=OLLAMA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    raw = response.json().get("response", "")
    data = json.loads(raw)
    returned = _extract_scene_items(data)
    if not returned:
        raise ValueError("Ollama returned an empty scene list")
    return returned


def _translate_single_scene(scene: dict, require_telugu: bool) -> dict:
    """Focused single-scene Ollama call used when batch JSON omits or mangles a scene."""
    prompt = (
        f"Translate scene {scene['scene_number']} into natural Telugu and describe the visual.\n"
        "Return a JSON object with keys: scene_number, narration_te (Telugu script translation of the English text), "
        "headline (2-4 English words), headline_te (2-4 Telugu words), visual_prompt (short visual scene description).\n"
        f"English narration: {json.dumps(scene['narration_en'], ensure_ascii=False)}"
    )
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_predict": 240},
        },
        timeout=OLLAMA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    raw = response.json().get("response", "")
    data = json.loads(raw)
    items = _extract_scene_items(data)
    if not items:
        raise ValueError(f"Ollama returned empty data for scene {scene['scene_number']}")
    merged = _merge_ollama_enrichment([scene], items)
    result = merged[0]
    if require_telugu and not is_valid_telugu_translation(result["narration_te"], result["narration_en"]):
        raise ValueError(f"Invalid Telugu translation for scene {scene['scene_number']}: {result['narration_te']!r}")
    return result


def _merge_ollama_enrichment(base_scenes: list[dict], returned: list[dict]) -> list[dict]:
    """Merge Ollama enrichment onto deterministic base_scenes while keeping original narration_en."""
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

        en = base["narration_en"]
        te = str(raw.get("narration_te") or raw.get("telugu") or raw.get("translation") or "").strip()
        raw_headline_en = str(raw.get("headline") or "").strip()
        raw_headline_te = str(raw.get("headline_te") or "").strip()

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
            "narration_en": en,
            "narration_te": te,
            "visual_prompt": raw_vp,
            "headline": headline_en,
            "headline_te": headline_te,
            "motion": normalize_motion(raw.get("motion"), num),
            "transition": normalize_transition(raw.get("transition")),
        })
    return merged


def analyze_script(script: str, max_scenes: int = 6, require_telugu: bool = True) -> list[dict]:
    base_scenes = _fallback_plan(script, max_scenes)
    merged: list[dict] = list(base_scenes)
    batch_error: Exception | None = None

    try:
        returned = _call_ollama_for_scenes(base_scenes, require_telugu=require_telugu)
        merged = _merge_ollama_enrichment(base_scenes, returned)
    except Exception as exc:
        batch_error = exc
        print(f"Batch scene analysis incomplete; attempting per-scene fallback: {exc}")

    if require_telugu:
        for i, scene in enumerate(merged):
            if not is_valid_telugu_translation(scene["narration_te"], scene["narration_en"]):
                try:
                    merged[i] = _translate_single_scene(base_scenes[i], require_telugu=True)
                except Exception as exc:
                    print(f"Per-scene Telugu translation failed for scene {scene['scene_number']}: {exc}")
                    break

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
