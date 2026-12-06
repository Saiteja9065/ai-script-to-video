import json
from unittest.mock import Mock

import pytest

from backend import main, script_analyzer
from backend.models import GenerateRequest

FOUR_SENTENCE_SCRIPT = (
    "A small act of kindness can transform a community. "
    "One person starts helping an elderly neighbour. "
    "Soon, more people join, and the entire street becomes stronger. "
    "Sometimes, one small action creates a much bigger change."
)


def _mock_ollama_response(payload: dict):
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"response": json.dumps(payload, ensure_ascii=False)}
    return resp


def test_four_sentence_input_produces_four_scenes_and_preserves_original_english(monkeypatch):
    # Even if Ollama tries to rewrite narration_en, original segmented English must be preserved.
    ollama_payload = {
        "scenes": [
            {
                "scene_number": 1,
                "narration_en": "Summarized line 1",
                "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు.",
                "visual_prompt": "Warm neighborhood street at dawn",
                "headline": "Power of Kindness",
                "headline_te": "దయ యొక్క శక్తి",
                "motion": "zoom_in",
                "transition": "fade",
            },
            {
                "scene_number": 2,
                "narration_en": "Summarized line 2",
                "narration_te": "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేయడం ప్రారంభిస్తాడు.",
                "visual_prompt": "Helping elderly neighbor with groceries",
                "headline": "Helping a Neighbour",
                "headline_te": "పొరుగువారికి సహాయం",
                "motion": "pan_right",
                "transition": "slideleft",
            },
            {
                "scene_number": 3,
                "narration_en": "Summarized line 3",
                "narration_te": "త్వరలోనే మరికొందరు చేరతారు మరియు వీధి మొత్తం బలపడుతుంది.",
                "visual_prompt": "Neighbors gathering together outdoors",
                "headline": "Community Joins In",
                "headline_te": "కలిసి వచ్చే సమాజం",
                "motion": "ken_burns",
                "transition": "dissolve",
            },
            {
                "scene_number": 4,
                "narration_en": "Summarized line 4",
                "narration_te": "కొన్నిసార్లు ఒక చిన్న చర్య పెద్ద మార్పును తెస్తుంది.",
                "visual_prompt": "Glowing community lantern evening",
                "headline": "Bigger Change Ahead",
                "headline_te": "చిన్న చర్యతో పెద్ద మార్పు",
                "motion": "zoom_out",
                "transition": "fade",
            },
        ]
    }
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        Mock(return_value=_mock_ollama_response(ollama_payload)),
    )

    scenes = script_analyzer.analyze_script(FOUR_SENTENCE_SCRIPT, max_scenes=6)
    assert len(scenes) == 4
    assert [s["narration_en"] for s in scenes] == [
        "A small act of kindness can transform a community.",
        "One person starts helping an elderly neighbour.",
        "Soon, more people join, and the entire street becomes stronger.",
        "Sometimes, one small action creates a much bigger change.",
    ]
    assert all(script_analyzer.is_valid_telugu_translation(s["narration_te"], s["narration_en"]) for s in scenes)


def test_more_sentences_than_max_scenes_are_grouped_without_content_loss(monkeypatch):
    sentences = [f"Sentence number {i} stays intact." for i in range(1, 8)]
    script = " ".join(sentences)
    ollama_payload = {
        "scenes": [
            {
                "scene_number": idx,
                "narration_te": (
                    f"భాగం {idx} లోని వాక్యాలు స్పష్టంగా చెక్కుచెదరకుండా ఉంటాయి. "
                    f"ఇక్కడ ప్రతి ఆలోచన క్రమంగా పూర్తి వివరణతో తెలుగులో అనువదించబడింది."
                ),
                "visual_prompt": f"Scene {idx}",
                "headline": f"Part {idx}",
                "headline_te": f"భాగం {idx}",
            }
            for idx in range(1, 4)
        ]
    }
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        Mock(return_value=_mock_ollama_response(ollama_payload)),
    )

    scenes = script_analyzer.analyze_script(script, max_scenes=3)
    assert len(scenes) == 3
    reconstructed = " ".join(s["narration_en"] for s in scenes)
    assert reconstructed == script
    for s in sentences:
        assert s in reconstructed


def test_missing_or_english_copied_telugu_translation_fails_explicitly(monkeypatch):
    # Case 1: Empty Telugu on one of multiple scenes even after repair.
    partial = {
        "scenes": [
            {"scene_number": 1, "narration_te": "మొదటి వాక్యం తెలుగు.", "headline": "One"},
            {"scene_number": 2, "narration_te": "", "headline": "Two"},
        ]
    }
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(return_value=_mock_ollama_response(partial)))
    with pytest.raises(script_analyzer.ScenePlanningWarning, match="Telugu translation is unavailable"):
        script_analyzer.analyze_script("First sentence. Second sentence.", max_scenes=4)

    # Case 2: English text copied verbatim into narration_te.
    copied = {
        "scenes": [
            {"scene_number": 1, "narration_te": "First sentence.", "headline": "One"},
        ]
    }
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(return_value=_mock_ollama_response(copied)))
    with pytest.raises(script_analyzer.ScenePlanningWarning, match="Telugu translation is unavailable"):
        script_analyzer.analyze_script("First sentence.", max_scenes=2)


def test_english_only_preserves_behavior_when_ollama_unavailable(monkeypatch):
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(side_effect=OSError("offline")))
    scenes = script_analyzer.analyze_script(FOUR_SENTENCE_SCRIPT, max_scenes=6, require_telugu=False)
    assert len(scenes) == 4
    assert " ".join(s["narration_en"] for s in scenes) == FOUR_SENTENCE_SCRIPT
    assert all(s["narration_te"] == "" for s in scenes)
    assert all(script_analyzer.is_valid_english_headline(s["headline"]) for s in scenes)


def test_telugu_headline_cannot_leak_into_english_output_and_rescues_headline_te(monkeypatch):
    ollama_payload = {
        "scenes": [
            {
                "scene_number": 1,
                "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు.",
                "visual_prompt": "Sunrise street",
                "headline": "ఒక చిన్న చర్య యొక్క దైవం",
                "headline_te": "",
            }
        ]
    }
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        Mock(return_value=_mock_ollama_response(ollama_payload)),
    )

    scenes = script_analyzer.analyze_script("A small act of kindness can transform a community.", max_scenes=2)
    assert script_analyzer.is_valid_english_headline(scenes[0]["headline"])
    assert not script_analyzer.contains_telugu(scenes[0]["headline"])
    assert scenes[0]["headline_te"] == "ఒక చిన్న చర్య యొక్క దైవం"

    # Also verify _prepare_render_scenes guards even raw/unnormalized scene dicts.
    raw_scenes = [{"narration_en": "Kindness transforms streets.", "narration_te": "దయ వీధులను మారుస్తుంది.", "headline": "దయ వీధులను"}]
    en_prepared = main._prepare_render_scenes(raw_scenes, "en")
    assert script_analyzer.is_valid_english_headline(en_prepared[0]["_render_headline"])
    assert not script_analyzer.contains_telugu(en_prepared[0]["_render_headline"])


def test_repeated_telugu_headlines_deduplicated_only_for_distinct_scenes():
    distinct_scenes = [
        {
            "narration_en": "Kindness transforms a community.",
            "narration_te": "దయ సమాజాన్ని మారుస్తుంది.",
            "headline_te": "పునరావృత శీర్షిక",
        },
        {
            "narration_en": "Neighbours begin helping each other.",
            "narration_te": "పొరుగువారు పరస్పరం సహాయం చేసుకుంటారు.",
            "headline_te": "పునరావృత శీర్షిక",
        },
    ]
    deduped = script_analyzer.deduplicate_telugu_headlines(distinct_scenes)
    assert deduped[0]["headline_te"] == "పునరావృత శీర్షిక"
    assert deduped[1]["headline_te"] != deduped[0]["headline_te"]
    assert script_analyzer.contains_telugu(deduped[1]["headline_te"])

    identical_meaning_scenes = [
        {
            "narration_en": "Kindness transforms a community.",
            "narration_te": "దయ సమాజాన్ని మారుస్తుంది.",
            "headline_te": "దయ శక్తి",
        },
        {
            "narration_en": "Kindness transforms a community.",
            "narration_te": "దయ సమాజాన్ని మారుస్తుంది.",
            "headline_te": "దయ శక్తి",
        },
    ]
    kept = script_analyzer.deduplicate_telugu_headlines(identical_meaning_scenes)
    assert kept[0]["headline_te"] == kept[1]["headline_te"] == "దయ శక్తి"


def test_storyboard_json_persisted_with_unicode_before_visuals_and_rendering(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    scenes = [
        {
            "scene_number": 1,
            "narration_en": "A small act of kindness can transform a community.",
            "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు.",
            "visual_prompt": "Warm sunrise street",
            "headline": "Power of Kindness",
            "headline_te": "దయ యొక్క శక్తి",
            "motion": "zoom_in",
            "transition": "fade",
        },
        {
            "scene_number": 2,
            "narration_en": "One person starts helping an elderly neighbour.",
            "narration_te": "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేస్తాడు.",
            "visual_prompt": "Helping elderly neighbor",
            "headline": "Helping Neighbours",
            "headline_te": "పొరుగువారికి సహాయం",
            "motion": "pan_right",
            "transition": "slideleft",
        },
    ]
    events = []
    job_id = "storyboard-persist-job"
    sb_path = tmp_path / "jobs" / job_id / "storyboard.json"

    monkeypatch.setattr(main, "analyze_script", lambda script, max_scenes: scenes)

    def fake_visual(scene, path):
        events.append(("visual", sb_path.exists()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"img")
        return path

    def fake_voice(text, language, path):
        events.append(("voice", language))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mp3")
        return path

    def fake_render(render_scenes, audio, images, output):
        events.append(("render", output.stem))
        return 8.5

    monkeypatch.setattr(main, "generate_visual", fake_visual)
    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", fake_render)

    main._jobs[job_id] = {
        "job_id": job_id, "status": "queued", "message": "Job queued",
        "outputs": {}, "error": None, "warnings": [],
    }
    req = GenerateRequest(script=FOUR_SENTENCE_SCRIPT, title="Kindness Story")
    main._process_job(job_id, req)

    assert sb_path.exists()
    # Storyboard must be persisted before any visual or render call runs.
    assert events[0] == ("visual", True)

    raw_text = sb_path.read_text(encoding="utf-8")
    assert "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు." in raw_text  # Raw UTF-8 Telugu Unicode preserved
    data = json.loads(raw_text)
    assert data["job_id"] == job_id
    assert data["schema_version"] == main.STORYBOARD_SCHEMA_VERSION
    assert data["original_script"] == FOUR_SENTENCE_SCRIPT
    assert len(data["scenes"]) == 2
    assert data["scenes"][0]["motion"] == "zoom_in"
    assert data["scenes"][1]["transition"] == "slideleft"


def test_per_scene_repair_recovers_when_batch_ollama_omits_scenes(monkeypatch):
    responses = iter([
        # Batch call drops scene 2 completely.
        _mock_ollama_response({
            "scenes": [
                {
                    "scene_number": 1,
                    "narration_te": "మొదటి వాక్యం తెలుగులో ఉంది.",
                    "visual_prompt": "Detailed visual description without text in image",
                    "headline": "First Scene",
                    "headline_te": "మొదటి దృశ్యం",
                }
            ]
        }),
        # Per-scene repair recovers scene 2 as a flat JSON object.
        _mock_ollama_response({
            "scene_number": 2,
            "narration_te": "రెండవ వాక్యం కూడా తెలుగులో ఉంది.",
            "visual_prompt": "Neighbors helping in evening glow",
            "headline": "Second Scene",
            "headline_te": "రెండవ దృశ్యం",
        }),
    ])
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(side_effect=lambda *a, **kw: next(responses)))

    scenes = script_analyzer.analyze_script("First event. Second event.", max_scenes=4)
    assert len(scenes) == 2
    assert scenes[0]["narration_en"] == "First event."
    assert scenes[1]["narration_en"] == "Second event."
    assert scenes[1]["narration_te"] == "రెండవ వాక్యం కూడా తెలుగులో ఉంది."
    # Placeholder visual_prompt was sanitized back to a scene-derived prompt.
    assert "Detailed visual description" not in scenes[0]["visual_prompt"]
