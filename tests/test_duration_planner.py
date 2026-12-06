import json
import math
import struct
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from backend import duration_planner, main, script_analyzer
from backend.models import GenerateRequest

APP_PATH = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")

FOUR_SENTENCES = (
    "A small act of kindness can transform a community. "
    "One person starts helping an elderly neighbour. "
    "Soon, more people join, and the entire street becomes stronger. "
    "Sometimes, one small action creates a much bigger change."
)


def _mock_ollama_json(payload: dict):
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"response": json.dumps(payload, ensure_ascii=False)}
    return resp


def _write_wav(path: Path, duration_seconds: float):
    sample_rate = 16000
    n_samples = int(round(duration_seconds * sample_rate))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(4000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def test_legacy_request_defaults_to_preserve_script():
    req = GenerateRequest(script="A sufficiently long legacy script.")
    assert req.duration_mode == "preserve_script"
    assert req.target_duration_seconds == 60


def test_preserve_script_mode_keeps_exact_source_without_expansion(monkeypatch):
    payload = {
        "scenes": [
            {
                "scene_number": 1,
                "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. ఆప్యాయతగల చర్యలు పొరుగువారి మధ్య నమ్మకాన్ని పెంచుతాయి.",
                "headline": "Kindness Transforms",
                "headline_te": "దయ మార్పు",
            },
            {
                "scene_number": 2,
                "narration_te": "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేస్తాడు.",
                "headline": "Helping Neighbour",
                "headline_te": "పొరుగువారికి సహాయం",
            },
        ]
    }
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(return_value=_mock_ollama_json(payload)))
    scenes = script_analyzer.analyze_script(
        "A small act of kindness can transform a community. One person starts helping an elderly neighbour.",
        max_scenes=6,
        duration_mode="preserve_script",
        target_duration_seconds=60,
    )
    assert len(scenes) == 2
    assert scenes[0]["source_text_en"] == "A small act of kindness can transform a community."
    assert scenes[0]["expansion_en"] == ""
    assert scenes[0]["narration_en"] == scenes[0]["source_text_en"]
    assert scenes[1]["narration_en"] == "One person starts helping an elderly neighbour."


def test_expand_to_target_preserves_source_and_distributes_across_scenes(monkeypatch):
    payload = {
        "scenes": [
            {
                "scene_number": idx,
                "expansion_en": (
                    f"Even a quiet gesture in scene {idx} sends warmth through daily routines, "
                    "encouraging neighbours to notice each other and lend a steady hand whenever needed."
                ),
                "narration_te": (
                    f"దృశ్యం {idx} లోని చిన్న మంచి పని ప్రతి రోజు జీవితంలో ఆప్యాయతను నింపుతుంది మరియు పొరుగువారిలో సహాయ భావాన్ని పెంచుతుంది."
                ),
                "headline": f"Scene Beat {idx}",
                "headline_te": f"దృశ్యం {idx}",
            }
            for idx in range(1, 5)
        ]
    }
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(return_value=_mock_ollama_json(payload)))

    scenes = script_analyzer.analyze_script(
        FOUR_SENTENCES,
        max_scenes=6,
        duration_mode="expand_to_target",
        target_duration_seconds=60,
    )
    assert len(scenes) == 4
    for scene in scenes:
        assert scene["source_text_en"] in FOUR_SENTENCES
        assert scene["expansion_en"] != ""
        assert scene["narration_en"].startswith(scene["source_text_en"])
        assert scene["source_text_en"] in scene["narration_en"]
        assert script_analyzer.contains_telugu(scene["narration_te"])


def test_sanitize_expansion_rejects_duplicates_filler_and_unsupported_stats():
    source = "One person starts helping an elderly neighbour."
    dirty = (
        "One person starts helping an elderly neighbour. "
        "One person starts helping an elderly neighbour, showing compassion and empathy. "
        "Over 87% of streets improved in 2024 according to studies. "
        "Helping an elderly neighbour starts one person helping. "
        "Their quiet consistency makes mornings feel lighter and less lonely."
    )
    cleaned = duration_planner.sanitize_expansion(source, dirty)
    assert "87%" not in cleaned
    assert "2024" not in cleaned
    assert "One person starts helping an elderly neighbour" not in cleaned
    assert "Their quiet consistency makes mornings feel lighter and less lonely." == cleaned


def test_incomplete_telugu_on_expanded_scene_triggers_full_retranslation(monkeypatch):
    # Batch response expands English by ~25 words but gives only 2 Telugu words -> must trigger single-scene repair.
    batch_resp = _mock_ollama_json({
        "scenes": [
            {
                "scene_number": 1,
                "expansion_en": (
                    "Gentle daily gestures invite trust between families who once lived as strangers, "
                    "turning quiet hallways into welcoming spaces full of shared care and hope."
                ),
                "narration_te": "చిన్న దయ.",
                "headline": "Shared Care",
                "headline_te": "సహాయ భావం",
            }
        ]
    })
    repair_resp = _mock_ollama_json({
        "scene_number": 1,
        "narration_te": "చిన్న దయగల పని సమాజాన్ని మార్చగలదు మరియు కుటుంబాల మధ్య నమ్మకాన్ని పెంచి అందరినీ ఆప్యాయతతో కలుపుతుంది.",
        "headline": "Shared Care",
        "headline_te": "సహాయ భావం",
    })
    calls = iter([batch_resp, repair_resp])
    monkeypatch.setattr(script_analyzer.requests, "post", Mock(side_effect=lambda *a, **kw: next(calls)))

    scenes = script_analyzer.analyze_script(
        "A small act of kindness can transform a community.",
        max_scenes=2,
        duration_mode="expand_to_target",
        target_duration_seconds=30,
    )
    assert len(scenes[0]["narration_te"].split()) >= 8
    assert "నమ్మకాన్ని" in scenes[0]["narration_te"]


def test_different_speaking_rates_for_english_and_telugu():
    en_profile = duration_planner.get_voice_profile("en-IN-NeerjaNeural", "en")
    te_profile = duration_planner.get_voice_profile("te-IN-ShrutiNeural", "te")
    assert en_profile.words_per_second != te_profile.words_per_second
    assert en_profile.words_per_second > te_profile.words_per_second

    en_est = duration_planner.estimate_text_duration("One small act of kindness brings people closer together.", "en")
    te_est = duration_planner.estimate_text_duration("ఒక చిన్న దయగల పని ప్రజలను దగ్గర చేస్తుంది.", "te")
    assert en_est > 0 and te_est > 0


def test_closed_loop_short_first_pass_triggers_at_most_one_adjustment_and_measures_ffprobe(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    initial_scenes = [
        {
            "scene_number": 1,
            "source_text_en": "A small act of kindness can transform a community.",
            "expansion_en": "Warm gestures invite trust across neighbours.",
            "narration_en": "A small act of kindness can transform a community. Warm gestures invite trust across neighbours.",
            "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. ఆప్యాయతగల చర్యలు పొరుగువారి మధ్య నమ్మకాన్ని పెంచుతాయి.",
            "visual_prompt": "Warm sunrise street",
            "headline": "Kindness First",
            "headline_te": "దయ మొదటి అడుగు",
            "motion": "zoom_in",
            "transition": "fade",
        }
    ]
    expanded_scenes = [
        {
            **initial_scenes[0],
            "expansion_en": "Warm gestures invite trust across neighbours. Every shared smile encourages others to care.",
            "narration_en": (
                "A small act of kindness can transform a community. Warm gestures invite trust across neighbours. "
                "Every shared smile encourages others to care."
            ),
            "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. ఆప్యాయతగల చర్యలు నమ్మకాన్ని పెంచుతాయి. ప్రతి చిరునవ్వు ఇతరులను ప్రోత్సహిస్తుంది.",
        }
    ]

    expand_calls = []

    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: initial_scenes)

    def fake_expand(scenes, target_dur, actual_dur, require_telugu=True):
        expand_calls.append((target_dur, actual_dur))
        return expanded_scenes

    monkeypatch.setattr(main, "expand_scenes_further", fake_expand)
    monkeypatch.setattr(main, "generate_visual", lambda scene, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])

    # Pass 1 English WAV is short (1.5s << 30s), Pass 2 English WAV is 2.5s (still < 30s -> warning, no 2nd retry!).
    voice_call_count = {"en": 0, "te": 0}

    def fake_voice(text, language, path):
        voice_call_count[language] += 1
        dur = 1.5 if (language == "en" and voice_call_count["en"] == 1) else (2.5 if language == "en" else 2.8)
        _write_wav(path, dur)
        return path

    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", lambda scenes, audio, images, out: sum(main.media_duration(a) for a in audio))

    job_id = "closed-loop-test"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    req = GenerateRequest(
        script="A small act of kindness can transform a community.",
        max_scenes=1,
        target_duration_seconds=30,
        duration_mode="expand_to_target",
    )
    main._process_job(job_id, req)

    # At most 1 expansion pass!
    assert len(expand_calls) == 1
    assert voice_call_count["en"] == 2
    assert voice_call_count["te"] == 1

    job = main._jobs[job_id]
    assert job["status"] == "completed"
    # Measured via real FFprobe on the generated WAV files!
    assert job["outputs"]["english"]["audio_duration_seconds"] == pytest.approx(2.5, abs=0.05)
    assert job["outputs"]["telugu"]["audio_duration_seconds"] == pytest.approx(2.8, abs=0.05)
    # Still outside 30s ±10% -> must emit warnings without truncating or failing.
    assert any("English audio duration" in w for w in job["warnings"])
    assert any("Telugu audio duration" in w for w in job["warnings"])

    sb = json.loads((tmp_path / "jobs" / job_id / "storyboard.json").read_text(encoding="utf-8"))
    assert sb["target_duration_seconds"] == 30
    assert sb["duration_mode"] == "expand_to_target"
    assert len(sb["adjustment_attempts"]) == 1
    assert sb["actual_english_duration_seconds"] == pytest.approx(2.5, abs=0.05)
    assert sb["actual_telugu_duration_seconds"] == pytest.approx(2.8, abs=0.05)
    assert sb["scenes"][0]["source_text_en"] == "A small act of kindness can transform a community."
    assert "Every shared smile encourages others to care." in sb["scenes"][0]["expansion_en"]
    assert "చిరునవ్వు" in sb["scenes"][0]["narration_te"]


def test_long_narration_is_never_truncated(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    long_scene = [{
        "scene_number": 1,
        "source_text_en": "Long narration sentence preserved completely without truncation.",
        "expansion_en": "",
        "narration_en": "Long narration sentence preserved completely without truncation.",
        "narration_te": "పొడవైన కథనం కత్తిరించబడకుండా పూర్తిగా భద్రపరచబడింది.",
        "visual_prompt": "Calm street",
        "headline": "Full Narration",
        "headline_te": "పూర్తి కథనం",
    }]
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: long_scene)
    monkeypatch.setattr(main, "generate_visual", lambda scene, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])
    monkeypatch.setattr(main, "generate_voice", lambda text, lang, p: (_write_wav(p, 40.0 if lang == "en" else 42.0), p)[1])
    monkeypatch.setattr(main, "render_video", lambda scenes, audio, images, out: sum(main.media_duration(a) for a in audio))

    job_id = "long-no-truncate"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    req = GenerateRequest(
        script="Long narration sentence preserved completely without truncation.",
        max_scenes=1,
        target_duration_seconds=30,
        duration_mode="expand_to_target",
    )
    main._process_job(job_id, req)

    job = main._jobs[job_id]
    assert job["outputs"]["english"]["duration_seconds"] == pytest.approx(40.0, abs=0.05)
    assert job["outputs"]["telugu"]["duration_seconds"] == pytest.approx(42.0, abs=0.05)
    assert job["duration_evaluation"]["english"]["status"] == "above_target"
    assert any("outside" in w for w in job["warnings"])


def test_streamlit_duration_controls_and_download_persistence(monkeypatch):
    posted_payloads = []
    job_id = "ui-phase2a-job"
    job_status_body = {
        "job_id": job_id,
        "status": "completed",
        "message": "Video generation completed",
        "target_duration_seconds": 45,
        "duration_mode": "preserve_script",
        "duration_evaluation": {
            "english": {"target_seconds": 45, "actual_seconds": 22.1, "within_tolerance": False, "deviation_seconds": -22.9},
            "telugu": {"target_seconds": 45, "actual_seconds": 24.4, "within_tolerance": False, "deviation_seconds": -20.6},
        },
        "warnings": ["English audio duration (22.10s) is outside the 45s ±10% target range."],
        "error": None,
        "outputs": {
            "english": f"storage/jobs/{job_id}/english.mp4",
            "telugu": f"storage/jobs/{job_id}/telugu.mp4",
        },
        "output_details": {
            "english": {"duration_seconds": 22.1, "download_url": f"/jobs/{job_id}/download/english.mp4", "filename": "english.mp4"},
            "telugu": {"duration_seconds": 24.4, "download_url": f"/jobs/{job_id}/download/telugu.mp4", "filename": "telugu.mp4"},
        },
    }

    def fake_post(url, json=None, timeout=30):
        posted_payloads.append(json)
        r = Mock()
        r.raise_for_status.return_value = None
        r.json.return_value = {"job_id": job_id, "status": "queued"}
        return r

    def fake_get(url, timeout=30):
        r = Mock()
        r.raise_for_status.return_value = None
        if url.endswith(f"/jobs/{job_id}"):
            r.json.return_value = job_status_body
        elif url.endswith("/download/english.mp4"):
            r.content = b"EN_BYTES"
        elif url.endswith("/download/telugu.mp4"):
            r.content = b"TE_BYTES"
        return r

    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.get", fake_get)

    at = AppTest.from_file(APP_PATH, default_timeout=10).run()
    assert not at.exception
    # Defaults: expand_to_target and 60s
    assert at.session_state["duration_mode_selector"] == "expand_to_target"
    assert at.session_state["target_duration_selector"] == 60

    at.text_area[0].set_value(FOUR_SENTENCES)
    at.segmented_control(key="duration_mode_selector").set_value("preserve_script")
    at.segmented_control(key="target_duration_selector").set_value(45)
    at.button(key="FormSubmitter:generate_form-Generate videos").click().run()
    assert not at.exception
    assert len(posted_payloads) == 1
    assert posted_payloads[0]["duration_mode"] == "preserve_script"
    assert posted_payloads[0]["target_duration_seconds"] == 45

    assert any("outside" in w.value for w in at.warning)
    dls = at.get("download_button")
    assert [d.label for d in dls] == ["Download English video", "Download Telugu video", "Download both videos"]
    dls[0].click().run()
    assert len(posted_payloads) == 1
    assert len(at.get("download_button")) == 3
