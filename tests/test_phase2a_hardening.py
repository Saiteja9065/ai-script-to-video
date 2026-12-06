import json
import math
import struct
import time
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend import duration_planner, main, script_analyzer
from backend.models import GenerateRequest


def _mock_ollama_json(payload: dict):
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"response": json.dumps(payload, ensure_ascii=False)}
    return resp


def _write_wav(path: Path, duration_seconds: float):
    sample_rate = 8000
    n_samples = int(round(duration_seconds * sample_rate))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(3000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def test_ollama_payload_includes_keep_alive_and_explicit_require_telugu(monkeypatch):
    recorded_payloads = []

    def fake_post(url, json=None, timeout=30):
        recorded_payloads.append(json)
        if "Return a JSON object" in json["prompt"]:
            return _mock_ollama_json({
                "scene_number": 1,
                "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు.",
                "headline_te": "దయ శక్తి",
            })
        return _mock_ollama_json({
            "scenes": [
                {
                    "scene_number": 1,
                    "expansion_en": "Quiet daily care helps neighbours trust each other. Warm gestures build lasting friendship.",
                    "headline": "Kindness Matters",
                    "visual_prompt": "Warm street scene",
                }
            ]
        })

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)

    # 1) English-only expansion explicitly notes require_telugu=False and skips Telugu calls.
    profiler_en = duration_planner.StageProfiler()
    scenes_en = script_analyzer.analyze_script(
        "A small act of kindness can transform a community.",
        max_scenes=2,
        require_telugu=False,
        duration_mode="expand_to_target",
        target_duration_seconds=30,
        profiler=profiler_en,
    )
    assert len(recorded_payloads) == 1
    assert recorded_payloads[0]["keep_alive"]
    assert "English-only" in recorded_payloads[0]["prompt"]
    assert scenes_en[0]["narration_te"] == ""
    assert "telugu_translation" not in profiler_en.to_dict()["stages"]

    # 2) Bilingual expansion uses require_telugu=True in prompt and invokes separated Telugu stage.
    recorded_payloads.clear()
    profiler_bi = duration_planner.StageProfiler()

    def fake_post_bi(url, json=None, timeout=30):
        recorded_payloads.append(json)
        if "Translate all" in json["prompt"]:
            return _mock_ollama_json({
                "scenes": [
                    {
                        "scene_number": 1,
                        "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. నిశ్శబ్ద సహాయం నమ్మకాన్ని పెంచుతుంది. ఆప్యాయత స్నేహాన్ని నిలుపుతుంది.",
                        "headline_te": "దయ శక్తి",
                    }
                ]
            })
        return _mock_ollama_json({
            "scenes": [
                {
                    "scene_number": 1,
                    "expansion_en": "Quiet daily care helps neighbours trust each other. Warm gestures build lasting friendship.",
                    "headline": "Kindness Matters",
                    "visual_prompt": "Warm street scene",
                }
            ]
        })

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post_bi)
    scenes_bi = script_analyzer.analyze_script(
        "A small act of kindness can transform a community.",
        max_scenes=2,
        require_telugu=True,
        duration_mode="expand_to_target",
        target_duration_seconds=30,
        profiler=profiler_bi,
    )
    assert len(recorded_payloads) == 2
    assert "Telugu translation" in recorded_payloads[0]["prompt"]
    assert "Translate all" in recorded_payloads[1]["prompt"]
    assert "english_expansion" in profiler_bi.to_dict()["stages"]
    assert "telugu_translation" in profiler_bi.to_dict()["stages"]
    assert "నమ్మకాన్ని" in scenes_bi[0]["narration_te"]


def test_validate_telugu_scene_alignment_detects_missing_sentences():
    en = "First sentence is complete. Second sentence adds rich detail. Third sentence closes warmly."
    short_te = "మొదటి వాక్యం మాత్రమే."
    ok, reason = duration_planner.validate_telugu_scene_alignment(en, short_te)
    assert ok is False
    assert "word_count_short" in reason or "missing_sentences" in reason

    full_te = "మొదటి వాక్యం పూర్తిగా ఉంది. రెండవ వాక్యం మంచి వివరాలను జతచేస్తుంది. మూడవ వాక్యం ఆప్యాయంగా ముగుస్తుంది."
    ok_full, _ = duration_planner.validate_telugu_scene_alignment(en, full_te)
    assert ok_full is True


def test_bidirectional_overshoot_condense_preserves_source_and_skips_duplicate_tts(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    initial_scenes = [
        {
            "scene_number": 1,
            "source_text_en": "A small act of kindness can transform a community.",
            "expansion_en": "Quiet care spreads warmth across the street. Everyone begins noticing small needs daily.",
            "narration_en": "A small act of kindness can transform a community. Quiet care spreads warmth across the street. Everyone begins noticing small needs daily.",
            "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. నిశ్శబ్ద సహాయం వీధిలో ఆప్యాయతను పంచుతుంది. అందరూ అవసరాలను గమనిస్తారు.",
            "visual_prompt": "Warm street",
            "headline": "Kindness First",
            "headline_te": "దయ మొదటి అడుగు",
        },
        {
            "scene_number": 2,
            "source_text_en": "One person starts helping an elderly neighbour.",
            "expansion_en": "A single helpful visit brightens an otherwise quiet afternoon.",
            "narration_en": "One person starts helping an elderly neighbour. A single helpful visit brightens an otherwise quiet afternoon.",
            "narration_te": "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేయడం ప్రారంభిస్తాడు. ఒక సహాయక సందర్శన మధ్యాహ్నాన్ని వెలిగిస్తుంది.",
            "visual_prompt": "Helping neighbour",
            "headline": "Helping Hands",
            "headline_te": "సహాయం చేసే చేతులు",
        },
    ]

    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: initial_scenes)
    # Batch Telugu translation mock when scene 1 is condensed.
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        Mock(return_value=_mock_ollama_json({
            "scenes": [
                {
                    "scene_number": 1,
                    "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. నిశ్శబ్ద సహాయం వీధిలో ఆప్యాయతను పంచుతుంది.",
                    "headline_te": "దయ మొదటి అడుగు",
                }
            ]
        })),
    )
    monkeypatch.setattr(main, "generate_visual", lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])

    # First pass English: 34.0 + 34.0 = 68.0s (> 66.0s for 60s target!).
    # After condensing scene 1 (scene 2 unchanged -> skips duplicate TTS!), scene 1 = 27.0s -> total 61.0s!
    # Telugu initial = 72.0s (> 66.0s) -> triggers 1 Telugu concise adjustment -> 60.0s!
    tts_calls = []

    def fake_voice(text, language, path):
        tts_calls.append((language, path.name, text))
        if language == "en":
            if path.name == "english_01.mp3":
                dur = 34.0 if "Everyone begins" in text else 27.0
            else:
                dur = 34.0
        else:
            dur = 36.0 if ("పొరుగువారికి" in text or "వీధిలో" in text) else 30.0
        _write_wav(path, dur)
        return path

    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", lambda scenes, audio, images, out: sum(main.media_duration(a) for a in audio))

    # Mock adjust_telugu_concise to produce tighter aligned Telugu without network.
    monkeypatch.setattr(
        main,
        "adjust_telugu_concise",
        lambda sc, profiler=None: [
            {**s, "narration_te": "సమాజాన్ని చిన్న దయ మారుస్తుంది. ప్రతి రోజు ఆప్యాయత మరియు నమ్మకం పెరుగుతుంది."}
            for s in sc
        ],
    )

    job_id = "overshoot-condense-job"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    req = GenerateRequest(
        script="A small act of kindness can transform a community. One person starts helping an elderly neighbour.",
        max_scenes=2,
        target_duration_seconds=60,
        duration_mode="expand_to_target",
    )
    main._process_job(job_id, req)

    job = main._jobs[job_id]
    assert job["status"] == "completed"
    # Scene 2 English was unchanged after condense, so English TTS ran 3 times (not 4)!
    en_tts_calls = [c for c in tts_calls if c[0] == "en"]
    assert len(en_tts_calls) == 3

    sb = json.loads((tmp_path / "jobs" / job_id / "storyboard.json").read_text(encoding="utf-8"))
    # Original sentences remain 100% verbatim even after condense.
    assert sb["scenes"][0]["source_text_en"] == "A small act of kindness can transform a community."
    assert sb["scenes"][0]["narration_en"].startswith("A small act of kindness can transform a community.")
    assert "Everyone begins" not in sb["scenes"][0]["expansion_en"]
    assert sb["actual_english_duration_seconds"] == pytest.approx(61.0, abs=0.2)
    assert sb["actual_telugu_duration_seconds"] == pytest.approx(60.0, abs=0.2)
    assert len(sb["adjustment_attempts"]) == 2
    assert sb["adjustment_attempts"][0]["direction"] == "condense"
    assert sb["adjustment_attempts"][1]["reference_language"] == "telugu"
    assert sb["adjustment_attempts"][1]["direction"] == "condense"
    # Profiler recorded every stage.
    stages = sb["performance_profile"]["stages"]
    assert "visual_generation" in stages
    assert "edge_tts_synthesis" in stages
    assert "ffmpeg_rendering" in stages


def test_legacy_api_request_with_omitted_phase2a_fields_completes_with_preserve_script(monkeypatch, tmp_path):
    client = TestClient(main.app)
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        Mock(return_value=_mock_ollama_json({
            "scenes": [
                {
                    "scene_number": 1,
                    "narration_te": "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు.",
                    "headline": "Kindness Matters",
                    "headline_te": "దయ ముఖ్యం",
                    "visual_prompt": "Sunrise street",
                }
            ]
        })),
    )
    monkeypatch.setattr(main, "generate_visual", lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])
    monkeypatch.setattr(main, "generate_voice", lambda text, lang, p: (_write_wav(p, 4.0), p)[1])
    monkeypatch.setattr(main, "render_video", lambda scenes, audio, images, out: 4.0)

    # Legacy request omits duration_mode, target_duration_seconds, motion, transition.
    resp = client.post("/generate", json={"script": "A small act of kindness can transform a community."})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # Wait briefly for background thread to complete.
    deadline = time.time() + 10.0
    job = None
    while time.time() < deadline:
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert job is not None
    assert job["status"] == "completed"
    assert job["duration_mode"] == "preserve_script"
    sb = json.loads((tmp_path / "jobs" / job_id / "storyboard.json").read_text(encoding="utf-8"))
    assert sb["duration_mode"] == "preserve_script"
    assert sb["scenes"][0]["expansion_en"] == ""
    assert sb["scenes"][0]["narration_en"] == sb["scenes"][0]["source_text_en"]
