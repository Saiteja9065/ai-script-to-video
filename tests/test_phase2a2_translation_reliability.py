import json
import math
import struct
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from backend import duration_planner, main, script_analyzer
from backend.models import GenerateRequest


def _mock_raw_response(raw_text: str):
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"response": raw_text}
    return resp


def _mock_json_response(payload: dict):
    return _mock_raw_response(json.dumps(payload, ensure_ascii=False))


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


def _sample_four_scenes(*, already_valid_te: tuple[int, ...] = ()) -> list[dict]:
    valid_te = {
        1: "ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. ఇది ఇతరులలో ఆప్యాయతను ప్రేరేపిస్తుంది.",
        2: "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేయడం ప్రారంభిస్తాడు. ఇది ఇతరులకు ధైర్యం ఇస్తుంది.",
        3: "త్వరలోనే ఎక్కువ మంది చేరుతారు మరియు వీధి బలపడుతుంది. ప్రజలందరూ కలిసి సహాయపడతారు.",
        4: "కొన్నిసార్లు ఒక చిన్న చర్య పెద్ద మార్పును సృష్టిస్తుంది. ఇది ఎంతో మందిని ప్రేరేపిస్తుంది.",
    }
    scenes = []
    for idx in range(1, 5):
        en = (
            f"Original source sentence {idx} stays intact. "
            f"Thoughtful scene {idx} continuation deepens the community story clearly."
        )
        te = valid_te[idx] if idx in already_valid_te else ""
        scenes.append({
            "scene_number": idx,
            "source_text_en": f"Original source sentence {idx} stays intact.",
            "expansion_en": f"Thoughtful scene {idx} continuation deepens the community story clearly.",
            "narration_en": en,
            "narration_te": te,
            "visual_prompt": f"Community scene {idx}",
            "headline": f"Scene {idx}",
            "headline_te": f"దృశ్యం {idx}" if te else "",
            "motion": "ken_burns",
            "transition": "fade",
        })
    return scenes


def test_partial_batch_success_retries_only_invalid_or_missing_scenes(monkeypatch):
    # Scene 1 is already valid; scenes 2, 3, 4 need translation in batch_size=2 chunks.
    scenes = _sample_four_scenes(already_valid_te=(1,))
    monkeypatch.setattr(script_analyzer, "TELUGU_TRANSLATION_BATCH_SIZE", 2)

    recorded_prompts: list[str] = []

    def fake_post(url, json=None, timeout=180):
        prompt = json["prompt"]
        recorded_prompts.append(prompt)
        # First chunk [2, 3]: scene 2 succeeds cleanly, scene 3 returns empty/short Telugu.
        if '"scene_number": 2' in prompt and '"scene_number": 3' in prompt:
            return _mock_json_response({
                "scenes": [
                    {
                        "scene_number": 2,
                        "narration_te": "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేస్తాడు. ఇది అందరిలో దయను పెంచుతుంది.",
                        "headline_te": "సహాయ హస్తం",
                    },
                    {
                        "scene_number": 3,
                        "narration_te": "దయ.",
                        "headline_te": "వీధి",
                    },
                ]
            })
        # Second chunk [4]: times out cleanly without discarding scene 2's success.
        if "Translate all 1 scenes" in prompt and '"scene_number": 4' in prompt:
            raise requests.ReadTimeout("timed out on chunk [4]")
        # Selective repairs should ONLY run for scenes 3 and 4.
        if "scene 3" in prompt:
            return _mock_json_response({
                "scene_number": 3,
                "narration_te": "త్వరలోనే ఎక్కువ మంది చేరుతారు మరియు వీధి బలపడుతుంది. అందరూ కలిసి పనిచేస్తారు.",
                "headline_te": "వీధి ఐక్యత",
            })
        if "scene 4" in prompt:
            return _mock_json_response({
                "scene_number": 4,
                "narration_te": "కొన్నిసార్లు చిన్న చర్య పెద్ద మార్పును తెస్తుంది. ఇది సమాజానికి మేలు చేస్తుంది.",
                "headline_te": "పెద్ద మార్పు",
            })
        raise AssertionError(f"Unexpected Ollama call prompt: {prompt}")

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)
    profiler = duration_planner.StageProfiler()
    result = script_analyzer._ensure_complete_telugu(scenes, require_telugu=True, profiler=profiler)

    assert len(result) == 4
    assert all(script_analyzer.is_valid_telugu_translation(s["narration_te"], s["narration_en"]) for s in result)
    # Scene 1 was already valid -> never sent to batch OR repair.
    assert not any("source sentence 1" in p for p in recorded_prompts)
    # Scene 2 succeeded in batch chunk 1 -> never sent to selective repair.
    assert not any("Translate EVERY sentence of scene 2" in p for p in recorded_prompts)
    stages = profiler.to_dict()["stages"]
    assert stages["telugu_translation"]["calls"] == 2
    assert stages["translation_repair"]["calls"] == 2


def test_malformed_json_and_truncated_response_triggers_selective_repair(monkeypatch):
    # Scene 1 parses from fenced JSON cleanly; Scene 2 returns truncated JSON in chunk then retries once on repair.
    scenes = _sample_four_scenes()[:2]
    monkeypatch.setattr(script_analyzer, "TELUGU_TRANSLATION_BATCH_SIZE", 1)

    calls: list[dict] = []
    scene2_repair_count = 0

    def fake_post(url, json=None, timeout=180):
        nonlocal scene2_repair_count
        calls.append(json)
        prompt = json["prompt"]
        if '"scene_number": 1' in prompt and "Translate all 1 scenes" in prompt:
            fenced = (
                '```json\n{"scenes":[{"scene_number":1,'
                '"narration_te":"ఒక చిన్న దయగల పని సమాజాన్ని మార్చగలదు. ఇది ఆప్యాయతను పెంచుతుంది.",'
                '"headline_te":"చిన్న దయ"}]}\n```'
            )
            return _mock_raw_response(fenced)
        if '"scene_number": 2' in prompt and "Translate all 1 scenes" in prompt:
            # Truncated JSON string (simulating mid-response failure) -> caught per-chunk.
            return _mock_raw_response('{"scenes":[{"scene_number":2,"narration_te":"ఒక వ్యక్తి')
        if "Translate EVERY sentence of scene 2" in prompt:
            scene2_repair_count += 1
            if scene2_repair_count == 1:
                return _mock_raw_response('{"scene_number":2,"narration_te":"అసంపూర్ణ')
            return _mock_json_response({
                "scene_number": 2,
                "narration_te": "ఒక వ్యక్తి వృద్ధ పొరుగువారికి సహాయం చేస్తాడు. ఇది ఇతరులకు స్ఫూర్తినిస్తుంది.",
                "headline_te": "సహాయం",
            })
        raise AssertionError(f"Unexpected call: {prompt}")

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)
    profiler = duration_planner.StageProfiler()
    result = script_analyzer._ensure_complete_telugu(scenes, require_telugu=True, profiler=profiler)

    assert len(result) == 2
    assert all(script_analyzer.is_valid_telugu_translation(s["narration_te"], s["narration_en"]) for s in result)
    # Scene 1 never entered translation_repair.
    assert not any("Translate EVERY sentence of scene 1" in c["prompt"] for c in calls)
    # Telugu token ceiling stayed >= 800 and increased on JSONDecodeError retry.
    assert all(c["options"]["num_predict"] >= 800 for c in calls)
    repair_calls = [c for c in calls if "Translate EVERY sentence of scene 2" in c["prompt"]]
    assert len(repair_calls) == 2
    assert repair_calls[1]["options"]["num_predict"] > repair_calls[0]["options"]["num_predict"]


def test_timeout_on_one_chunk_preserves_others_with_unit_batch_size(monkeypatch):
    scenes = _sample_four_scenes()
    monkeypatch.setattr(script_analyzer, "TELUGU_TRANSLATION_BATCH_SIZE", 1)

    prompts: list[str] = []

    def fake_post(url, json=None, timeout=180):
        prompt = json["prompt"]
        prompts.append(prompt)
        if "Translate all 1 scenes" in prompt:
            if '"scene_number": 3' in prompt:
                raise requests.ReadTimeout("scene 3 timeout")
            for idx in (1, 2, 4):
                if f'"scene_number": {idx}' in prompt:
                    return _mock_json_response({
                        "scenes": [{
                            "scene_number": idx,
                            "narration_te": f"దృశ్యం {idx} యొక్క పూర్తి తెలుగు అనువాదం ఇక్కడ ఉంది. ఇది కథను వివరిస్తుంది.",
                            "headline_te": f"దృశ్యం {idx}",
                        }]
                    })
        if "Translate EVERY sentence of scene 3" in prompt:
            return _mock_json_response({
                "scene_number": 3,
                "narration_te": "మూడవ దృశ్యం యొక్క పూర్తి తెలుగు అనువాదం ఇక్కడ ఉంది. ఇది అందరినీ కలుపుతుంది.",
                "headline_te": "దృశ్యం 3",
            })
        raise AssertionError(f"Unexpected call: {prompt}")

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)
    profiler = duration_planner.StageProfiler()
    result = script_analyzer._ensure_complete_telugu(scenes, require_telugu=True, profiler=profiler)

    assert len(result) == 4
    stages = profiler.to_dict()["stages"]
    assert stages["telugu_translation"]["calls"] == 4
    # Only timed-out scene 3 required selective repair.
    assert stages["translation_repair"]["calls"] == 1
    assert "Translate EVERY sentence of scene 3" in prompts[-1]


def test_expand_scenes_further_preserves_valid_telugu_for_unchanged_scenes(monkeypatch):
    scenes = _sample_four_scenes(already_valid_te=(1, 2))[:2]
    monkeypatch.setattr(script_analyzer, "TELUGU_TRANSLATION_BATCH_SIZE", 1)

    prompts: list[str] = []

    def fake_post(url, json=None, timeout=180):
        prompt = json["prompt"]
        prompts.append(prompt)
        if "expansion_en" in prompt:
            # Expand ONLY scene 1; return unchanged empty expansion for scene 2.
            return _mock_json_response({
                "scenes": [
                    {
                        "scene_number": 1,
                        "expansion_en": "Neighbours gather each morning with warmth and renewed purpose.",
                        "headline": "Morning Warmth",
                        "visual_prompt": "Warm street morning",
                    },
                    {
                        "scene_number": 2,
                        "expansion_en": "",
                        "headline": "Scene 2",
                        "visual_prompt": "Community scene 2",
                    },
                ]
            })
        if "Translate all 1 scenes" in prompt and '"scene_number": 1' in prompt:
            return _mock_json_response({
                "scenes": [{
                    "scene_number": 1,
                    "narration_te": "మొదటి మూల వాక్యం అలాగే ఉంది. మొదటి సన్నివేశం కొనసాగుతూ సమాజ కథను మరింత లోతుగా వివరిస్తుంది. పొరుగువారు ప్రతి ఉదయం ఆప్యాయతతో కొత్త ఉత్సాహంతో కలుస్తారు.",
                    "headline_te": "ఉదయపు ఆప్యాయత",
                }]
            })
        raise AssertionError(f"Scene 2 should not have been retranslated: {prompt}")

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)
    expanded = script_analyzer.expand_scenes_further(
        scenes,
        target_duration_seconds=60,
        actual_en_duration=32.0,
        require_telugu=True,
    )

    assert "Morning Warmth" == expanded[0]["headline"]
    assert expanded[1]["narration_te"] == scenes[1]["narration_te"]
    assert len(prompts) == 2


def test_failed_adjustment_rollback_preserves_initial_narration_and_produces_both_videos(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    initial_scenes = _sample_four_scenes(already_valid_te=(1, 2, 3, 4))
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: initial_scenes)
    monkeypatch.setattr(
        main,
        "expand_scenes_further",
        Mock(side_effect=script_analyzer.ScenePlanningWarning("Telugu translation is unavailable after expansion pass.")),
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )
    monkeypatch.setattr(
        main,
        "generate_voice",
        lambda text, lang, p: (_write_wav(p, 11.5 if lang == "en" else 13.8), p)[1],
    )
    monkeypatch.setattr(
        main,
        "render_video",
        lambda scenes, audio, images, out: (
            out.parent.mkdir(parents=True, exist_ok=True),
            out.write_bytes(b"mp4-placeholder"),
            sum(main.media_duration(a) for a in audio),
        )[2],
    )

    job_id = "rollback-preserve-job"
    main._jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "message": "queued",
        "outputs": {},
        "warnings": [],
        "error": None,
    }
    req = GenerateRequest(
        script=" ".join(f"Original source sentence {i} stays intact." for i in range(1, 5)),
        max_scenes=4,
        target_duration_seconds=60,
        duration_mode="expand_to_target",
    )
    main._process_job(job_id, req)

    job = main._jobs[job_id]
    assert job["status"] == "completed"
    assert Path(job["outputs"]["english"]["path"]).is_file()
    assert Path(job["outputs"]["telugu"]["path"]).is_file()

    sb = json.loads((tmp_path / "jobs" / job_id / "storyboard.json").read_text(encoding="utf-8"))
    assert sb["adjustment_attempts"][0]["status"] == "failed"
    assert sb["actual_english_duration_seconds"] == pytest.approx(46.0, abs=0.2)
    assert sb["actual_telugu_duration_seconds"] == pytest.approx(55.2, abs=0.2)
    assert any("keeping initial narration" in w for w in sb["warnings"])
    assert any("outside the 60s" in w for w in sb["warnings"])
    for idx in range(4):
        assert sb["scenes"][idx]["narration_en"] == initial_scenes[idx]["narration_en"]
        assert sb["scenes"][idx]["narration_te"] == initial_scenes[idx]["narration_te"]
