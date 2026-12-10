import json
import math
import re
import struct
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend import captions, glossary, main, script_analyzer
from backend.config import HEADLINE_MAX_LINES, HEADLINE_MAX_WIDTH_PX, HEADLINE_MIN_FONT_SIZE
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


def test_glossary_contains_all_required_financial_terms_and_normalizes_safely():
    expected_terms = {
        "RBI": "ఆర్‌బీఐ",
        "Repo rate": "రెపో రేటు",
        "EMI": "ఈఎంఐ",
        "MCLR": "ఎంసీఎల్ఆర్",
        "Basis points": "బేసిస్ పాయింట్లు",
        "Floating-rate loan": "ఫ్లోటింగ్ వడ్డీ రేటు రుణం",
        "Fixed-rate loan": "స్థిర వడ్డీ రేటు రుణం",
        "Benchmark": "బెంచ్‌మార్క్",
        "Reset date": "రీసెట్ తేదీ",
        "Home loan": "గృహ రుణం",
        "Borrower": "రుణగ్రహీత",
        "Repayment period": "రుణ చెల్లింపు కాలవ్యవధి",
        "Interest cost": "వడ్డీ ఖర్చు",
        "Total interest": "మొత్తం వడ్డీ",
    }
    by_en = {e.term_en: e.preferred_te for e in glossary.FINANCIAL_GLOSSARY}
    for term_en, pref_te in expected_terms.items():
        assert by_en[term_en] == pref_te

    prompt_block = glossary.format_glossary_prompt_block(
        "RBI raised the Repo rate, affecting floating-rate loan EMI and MCLR reset date."
    )
    assert "RBI -> ఆర్‌బీఐ" in prompt_block
    assert "EMI -> ఈఎంఐ" in prompt_block
    assert "MCLR -> ఎంసీఎల్ఆర్" in prompt_block

    raw_te = (
        "ఆర్‌బిఐ రిపో రేటు పెంచడంతో అతని ఇంటి లోను ఎమ్ఐ మరియు రుణగ్రహీత వడ్డీ ఖర్చులు పెరగవచ్చు. "
        "ఎంఎల్ఆర్‌తో ఉన్న రుణాలు బెంచ్మార్కెట్ ఆధారంగా మారతాయి; మీరు ప్రేమతో సహాయం చేయండి."
    )
    src_en = (
        "RBI raised the repo rate, raising his home loan EMI and borrower interest cost. "
        "MCLR loans depend on benchmark; help with kindness."
    )
    ops: list[dict[str, str]] = []
    norm = glossary.normalize_telugu_terminology(raw_te, src_en, operations=ops)
    assert "ఆర్‌బీఐ" in norm
    assert "రెపో రేటు" in norm
    assert "ఈఎంఐ" in norm and "ఎమ్ఐ" not in norm
    assert "ఎంసీఎల్ఆర్‌తో" in norm and "ఎంఎల్ఆర్" not in norm
    assert "బెంచ్‌మార్క్" in norm
    assert "గృహ రుణం" in norm
    assert "వడ్డీ ఖర్చు" in norm
    assert ops
    # Unrelated Telugu words must remain completely uncorrupted.
    assert "మీరు ప్రేమతో సహాయం చేయండి." in norm
    # Semantic lender terms must never be reversed into borrower.
    lender_te = glossary.normalize_telugu_terminology(
        "రుణదాత తన రుణగ్రహీతకు నిబంధనలు చెప్పాడు.",
        "The lender explained terms to the borrower.",
    )
    assert "రుణదాత" in lender_te and "రుణగ్రహీతకు" in lender_te


def test_approved_telugu_survives_translation_expansion_and_repair(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    # Intentionally include an older term "EMI" verbatim inside approved text to verify ZERO rewriting occurs.
    approved_s1 = "ఆర్‌బీఐ రెపో రేటు నిర్ణయం తర్వాత తన EMI ఎలా మారుతుందో రవి పరిశీలిస్తాడు."
    script = (
        "Ravi checks how the RBI repo rate decision changes his EMI. "
        "His neighbour Meena checks her fixed-rate loan agreement carefully."
    )

    recorded_prompts: list[str] = []

    def fake_post(url, json=None, timeout=180):
        prompt = json["prompt"]
        recorded_prompts.append(prompt)
        if "Return JSON {\"scenes\":[...]}" in prompt and "expansion_en" not in prompt and "Translate all" not in prompt:
            return _mock_json_response({
                "scenes": [
                    {
                        "scene_number": 1,
                        "narration_te": "యంత్రం ఇచ్చిన డ్రాఫ్ట్.",
                        "headline": "EMI Impact Check",
                        "headline_te": "ఈఎంఐ ప్రభావం",
                        "visual_prompt": "Person checking loan statement",
                    },
                    {
                        "scene_number": 2,
                        "narration_te": "మీనా తన స్థిర వడ్డీ రేటు రుణం ఒప్పందాన్ని జాగ్రత్తగా పరిశీలిస్తుంది.",
                        "headline": "Fixed Loan Stability",
                        "headline_te": "స్థిర వడ్డీ రుణం",
                        "visual_prompt": "Woman reviewing fixed contract",
                    },
                ]
            })
        if "expansion_en" in prompt:
            return _mock_json_response({
                "scenes": [
                    {
                        "scene_number": 1,
                        "expansion_en": "Understanding benchmark changes helps families plan household budgets wisely.",
                        "headline": "Planning After Rate Hike",
                        "visual_prompt": "Family budgeting together",
                    },
                    {
                        "scene_number": 2,
                        "expansion_en": "Knowing exact terms protects borrowers from unexpected surprises later.",
                        "headline": "Fixed Rate Clarity",
                        "visual_prompt": "Loan document closeup",
                    },
                ]
            })
        if "Translate all" in prompt:
            # Verify scene 1 (approved!) was NOT retransmitted to Ollama for Telugu translation!
            assert '"scene_number": 1' not in prompt
            return _mock_json_response({
                "scenes": [{
                    "scene_number": 2,
                    "narration_te": "మీనా తన స్థిర వడ్డీ రేటు రుణం ఒప్పందాన్ని జాగ్రత్తగా పరిశీలిస్తుంది. స్పష్టమైన నిబంధనలు రుణగ్రహీతకు రక్షణ ఇస్తాయి.",
                    "headline_te": "స్థిర వడ్డీ భద్రత",
                }]
            })
        raise AssertionError(f"Unexpected Ollama prompt: {prompt}")

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)

    report: dict = {}
    scenes = script_analyzer.analyze_script(
        script,
        max_scenes=4,
        require_telugu=True,
        duration_mode="expand_to_target",
        target_duration_seconds=45,
        approved_telugu={1: approved_s1},
        translation_report=report,
    )
    assert scenes[0]["telugu_approved"] is True
    assert scenes[0]["telugu_status"] == "approved"
    assert scenes[0]["narration_te"] == approved_s1
    assert scenes[1]["telugu_approved"] is False
    assert scenes[1]["telugu_status"] == "machine_draft"
    assert 1 in report["approved_scenes"]

    # Adjust concise Telugu must NEVER overwrite approved scene 1.
    monkeypatch.setattr(script_analyzer.requests, "post", lambda *a, **kw: _mock_json_response({
        "scenes": [{
            "scene_number": 2,
            "narration_te": "మీనా తన స్థిర వడ్డీ రేటు రుణాన్ని తనిఖీ చేస్తుంది. నిబంధనలు స్పష్టంగా ఉన్నాయి.",
            "headline_te": "స్థిర వడ్డీ భద్రత",
        }]
    }))
    concise = script_analyzer.adjust_telugu_concise(scenes)
    assert concise[0]["narration_te"] == approved_s1
    assert concise[0]["telugu_approved"] is True

    # End-to-end job passes EXACT approved narration_te to TTS & persists approval flags in storyboard.json.
    tts_inputs: list[tuple[str, str]] = []
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: concise)
    monkeypatch.setattr(main, "generate_visual", lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])

    def fake_voice(text, lang, p):
        tts_inputs.append((lang, text))
        _write_wav(p, 5.0)
        return p

    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", lambda sc, a, im, out, **kw: (out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(b"mp4"), 10.0)[2])

    req = GenerateRequest(script=script, max_scenes=4, approved_telugu={1: approved_s1})
    main._jobs["approved-job"] = {"job_id": "approved-job", "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job("approved-job", req)

    assert ("te", approved_s1) in tts_inputs
    sb = json.loads((tmp_path / "jobs" / "approved-job" / "storyboard.json").read_text(encoding="utf-8"))
    assert sb["scenes"][0]["telugu_approved"] is True
    assert sb["scenes"][0]["telugu_status"] == "approved"
    assert sb["scenes"][0]["approved_narration_te"] == approved_s1


@pytest.mark.parametrize("hash_state", ["missing", "stale", "matching"])
def test_job_exposes_approval_hash_warnings(monkeypatch, tmp_path, hash_state):
    english = "The children play outside."
    approved = "పిల్లలు బయట ఆడుకుంటారు."
    machine = "పిల్లలు బయట ఆటలు ఆడతారు."
    hashes = {
        "missing": None,
        "stale": ["old-source-hash"],
        "matching": [script_analyzer.compute_source_text_hash(english)],
    }
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(script_analyzer.requests, "post", lambda *a, **kw: _mock_json_response({
        "scenes": [{"scene_number": 1, "narration_te": machine, "headline_te": "పిల్లల ఆటలు",
                    "headline": "Playing Outside", "visual_prompt": "Children in a park"}]
    }))
    monkeypatch.setattr(main, "generate_visual", lambda scene, path: path)
    def voice(text, lang, path):
        path.write_bytes(b"audio")
        return path

    monkeypatch.setattr(main, "generate_voice", voice)
    monkeypatch.setattr(main, "media_duration", lambda path: 2.0)
    monkeypatch.setattr(main, "render_video", lambda scenes, audio, img, out, **kw: (out.write_bytes(b"mp4"), 2.0)[1])
    job_id = "approval-" + hash_state
    monkeypatch.setitem(main._jobs, job_id, {"job_id": job_id, "outputs": {}})
    main._process_job(job_id, GenerateRequest(
        script=english, generate_english=False, approved_telugu=[approved],
        approved_headlines_te={1: "పిల్లల ఆటలు"}, approved_source_hashes=hashes[hash_state],
    ))
    job = main.get_job(job_id)
    assert job["status"] == "completed", job.get("error")
    storyboard = json.loads((tmp_path / "jobs" / job_id / "storyboard.json").read_text(encoding="utf-8"))
    notices = [w for w in job["warnings"] if "source hash" in w]
    assert job["warnings"] == storyboard["warnings"]
    if hash_state == "matching":
        assert notices == []
    else:
        assert len(notices) == 1
        assert "Scene 1" in notices[0] and hash_state in notices[0]
    assert storyboard["scenes"][0]["narration_te"] == (machine if hash_state == "stale" else approved)


def test_editorial_headline_validation_rejects_fragments_and_omits_broken_titles():
    # Exact regression fragments from job 579e3c28-74a8-438a-b129-c39bd58c122b must fail validation.
    assert script_analyzer.is_editorial_english_headline(
        "When his bank resets the",
        "When his bank resets the rate, his interest cost may rise.",
    ) is False
    assert script_analyzer.is_editorial_english_headline(
        "Loans linked to MCLR may",
        "Loans linked to MCLR may also change depending on the schedule.",
    ) is False
    assert script_analyzer.is_editorial_english_headline(
        "A repo-rate hike can affect",
        "A repo-rate hike can affect borrowing costs over time.",
    ) is False
    assert script_analyzer.is_editorial_english_headline(
        "Repo Rate Impact on Loans",
        "A repo-rate hike can affect borrowing costs over time.",
    ) is True

    assert script_analyzer.is_editorial_telugu_headline(
        "ఈ ప్రతిఫలాలు కొన్ని విధానాలకు లేదా",
        "ఎంసీఎల్ఆర్ రుణాలు మారవచ్చు.",
    ) is False
    assert script_analyzer.is_editorial_telugu_headline(
        "అతని మొదటి ప్రశ్న సరళంగా ఉంది",
        "అతని మొదటి ప్రశ్న సరళంగా ఉంది: ఈఎంఐ పెరుగుతుందా?",
    ) is False
    assert script_analyzer.is_editorial_telugu_headline(
        "రెపో రేటు పెంపు ప్రభావం",
        "ఆర్‌బీఐ రెపో రేటును 50 బేసిస్ పాయింట్లు పెంచింది.",
    ) is True

    # If a candidate headline is completely broken without salvageable narration, omit rather than displaying broken text.
    prepared = main._prepare_render_scenes(
        [{"scene_number": 1, "headline": "the and or", "narration_en": ""}],
        "en",
    )
    assert prepared[0]["_render_headline"] == ""

    # An omitted Telugu _render_headline must NEVER fall back to English scene["headline"] inside ASS output.
    te_prepared = main._prepare_render_scenes(
        [{"scene_number": 1, "headline": "MCLR Linked Loans", "headline_te": "", "narration_te": ""}],
        "te",
    )
    assert te_prepared[0]["_render_headline"] == ""
    ass_check = Path(__file__).parent / "_tmp_omitted_check.ass"
    try:
        assert captions.write_bilingual_ass(te_prepared, [3.0], ass_check) is False
    finally:
        ass_check.unlink(missing_ok=True)


def test_long_telugu_headline_wraps_and_scales_within_canvas(tmp_path):
    long_te = "ఆర్‌బీఐ రెపో రేటు పెంపు: గృహ రుణ EMI మరియు వడ్డీపై ప్రభావం!"
    fitted = captions.fit_headline_layout(long_te, is_telugu=True)
    assert fitted is not None
    wrapped_text, font_size = fitted
    lines = wrapped_text.split(r"\N")
    assert len(lines) <= HEADLINE_MAX_LINES
    assert font_size >= HEADLINE_MIN_FONT_SIZE
    for line in lines:
        assert captions.measure_text_width_px(line, font_size, is_telugu=True) <= HEADLINE_MAX_WIDTH_PX
    # Acronyms / words must not be split mid-token across line break.
    assert all(word in long_te for word in wrapped_text.replace(r"\N", " ").split())

    # Unreasonably huge headline (>2 lines even at min_font) is cleanly omitted rather than clipped.
    absurd_te = " ".join(["ఆర్‌బీఐ రెపో రేటు పెంపు ప్రభావం మరియు రుణగ్రహీత గృహ రుణం ఈఎంఐ వివరాలు"] * 4)
    assert captions.fit_headline_layout(absurd_te, is_telugu=True) is None

    ass_path = tmp_path / "long_te.ass"
    assert captions.write_bilingual_ass(
        [{"_render_headline": long_te, "_render_language": "te"}],
        [4.0],
        ass_path,
    ) is True
    ass_text = ass_path.read_text(encoding="utf-8-sig")
    assert r"\N" in ass_text
    assert re.search(r"\\fs\d+", ass_text)


def test_preserve_script_exposes_duration_deviation_warnings(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: [{
        "scene_number": 1,
        "source_text_en": "RBI raised the repo rate.",
        "narration_en": "RBI raised the repo rate.",
        "narration_te": "ఆర్‌బీఐ రెపో రేటును పెంచింది.",
        "headline": "Repo Rate Hike",
        "headline_te": "రెపో రేటు పెంపు",
        "visual_prompt": "RBI headquarters building",
    }])
    monkeypatch.setattr(main, "generate_visual", lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])
    monkeypatch.setattr(main, "generate_voice", lambda text, lang, p: (_write_wav(p, 75.2 if lang == "en" else 79.2), p)[1])
    monkeypatch.setattr(main, "render_video", lambda sc, a, im, out, **kw: (out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(b"mp4"), sum(main.media_duration(x) for x in a))[2])

    req = GenerateRequest(
        script="RBI raised the repo rate for borrowers.",
        duration_mode="preserve_script",
        target_duration_seconds=60,
        max_scenes=1,
    )
    job_id = "preserve-warning-job"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job(job_id, req)

    job = main._jobs[job_id]
    assert job["status"] == "completed"
    assert any("English audio duration" in w and "54.0s–66.0s" in w for w in job["warnings"])
    assert any("Telugu audio duration" in w and "54.0s–66.0s" in w for w in job["warnings"])
    sb = json.loads((tmp_path / "jobs" / job_id / "storyboard.json").read_text(encoding="utf-8"))
    assert sb["duration_mode"] == "preserve_script"
    assert len(sb["warnings"]) == 2


def test_translation_failure_recovery_reports_preserved_repaired_and_unresolved(monkeypatch):
    # Parse helper recovers prose-wrapped JSON cleanly while still rejecting truncated strings.
    wrapped = 'Here is your JSON:\n{"scenes":[{"scene_number":1,"narration_te":"ఒక చిన్న చర్య."}]}\nDone!'
    assert script_analyzer._parse_ollama_json(wrapped)["scenes"][0]["scene_number"] == 1
    with pytest.raises(json.JSONDecodeError):
        script_analyzer._parse_ollama_json('{"scenes":[{"scene_number":2,"narration_te":"అసంపూర్ణ')

    # Multi-scene preserve_script path skips doomed monolithic 6-scene JSON and tracks repaired/preserved scenes.
    script = "First sentence here. Second sentence here. Third sentence here."

    def fake_post(url, json=None, timeout=180):
        prompt = json["prompt"]
        if "Do NOT generate Telugu in this step" in prompt:
            return _mock_json_response({
                "scenes": [
                    {"scene_number": 1, "headline": "Opening Point"},
                    {"scene_number": 2, "headline": "Middle Detail"},
                    {"scene_number": 3, "headline": "Closing Impact"},
                ]
            })
        if "Translate all 1 scenes" in prompt:
            if '"scene_number": 2' in prompt:
                return _mock_raw_response('{"scenes":[{"scene_number":2,"narration_te":"అసంపూర్ణ')
            if '"scene_number": 1' in prompt:
                return _mock_json_response({"scenes": [{"scene_number": 1, "narration_te": "మొదటి పూర్తి తెలుగు వాక్యం.", "headline_te": "మొదటి అంశం"}]})
            if '"scene_number": 3' in prompt:
                return _mock_json_response({"scenes": [{"scene_number": 3, "narration_te": "మూడవ పూర్తి తెలుగు వాక్యం.", "headline_te": "ముగింపు అంశం"}]})
        if "Translate EVERY sentence of scene 2" in prompt:
            return _mock_json_response({"scene_number": 2, "narration_te": "రెండవ పూర్తి తెలుగు వాక్యం.", "headline_te": "రెండవ అంశం"})
        raise AssertionError(f"Unexpected prompt: {prompt}")

    monkeypatch.setattr(script_analyzer.requests, "post", fake_post)
    report: dict = {}
    scenes = script_analyzer.analyze_script(script, max_scenes=3, require_telugu=True, translation_report=report)
    assert len(scenes) == 3
    assert report["repaired_scenes"] == [2]
    assert report["unresolved_scenes"] == []
