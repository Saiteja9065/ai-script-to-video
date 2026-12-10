"""Regression tests for Phase 2B.2 (F-01, F-02, F-03, F-04, F-05, F-07, F-10)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Barrier, Event
import time
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from backend import (
    captions,
    config,
    duration_planner,
    glossary,
    main,
    script_analyzer,
    text_segmentation,
)
from backend.models import GenerateRequest


def _mock_ollama_json(payload: dict):
    resp = Mock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"response": json.dumps(payload, ensure_ascii=False)}
    return resp


def test_f01_duration_adjustment_tts_failure_rolls_back_atomically(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    initial_scenes = [
        {
            "scene_number": 1,
            "source_text_en": "First source sentence.",
            "expansion_en": "",
            "narration_en": "First source sentence.",
            "narration_te": "మొదటి వాక్యం ఇక్కడ ఉంది.",
            "visual_prompt": "Sunrise street",
            "headline": "First Scene",
            "headline_te": "మొదటి దృశ్యం",
            "motion": "ken_burns",
            "transition": "fade",
        },
        {
            "scene_number": 2,
            "source_text_en": "Second source sentence.",
            "expansion_en": "",
            "narration_en": "Second source sentence.",
            "narration_te": "రెండవ వాక్యం ఇక్కడ ఉంది.",
            "visual_prompt": "Warm evening home",
            "headline": "Second Scene",
            "headline_te": "రెండవ దృశ్యం",
            "motion": "zoom_in",
            "transition": "fade",
        },
    ]
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: [dict(s) for s in initial_scenes])
    monkeypatch.setattr(
        main,
        "expand_scenes_further",
        lambda scenes, *a, **kw: [
            {
                **s,
                "expansion_en": f"Expanded line for scene {s['scene_number']}.",
                "narration_en": f"{s['source_text_en']} Expanded line for scene {s['scene_number']}.",
                "narration_te": f"{s['narration_te']} అదనపు వివరణ ఇక్కడ ఉంది.",
            }
            for s in scenes
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )

    def fake_voice(text, lang, p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        if lang == "en" and "Expanded line" in text:
            if p.name == "english_01.mp3":
                # Scene 1 succeeds inside staging dir before Scene 2 fails!
                p.write_bytes(b"STAGED_CANDIDATE_1")
                return p
            raise RuntimeError("Transient Edge TTS error on scene 2")
        tag = f"ORIG_{lang}_{p.name}".encode("utf-8")
        p.write_bytes(tag)
        return p

    rendered_calls: list[tuple[str, list[str], list[Path]]] = []

    def fake_render(scenes, audio_paths, image_paths, out_path, **kw):
        rendered_calls.append((
            out_path.name,
            [s["narration_en"] for s in scenes],
            list(audio_paths),
        ))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"mp4")
        return 10.0

    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", fake_render)

    job_id = "f01-rollback-job"
    main._jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "message": "queued",
        "outputs": {},
        "warnings": [],
        "error": None,
    }
    req = GenerateRequest(
        script="First source sentence. Second source sentence.",
        duration_mode="expand_to_target",
        target_duration_seconds=45,
        generate_english=True,
        generate_telugu=True,
    )
    main._process_job(job_id, req)

    job_dir = tmp_path / "jobs" / job_id
    # Versioned directory audio_v1 remains active and untouched; failed candidate audio_v2 is removed.
    assert (job_dir / "audio_v1" / "english_01.mp3").read_bytes() == b"ORIG_en_english_01.mp3"
    assert (job_dir / "audio_v1" / "english_02.mp3").read_bytes() == b"ORIG_en_english_02.mp3"
    assert not (job_dir / "audio_v2").exists()
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["active_version"] == 1

    sb = json.loads((job_dir / "storyboard.json").read_text(encoding="utf-8"))
    assert [s["narration_en"] for s in sb["scenes"]] == [
        "First source sentence.",
        "Second source sentence.",
    ]
    assert sb["adjustment_attempts"][0]["status"] == "failed"
    assert any("keeping initial narration" in w.lower() for w in sb["warnings"])
    assert rendered_calls[0][1] == ["First source sentence.", "Second source sentence."]
    assert rendered_calls[0][2] == [
        job_dir / "audio_v1" / "english_01.mp3",
        job_dir / "audio_v1" / "english_02.mp3",
    ]


def test_f01_pre_render_consistency_rejects_mismatched_storyboard_and_audio(tmp_path):
    p1 = tmp_path / "english_01.mp3"
    p1.write_bytes(b"audio")
    scenes = [{"scene_number": 1, "narration_en": "Updated sentence.", "narration_te": "తెలుగు", "telugu_status": "approved"}]
    audio_by_lang = {
        "en": ([p1], [2.5], ["Stale original sentence."], [[]]),
    }
    with pytest.raises(RuntimeError, match="Pre-render narration mismatch"):
        main._verify_render_consistency(scenes, audio_by_lang, [("en", "english")])


def test_f02_4_word_translation_rejected_for_long_source_and_marked_unresolved(monkeypatch):
    long_en = "Ravi asked Meena why the floating-rate home loan reset date changed by 50 basis points."
    short_4_word_te = "రవి మీనాను వివరాలు అడిగాడు."
    ok, reason = duration_planner.validate_telugu_scene_alignment(long_en, short_4_word_te)
    assert ok is False
    assert "word_count_short" in reason

    # If both batch and repair return the insufficient 4-word Telugu, status becomes unresolved and raises.
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        lambda *a, **kw: _mock_ollama_json({
            "scenes": [{
                "scene_number": 1,
                "narration_te": short_4_word_te,
                "headline": "Home Loan Reset Date",
                "headline_te": "రుణ రీసెట్ తేదీ",
                "visual_prompt": "Couple reviewing loan documents",
            }]
        }),
    )
    report: dict = {}
    with pytest.raises(script_analyzer.ScenePlanningWarning, match="failed final validation"):
        script_analyzer.analyze_script(
            long_en,
            max_scenes=4,
            require_telugu=True,
            translation_report=report,
        )
    assert report["unresolved_scenes"] == [1]


def test_f02_numbers_percentages_names_and_glossary_enforced():
    en = (
        "Ravi told Meena that RBI cut the repo rate by 50 basis points to 5.50% "
        "on his home loan EMI."
    )
    good_te = (
        "రవి మీనాతో ఆర్‌బీఐ రెపో రేటును 50 బేసిస్ పాయింట్లు తగ్గించి 5.50% చేసిందని, "
        "దానితో గృహ రుణం ఈఎంఐ మారుతుందని చెప్పాడు."
    )
    assert duration_planner.validate_telugu_scene_alignment(en, good_te) == (True, "ok")

    # Missing percentage
    bad_pct = good_te.replace("5.50%", "")
    assert duration_planner.validate_telugu_scene_alignment(en, bad_pct)[0] is False

    # Changed number
    bad_num = good_te.replace("50", "25")
    assert duration_planner.validate_telugu_scene_alignment(en, bad_num)[0] is False

    # Dropped character name
    bad_name = good_te.replace("మీనాతో", "స్నేహితుడితో")
    assert duration_planner.validate_telugu_scene_alignment(en, bad_name) == (False, "missing_character_name:meena")


def test_f02_unresolved_scene_blocked_before_tts(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    tts_called: list[str] = []

    monkeypatch.setattr(
        main,
        "analyze_script",
        lambda *a, **kw: [{
            "scene_number": 1,
            "source_text_en": "RBI raised the repo rate by 50 basis points.",
            "narration_en": "RBI raised the repo rate by 50 basis points.",
            "narration_te": "తప్పు అనువాదం మాత్రమే.",
            "telugu_approved": False,
            "telugu_status": "unresolved",
            "headline": "Repo Rate Hike",
            "headline_te": "రెపో రేటు పెంపు",
            "visual_prompt": "Bank facade",
        }],
    )
    monkeypatch.setattr(main, "generate_voice", lambda *a, **kw: tts_called.append("called"))

    job_id = "f02-blocked-tts"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job(job_id, GenerateRequest(script="RBI raised the repo rate by 50 basis points."))

    assert main._jobs[job_id]["status"] == "failed"
    assert tts_called == []


@pytest.mark.parametrize(("english", "wrong", "right", "reason"), [
    ("Borrowers asked.", "రుణదాతలు అడిగారు.", "రుణగ్రహీతలు అడిగారు.", "borrower_lender"),
    ("Lenders asked.", "రుణగ్రహీతలు అడిగారు.", "రుణదాతలు అడిగారు.", "lender_borrower"),
])
def test_role_reversals_in_both_directions(english, wrong, right, reason):
    assert glossary.validate_telugu_glossary_compliance(english, wrong) == (
        False, "glossary_semantic_role_reversal_" + reason
    )
    assert glossary.validate_telugu_glossary_compliance(english, right) == (True, "ok")
    assert glossary.validate_telugu_glossary_compliance(
        "The borrower paid the lender.", "రుణగ్రహీత రుణదాతకు చెల్లించాడు."
    ) == (True, "ok")


def test_validation_uses_active_glossary_entry():
    entries = glossary.get_active_glossary({"Repo rate": "విధాన రేటు"})
    assert glossary.validate_telugu_glossary_compliance("Repo rate", "విధాన రేటు", glossary=entries) == (True, "ok")
    assert glossary.validate_telugu_glossary_compliance("Repo rate", "రెపో", glossary=entries) == (
        False, "missing_glossary_term:Repo rate"
    )


def test_home_and_generic_floating_loans_remain_distinct():
    english = "Compare a floating-rate home loan and a floating-rate loan."
    telugu = "ఫ్లాటింగ్ రేటు ఇంటి లోన్ మరియు ఫ్లాటింగ్ రేట్ లోన్."
    result = glossary.normalize_telugu_terminology(telugu, english)
    assert result == "ఫ్లోటింగ్ వడ్డీ రేటు గృహ రుణం మరియు ఫ్లోటింగ్ వడ్డీ రేటు రుణం."
    assert glossary.normalize_telugu_terminology(result, english) == result
    assert not glossary.validate_telugu_glossary_compliance(english, result.replace("గృహ ", ""))[0]


def test_f03_lender_never_reversed_to_borrower_and_records_operations():
    src = "The lender explained the EMI and interest cost terms to the borrower."
    te = "రుణదాత తన రుణగ్రహీతకు ఎమ్ఐ మరియు వడ్డీ ఖర్చులు వివరాలను చెప్పాడు."
    ops: list[dict[str, str]] = []
    norm = glossary.normalize_telugu_terminology(te, src, operations=ops)

    # Role preservation: lender ("రుణదాత") must stay "రుణదాత", not become "రుణగ్రహీత"!
    assert "రుణదాత" in norm
    assert "రుణగ్రహీతకు" in norm
    # Safe glossary normalization works and logs operations cleanly.
    assert "ఈఎంఐ" in norm
    assert "వడ్డీ ఖర్చు" in norm
    assert {op["term_en"] for op in ops} >= {"EMI", "Interest cost"}

    # Semantic hallucination/inversion rejected by validation rather than silently rewritten.
    hallucinated = glossary.normalize_telugu_terminology(
        "చొరబాటు కాలాన్ని ఆర్‌బిఐ పొడిగించింది.",
        "RBI extended the repayment period.",
    )
    assert "చొరబాటు" in hallucinated
    assert duration_planner.validate_telugu_scene_alignment(
        "RBI extended the repayment period.", hallucinated
    )[0] is False


def test_f04_shared_segmentation_handles_abbreviations_decimals_and_fragments():
    assert script_analyzer.split_sentences is text_segmentation.split_sentences

    script = (
        "Dr. Rao paid Rs. 5,000 for file No. 12. "
        "The rate fell approx. 0.50% to 5.50%. "
        "Next cycle begins."
    )
    parts = text_segmentation.split_sentences(script)
    assert parts == [
        "Dr. Rao paid Rs. 5,000 for file No. 12.",
        "The rate fell approx. 0.50% to 5.50%.",
        "Next cycle begins.",
    ]

    # Multiline currency / abbreviation stubs are merged instead of standalone broken scenes.
    fragmented = "Rs.\n500.\nMonthly fee applies.\nApprox.\n5.50%\nNext check starts."
    merged = text_segmentation.split_sentences(fragmented)
    assert not any(p.strip() in {"Rs.", "Approx.", "500.", "5.50%"} for p in merged)

    # Valid short 2-word complete sentences remain independent.
    assert text_segmentation.split_sentences("First event. Second event.") == [
        "First event.",
        "Second event.",
    ]


def test_f05_bounded_single_worker_queue_serializes_jobs_and_sets_ollama_concurrency(monkeypatch):
    assert config.OLLAMA_CONCURRENCY == 1
    assert os.environ.get("OLLAMA_NUM_PARALLEL") == "1"

    # Wait briefly if any prior test left an item in the worker queue.
    main._job_queue.join()

    active = 0
    max_active = 0
    executed_ids: list[str] = []
    started_first = Barrier(2)

    def fake_process_job(job_id: str, request: GenerateRequest):
        nonlocal active, max_active
        with main._jobs_lock:
            main._jobs[job_id]["status"] = "processing"
        active += 1
        max_active = max(max_active, active)
        if len(executed_ids) == 0:
            try:
                started_first.wait(timeout=1.5)
            except Exception:
                pass
            time.sleep(0.05)
        executed_ids.append(job_id)
        active -= 1
        with main._jobs_lock:
            main._jobs[job_id]["status"] = "completed"

    monkeypatch.setattr(main, "_process_job", fake_process_job)

    for jid in ("queue-job-1", "queue-job-2"):
        main._jobs[jid] = {"job_id": jid, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}

    main._enqueue_job("queue-job-1", GenerateRequest(script="First bounded queue test script."))
    started_first.wait(timeout=2.0)
    main._enqueue_job("queue-job-2", GenerateRequest(script="Second bounded queue test script."))
    assert main._jobs["queue-job-2"]["status"] == "queued"

    main._job_queue.join()
    assert max_active == 1
    assert executed_ids == ["queue-job-1", "queue-job-2"]
    assert main._jobs["queue-job-1"]["status"] == "completed"
    assert main._jobs["queue-job-2"]["status"] == "completed"


def test_f07_approved_telugu_headline_protected_and_overflow_adjusted(tmp_path):
    # Long approved Telugu headline intentionally exceeds standard 2-line width & repeats across both scenes.
    long_approved_hl = (
        "రిజర్వ్ బ్యాంక్ ఆఫ్ ఇండియా రెపో రేటు నిర్ణయంతో గృహ రుణ EMI చెల్లింపులపై ప్రభావం"
    )
    base = [
        {
            "scene_number": 1,
            "source_text_en": "RBI repo decision affects EMIs.",
            "narration_en": "RBI repo decision affects EMIs.",
            "narration_te": "ఆర్‌బీఐ రెపో రేటు నిర్ణయం ఈఎంఐలపై ప్రభావం చూపుతుంది.",
        },
        {
            "scene_number": 2,
            "source_text_en": "Borrowers check reset dates.",
            "narration_en": "Borrowers check reset dates.",
            "narration_te": "రుణగ్రహీతలు రీసెట్ తేదీలను పరిశీలిస్తారు.",
        },
    ]
    approved = script_analyzer.apply_approved_telugu(
        base,
        approved_telugu={
            1: "ఆర్‌బీఐ రెపో రేటు నిర్ణయం ఈఎంఐపై ప్రభావం చూపుతుంది.",
            2: "రుణగ్రహీతలు రీసెట్ తేదీలను పరిశీలిస్తారు.",
        },
        approved_headlines_te={1: long_approved_hl, 2: long_approved_hl},
    )
    assert approved[0]["headline_te_approved"] is True
    assert approved[0]["approved_headline_te"] == long_approved_hl
    assert approved[0]["headline_te_status"] == "approved"

    # Neither _merge_ollama_enrichment nor deduplicate_telugu_headlines may mutate or suffix "(2)".
    enriched = script_analyzer._merge_ollama_enrichment(
        approved,
        [
            {"scene_number": 1, "headline": "Repo Impact", "headline_te": "మార్చిన శీర్షిక 1", "visual_prompt": "Bank"},
            {"scene_number": 2, "headline": "Reset Dates", "headline_te": "మార్చిన శీర్షిక 2", "visual_prompt": "Home"},
        ],
    )
    deduped = script_analyzer.deduplicate_telugu_headlines(enriched)
    assert deduped[0]["headline_te"] == long_approved_hl
    assert deduped[1]["headline_te"] == long_approved_hl

    render_warnings: list[str] = []
    prepared = main._prepare_render_scenes(deduped, "te", warnings=render_warnings)
    assert prepared[0]["_render_headline"] == long_approved_hl
    assert prepared[1]["_render_headline"] == long_approved_hl
    assert any("approved Telugu headline exceeds standard width" in w for w in render_warnings)

    ass_out = tmp_path / "telugu.ass"
    assert captions.write_bilingual_ass(prepared, [4.0, 4.0], ass_out) is True
    ass_txt = ass_out.read_text(encoding="utf-8-sig")
    # Every word of the approved headline must be present cleanly without truncation or "(2)".
    for token in ("రిజర్వ్", "EMI", "ప్రభావం"):
        assert token in ass_txt


def test_f10_caption_source_integrity_handles_dropped_duplicated_and_reordered_events():
    # 1) Dropped middle word ("small") must NEVER drop from captions or claim word_boundary.
    src_dropped = "One small spark helps"
    ev_dropped = [
        {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_000_000, "text": "One"},
        {"type": "WordBoundary", "offset": 6_000_000, "duration": 3_000_000, "text": "spark"},
        {"type": "WordBoundary", "offset": 9_500_000, "duration": 3_000_000, "text": "helps"},
    ]
    res_dropped = captions.normalize_scene_word_boundaries(src_dropped, 1.5, ev_dropped, scene_number=1)
    assert [c.text for c in res_dropped.cues] == ["One", "small", "spark", "helps"]
    assert res_dropped.strategy == "partial_word_fallback"
    assert res_dropped.cues[1].source != "word_boundary"
    assert res_dropped.cues[0].end_sec <= res_dropped.cues[1].start_sec <= res_dropped.cues[1].end_sec <= res_dropped.cues[2].start_sec

    # 2) Duplicated boundary token ("One", "One") must not duplicate output cues or claim word_boundary.
    src_dup = "One spark helps"
    ev_dup = [
        {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_000_000, "text": "One"},
        {"type": "WordBoundary", "offset": 3_200_000, "duration": 1_500_000, "text": "One"},
        {"type": "WordBoundary", "offset": 5_000_000, "duration": 3_000_000, "text": "spark"},
        {"type": "WordBoundary", "offset": 8_500_000, "duration": 3_000_000, "text": "helps"},
    ]
    res_dup = captions.normalize_scene_word_boundaries(src_dup, 1.4, ev_dup, scene_number=1)
    assert [c.text for c in res_dup.cues] == ["One", "spark", "helps"]
    assert res_dup.strategy == "partial_word_fallback"

    # 3) Reordered timeline events (today @ 0.1s, Ravi @ 1.2s) preserve exact source order without claiming word_boundary.
    src_reord = "Ravi checked EMI today"
    ev_reord = [
        {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_000_000, "text": "today"},
        {"type": "WordBoundary", "offset": 4_000_000, "duration": 2_000_000, "text": "checked"},
        {"type": "WordBoundary", "offset": 7_000_000, "duration": 2_000_000, "text": "EMI"},
        {"type": "WordBoundary", "offset": 10_000_000, "duration": 2_000_000, "text": "Ravi"},
    ]
    res_reord = captions.normalize_scene_word_boundaries(src_reord, 1.5, ev_reord, scene_number=1)
    assert [c.text for c in res_reord.cues] == ["Ravi", "checked", "EMI", "today"]
    assert res_reord.strategy != "word_boundary"
    assert all(
        res_reord.cues[i].end_sec <= res_reord.cues[i + 1].start_sec
        for i in range(len(res_reord.cues) - 1)
    )


def test_d1_manifest_replace_failure_and_empty_candidate_preserve_v1(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")

    initial_scenes = [
        {
            "scene_number": 1,
            "source_text_en": "First scene text.",
            "narration_en": "First scene text.",
            "narration_te": "మొదటి దృశ్యం తెలుగు పాఠ్యం ఇక్కడ ఉంది.",
            "headline": "First Scene",
            "headline_te": "మొదటి దృశ్యం",
            "visual_prompt": "Street",
        },
        {
            "scene_number": 2,
            "source_text_en": "Second scene text.",
            "narration_en": "Second scene text.",
            "narration_te": "రెండవ దృశ్యం తెలుగు పాఠ్యం ఇక్కడ ఉంది.",
            "headline": "Second Scene",
            "headline_te": "రెండవ దృశ్యం",
            "visual_prompt": "Home",
        },
    ]
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: [dict(s) for s in initial_scenes])
    monkeypatch.setattr(
        main,
        "expand_scenes_further",
        lambda scenes, *a, **kw: [
            {
                **s,
                "expansion_en": "Expanded detail adds clear context.",
                "narration_en": f"{s['source_text_en']} Expanded detail adds clear context.",
                "narration_te": f"{s['narration_te']} అదనపు వివరణ స్పష్టమైన సందర్భాన్ని అందిస్తుంది.",
            }
            for s in scenes
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )

    real_replace = os.replace

    def flaky_replace(src, dst):
        if str(dst).endswith("manifest.json") and Path(src).is_file():
            payload = json.loads(Path(src).read_text(encoding="utf-8"))
            if payload.get("active_version") == 2:
                raise OSError("Simulated disk error during manifest activation")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    monkeypatch.setattr(
        main,
        "generate_voice",
        lambda text, lang, p: (
            p.parent.mkdir(parents=True, exist_ok=True),
            p.write_bytes(f"{p.parent.name}:{lang}:{p.name}".encode("utf-8")),
            p,
        )[2],
    )

    rendered_paths: list[list[Path]] = []
    monkeypatch.setattr(
        main,
        "render_video",
        lambda sc, audio, img, out, **kw: (
            rendered_paths.append(list(audio)),
            out.write_bytes(b"mp4"),
            10.0,
        )[2],
    )

    job_id = "d1-manifest-fail"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job(
        job_id,
        GenerateRequest(script="First scene text. Second scene text.", duration_mode="expand_to_target", target_duration_seconds=45),
    )

    job_dir = tmp_path / "jobs" / job_id
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["active_version"] == 1
    assert not (job_dir / "audio_v2").exists()
    assert rendered_paths[0] == [job_dir / "audio_v1" / "english_01.mp3", job_dir / "audio_v1" / "english_02.mp3"]
    assert rendered_paths[1] == [job_dir / "audio_v1" / "telugu_01.mp3", job_dir / "audio_v1" / "telugu_02.mp3"]

    # Mixed-version check refuses mixed audio_v1 / audio_v2 paths before rendering.
    v1_path = job_dir / "audio_v1" / "english_01.mp3"
    v2_dir = job_dir / "audio_v2"
    v2_dir.mkdir()
    v2_path = v2_dir / "english_02.mp3"
    v2_path.write_bytes(b"mixed")
    with pytest.raises(RuntimeError, match="Mixed audio version"):
        main._verify_render_consistency(
            initial_scenes,
            {"en": ([v1_path, v2_path], [2.0, 2.0], [s["narration_en"] for s in initial_scenes], [[], []])},
            [("en", "english")],
            job_dir=job_dir,
            active_version=1,
        )

    # Candidate missing/empty MP3 validation rejects incomplete candidate directory cleanly.
    empty_file = v2_dir / "english_01.mp3"
    empty_file.write_bytes(b"")
    with pytest.raises(RuntimeError, match="missing or empty"):
        main._validate_audio_version_complete(
            {"en": ([empty_file, v2_path], [2.0, 2.0], [s["narration_en"] for s in initial_scenes], [[], []])},
            initial_scenes,
            v2_dir,
            require_physical_files=True,
        )


@pytest.mark.parametrize("failure", [None, "activation_return", "bookkeeping"])
def test_version_promotion_preserves_committed_audio(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    initial_scenes = [
        {
            "scene_number": 1,
            "source_text_en": "First source sentence.",
            "narration_en": "First source sentence.",
            "narration_te": "మొదటి వాక్యం తెలుగులో పూర్తిగా ఉంది.",
            "headline": "First",
            "headline_te": "మొదటి అంశం",
            "visual_prompt": "Scene",
        }
    ]
    monkeypatch.setattr(main, "analyze_script", lambda *a, **kw: [dict(s) for s in initial_scenes])
    monkeypatch.setattr(
        main,
        "expand_scenes_further",
        lambda sc, *a, **kw: [
            {
                **sc[0],
                "expansion_en": "Expanded continuation.",
                "narration_en": "First source sentence. Expanded continuation.",
                "narration_te": "మొదటి వాక్యం తెలుగులో పూర్తిగా ఉంది. అదనపు వివరణ జతచేయబడింది.",
            }
        ],
    )
    monkeypatch.setattr(main, "generate_visual", lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2])
    monkeypatch.setattr(
        main,
        "generate_voice",
        lambda text, lang, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"audio"), p)[2],
    )
    seen_render_audio: list[Path] = []
    monkeypatch.setattr(
        main,
        "render_video",
        lambda sc, audio, img, out, **kw: (seen_render_audio.extend(audio), out.write_bytes(b"mp4"), 46.0)[2],
    )

    original_activate = main._activate_audio_version

    def observe_activation(job_dir, manifest, version, *args, **kwargs):
        result = original_activate(job_dir, manifest, version, *args, **kwargs)
        if version == 2:
            published = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
            assert published["versions"]["1"]["status"] == "inactive"
            assert published["versions"]["2"]["status"] == "active"
            if failure == "activation_return":
                raise RuntimeError("injected after manifest replacement")
        return result

    monkeypatch.setattr(main, "_activate_audio_version", observe_activation)
    if failure == "bookkeeping":
        class BrokenMetadata(dict):
            def __setitem__(self, key, value):
                if key == "audio_version":
                    raise RuntimeError("injected during bookkeeping")
                super().__setitem__(key, value)

        original_attempt = main._run_atomic_adjustment_attempt

        def fail_bookkeeping(**kwargs):
            kwargs["attempt_meta"] = BrokenMetadata(kwargs["attempt_meta"])
            return original_attempt(**kwargs)

        monkeypatch.setattr(main, "_run_atomic_adjustment_attempt", fail_bookkeeping)

    job_id = "d1-v2-clean"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job(
        job_id,
        GenerateRequest(script="First source sentence.", duration_mode="expand_to_target", target_duration_seconds=45),
    )

    job_dir = tmp_path / "jobs" / job_id
    published = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert published["active_version"] == 2
    assert (job_dir / "audio_v2" / "english_01.mp3").read_bytes() == b"audio"
    if failure:
        assert main._jobs[job_id]["status"] == "failed"
        assert "injected" in main._jobs[job_id]["error"]
        assert published["versions"]["1"]["status"] == "inactive"
        return
    assert set(published["versions"]) == {"2"}
    assert not (job_dir / "audio_v1").exists()
    assert (job_dir / "audio_v2").is_dir()
    assert all(p.parent == (job_dir / "audio_v2") for p in seen_render_audio)
    assert main._jobs[job_id]["outputs"]["english"]["audio_version"] == 2


def test_audio_cleanup_retains_locked_version_then_prunes_it_on_retry(tmp_path, monkeypatch):
    manifest = {"active_version": 2, "versions": {}}
    for key in ("1", "2", "3"):
        directory = tmp_path / f"audio_v{key}"
        directory.mkdir()
        manifest["versions"][key] = {
            "version_dir": directory.name,
            "status": "active" if key == "2" else "inactive",
        }
    main._write_manifest_atomic(tmp_path, manifest)

    def fail_write(*args):
        raise OSError("cannot update manifest")

    with monkeypatch.context() as patch:
        patch.setattr(main, "_write_manifest_atomic", fail_write)
        with pytest.raises(OSError, match="cannot update manifest"):
            main._cleanup_obsolete_audio_versions(tmp_path, manifest)
    assert all((tmp_path / f"audio_v{key}").is_dir() for key in ("1", "2", "3"))

    original_remove = main.shutil.rmtree

    def remove_unlocked(path, **kwargs):
        if path.name != "audio_v1":
            original_remove(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(main.shutil, "rmtree", remove_unlocked)
        main._cleanup_obsolete_audio_versions(tmp_path, manifest)
    assert set(manifest["versions"]) == {"1", "2"}
    assert manifest["versions"]["1"]["status"] == "inactive"
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert not (tmp_path / "audio_v3").exists()

    main._cleanup_obsolete_audio_versions(tmp_path, manifest)
    assert set(manifest["versions"]) == {"2"}
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert not (tmp_path / "audio_v1").exists()
    assert (tmp_path / "audio_v2").is_dir()


def test_d2_short_scene_validation_and_truncated_or_dropped_final_sentence():
    # 3-word English: reject "అవును", accept concise 2-word Telugu.
    assert duration_planner.validate_telugu_scene_alignment("Rates rose fast.", "అవును")[0] is False
    assert duration_planner.validate_telugu_scene_alignment("Rates rose fast.", "వడ్డీ పెరిగింది.")[0] is True

    # 5-word English: reject "అవును", accept concise 4-word Telugu.
    en_5 = "Quick small kindness helps everyone."
    assert duration_planner.validate_telugu_scene_alignment(en_5, "అవును")[0] is False
    assert duration_planner.validate_telugu_scene_alignment(en_5, "చిన్న దయ అందరికీ మేలు.")[0] is True

    # 10-word English: reject 1-word and 3-word truncated Telugu, accept concise 5-word Telugu.
    en_10 = "Banks adjust lending rates after policy meetings conclude in Mumbai."
    assert duration_planner.validate_telugu_scene_alignment(en_10, "అవును")[0] is False
    assert duration_planner.validate_telugu_scene_alignment(en_10, "బ్యాంకులు రేట్లు మార్చాయి.")[0] is False
    assert duration_planner.validate_telugu_scene_alignment(
        en_10, "సమావేశాల తర్వాత బ్యాంకులు రేట్లు మారుస్తాయి."
    )[0] is True

    # 12-word English: reject 3-word truncated response, accept valid glossary translation.
    en_12 = "Borrowers with home loans should inspect their reset dates carefully today."
    assert duration_planner.validate_telugu_scene_alignment(en_12, "రేట్లు మారాయి నేడు.")[0] is False
    assert duration_planner.validate_telugu_scene_alignment(
        en_12, "గృహ రుణం తీసుకున్న రుణగ్రహీతలు నేడు రీసెట్ తేదీని జాగ్రత్తగా పరిశీలించాలి."
    )[0] is True

    # Dropped final sentence in a multi-sentence scene must fail!
    multi_en = "RBI cut repo rate. Meena checked EMI today."
    dropped_final_te = "ఆర్‌బీఐ రెపో రేటు తగ్గించింది."
    assert duration_planner.validate_telugu_scene_alignment(multi_en, dropped_final_te)[0] is False


def test_d3_queue_overflow_worker_survival_mkdir_failure_and_shutdown(monkeypatch, tmp_path):
    storage_dir = tmp_path / "storage"
    jobs_dir = storage_dir / "jobs"
    assets_dir = storage_dir / "assets"
    monkeypatch.setattr(config, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(main, "ASSETS_DIR", assets_dir)
    main.reset_job_queue(maxsize=1, clear_jobs=True)
    orig_process_job = main._process_job

    gate = Event()
    worker_threads: set[int] = set()

    def slow_exec(job_id: str, req: GenerateRequest):
        import threading
        worker_threads.add(threading.get_ident())
        with main._jobs_lock:
            main._jobs[job_id]["status"] = "processing"
        gate.wait(timeout=3.0)
        if "explode" in req.script:
            raise RuntimeError("Simulated uncaught worker failure")
        with main._jobs_lock:
            main._jobs[job_id]["status"] = "completed"

    monkeypatch.setattr(main, "_process_job", slow_exec)
    client = TestClient(main.app)

    # 1) Bounded overflow returns HTTP 429 cleanly (maxsize=1).
    r1 = client.post("/generate", json={"script": "First queued job script here."})
    assert r1.status_code == 200
    # Wait briefly until worker dequeues r1 so slot opens, then enqueue 2nd into capacity=1 queue -> 3rd gets 429!
    deadline = time.time() + 2.0
    while main._jobs[r1.json()["job_id"]]["status"] != "processing" and time.time() < deadline:
        time.sleep(0.01)
    r2 = client.post("/generate", json={"script": "Second queued explode job script."})
    assert r2.status_code == 200
    r3 = client.post("/generate", json={"script": "Third overflow job script."})
    assert r3.status_code == 429
    assert "queue is full" in r3.json()["detail"].lower()

    gate.set()
    main._job_queue.join()
    # Failed job marked failed and DID NOT kill the single worker!
    assert client.get(f"/jobs/{r1.json()['job_id']}").json()["status"] == "completed"
    assert client.get(f"/jobs/{r2.json()['job_id']}").json()["status"] == "failed"

    # Next job still executes on the exact same single worker thread!
    r4 = client.post("/generate", json={"script": "Recovery fourth job script."})
    assert r4.status_code == 200
    main._job_queue.join()
    assert client.get(f"/jobs/{r4.json()['job_id']}").json()["status"] == "completed"
    assert len(worker_threads) == 1

    # 2) mkdir failure inside _process_job fails cleanly without killing worker.
    main.reset_job_queue(maxsize=4, clear_jobs=False)
    monkeypatch.setattr(main, "_process_job", orig_process_job)
    orig_mkdir = Path.mkdir

    def fail_mkdir(self, *a, **kw):
        if "mkdir-fail-job" in str(self):
            raise PermissionError("Read-only filesystem")
        return orig_mkdir(self, *a, **kw)

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    main._jobs["mkdir-fail-job"] = {"job_id": "mkdir-fail-job", "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job("mkdir-fail-job", GenerateRequest(script="Directory creation failure test script."))
    assert main._jobs["mkdir-fail-job"]["status"] == "failed"
    assert "Read-only filesystem" in main._jobs["mkdir-fail-job"]["error"]

    # 3) Graceful shutdown fails queued unstarted jobs rather than leaving them stuck.
    gate2 = Event()

    def blocking_exec(job_id: str, req: GenerateRequest):
        with main._jobs_lock:
            main._jobs[job_id]["status"] = "processing"
        gate2.wait(timeout=3.0)
        with main._jobs_lock:
            main._jobs[job_id]["status"] = "completed"

    monkeypatch.setattr(main, "_process_job", blocking_exec)
    main.reset_job_queue(maxsize=4, clear_jobs=True)
    j_run = client.post("/generate", json={"script": "Running shutdown job script."}).json()["job_id"]
    deadline = time.time() + 2.0
    while main._jobs[j_run]["status"] != "processing" and time.time() < deadline:
        time.sleep(0.01)
    j_wait = client.post("/generate", json={"script": "Queued shutdown job script."}).json()["job_id"]
    gate2.set()
    main.shutdown_worker(wait=True, timeout=5.0, cancel_queued=True)
    assert main._jobs[j_wait]["status"] == "failed"
    assert "shut down" in main._jobs[j_wait]["error"].lower()
    main.reset_job_queue(clear_jobs=True)


def test_d4_rate_not_turned_into_loan_and_emi_premium_and_adjustment_reporting(monkeypatch):
    # Rate-only sentences must NEVER become loan phrases!
    rate_float = glossary.normalize_telugu_terminology(
        "ఫ్లాటింగ్ రేటు పెరిగింది.", "Floating rate increased.", scene_number=1, field="narration_te"
    )
    assert "రుణం" not in rate_float
    assert "ఫ్లోటింగ్ వడ్డీ రేటు" in rate_float

    rate_fixed = glossary.normalize_telugu_terminology(
        "ఫిక్స్డ్ రేట్ మారలేదు.", "Fixed rate stayed unchanged.", scene_number=2, field="narration_te"
    )
    assert "రుణం" not in rate_fixed
    assert "స్థిర వడ్డీ రేటు" in rate_fixed

    # Explicit floating-rate home loan normalizes cleanly.
    loan_float = glossary.normalize_telugu_terminology(
        "ఫ్లాటింగ్ రేటు గృహ రుణం ఎమ్ఐ మారుతుంది.",
        "Floating-rate home loan EMI changes.",
        scene_number=3,
    )
    assert "ఫ్లోటింగ్ వడ్డీ రేటు గృహ రుణం" in loan_float
    assert glossary.validate_telugu_glossary_compliance("Floating-rate home loan EMI changes.", loan_float) == (True, "ok")
    assert "ఈఎంఐ" in loan_float

    # Borrower <-> lender preserved in both directions without corruption.
    both_1 = glossary.normalize_telugu_terminology(
        "రుణదాత రుణగ్రహీతకు వివరాలు చెప్పాడు.", "The lender explained details to the borrower."
    )
    assert "రుణదాత" in both_1 and "రుణగ్రహీతకు" in both_1
    both_2 = glossary.normalize_telugu_terminology(
        "రుణగ్రహీత రుణదాతకు చెల్లించాడు.", "The borrower paid the lender."
    )
    assert "రుణగ్రహీత" in both_2 and "రుణదాతకు" in both_2

    # EMI / premium substring collision avoided & unrelated Telugu untouched.
    premium_only = glossary.normalize_telugu_terminology(
        "బీమా ప్రీమియం సమయానికి చెల్లించండి.", "Pay the insurance premium on time."
    )
    assert premium_only == "బీమా ప్రీమియం సమయానికి చెల్లించండి."

    # Normalization operations record scene_number + stage across adjustment passes cleanly.
    report_adj: dict = {}
    monkeypatch.setattr(
        script_analyzer.requests,
        "post",
        lambda *a, **kw: _mock_ollama_json({
            "scenes": [{
                "scene_number": 2,
                "narration_te": "ఆర్‌బిఐ నిర్ణయంతో ఎమ్ఐ భారం తగ్గింది. అందరికీ మేలు జరిగింది.",
                "headline_te": "రిపో రేటు తగ్గింపు",
            }]
        }),
    )
    script_analyzer.adjust_telugu_concise(
        [{
            "scene_number": 2,
            "source_text_en": "RBI decision reduced EMI burden.",
            "narration_en": "RBI decision reduced EMI burden. Everyone benefited clearly.",
            "narration_te": "ఆర్‌బీఐ నిర్ణయంతో ఈఎంఐ తగ్గింది. అందరికీ మేలు.",
            "telugu_approved": False,
        }],
        translation_report=report_adj,
    )
    assert report_adj["normalizations"]
    assert all(op.get("scene_number") == 2 for op in report_adj["normalizations"])
    assert any(op.get("stage") for op in report_adj["normalizations"])


def test_additional_a_approval_binding_detects_changed_english_source_hash():
    en_orig = "RBI held the repo rate steady today."
    en_changed = "RBI raised the repo rate by 50 basis points today."
    te_approved = "ఆర్‌బీఐ నేడు రెపో రేటును స్థిరంగా ఉంచింది."
    hl_approved = "రెపో రేటు స్థిరత్వం"
    orig_hash = script_analyzer.compute_source_text_hash(en_orig)

    # Matching hash -> approval authoritative.
    valid = script_analyzer.apply_approved_telugu(
        [{"scene_number": 1, "source_text_en": en_orig, "narration_en": en_orig}],
        approved_telugu={1: te_approved},
        approved_headlines_te={1: hl_approved},
        approved_source_hashes={1: orig_hash},
    )
    assert valid[0]["telugu_approved"] is True
    assert valid[0]["headline_te_approved"] is True
    assert valid[0]["approved_source_hash"] == orig_hash
    assert valid[0]["approval_stale"] is False

    # Changed English text -> stale hash triggers rejection/flagging!
    stale = script_analyzer.apply_approved_telugu(
        [{"scene_number": 1, "source_text_en": en_changed, "narration_en": en_changed}],
        approved_telugu={1: te_approved},
        approved_headlines_te={1: hl_approved},
        approved_source_hashes={1: orig_hash},
    )
    assert stale[0]["approval_stale"] is True
    assert stale[0]["telugu_approved"] is False
    assert stale[0]["telugu_status"] == "approval_stale"
    assert stale[0]["headline_te_approved"] is False
    assert stale[0]["headline_te_status"] == "approval_stale"


def test_additional_b_sentence_segmentation_contextual_cases():
    # etc., Dec., Jan., U.S., currency, decimal % stay unbroken mid-sentence.
    text = (
        "The U.S. Federal Reserve met in Dec. 2025 and Jan. 2026 to review bonds, swaps, etc. before acting. "
        "Borrowers saved Rs. 1,500 at 5.50% interest."
    )
    assert text_segmentation.split_sentences(text) == [
        "The U.S. Federal Reserve met in Dec. 2025 and Jan. 2026 to review bonds, swaps, etc. before acting.",
        "Borrowers saved Rs. 1,500 at 5.50% interest.",
    ]

    # Single-word and short valid sentences are NOT merged together.
    assert text_segmentation.split_sentences("Stop. Listen carefully. Wait! Done.") == [
        "Stop.",
        "Listen carefully.",
        "Wait!",
        "Done.",
    ]


@pytest.mark.parametrize("expected", [
    ["Bring pens, paper, etc.", "We leave soon."],
    ["We met in Dec.", "Jan. 12 is the next meeting."],
    ["A. K. Rao arrived.", "Dr. S. P. Rao stayed."],
    ["ధర రూ. 500 ఉంది.", "అతను చెల్లించాడు."],
    ['“Ready?”', '“Yes!”', 'They left.'],
    ['"Wait!" she said.', '"Why?"'],
])
def test_sentence_boundaries_in_context(expected):
    assert text_segmentation.split_sentences(" ".join(expected)) == expected


def test_dropped_final_sentence_without_numbers_or_glossary():
    english = "The rain stopped. The children went outside. They played together."
    partial = "భారీ వర్షం ఎట్టకేలకు ఆగింది. పిల్లలు ఇంటి నుంచి బయటకు వెళ్లారు."
    assert duration_planner.validate_telugu_scene_alignment(english, partial) == (
        False, "missing_sentences (2 vs 3 en sentences)"
    )
    assert duration_planner.validate_telugu_scene_alignment(
        english, partial + " వాళ్లు కలిసి ఆడుకున్నారు."
    ) == (True, "ok")


def test_additional_c_caption_metadata_distinguishes_actual_and_interpolated_cues():
    events = [
        {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_000_000, "text": "One"},
        {"type": "WordBoundary", "offset": 7_000_000, "duration": 3_000_000, "text": "helps"},
    ]
    timing = captions.normalize_scene_word_boundaries("One spark helps", 1.5, events, scene_number=1)
    assert timing.strategy == "partial_word_fallback"
    assert timing.reconstructed is True
    assert timing.actual_cue_count == 2
    assert timing.interpolated_cue_count == 1
    assert [c.is_interpolated for c in timing.cues] == [False, True, False]

    plan = captions.build_video_captions(
        [{"scene_number": 1, "narration_en": "One spark helps"}],
        [1.5],
        [events],
        "en",
    )
    assert plan.strategy == "partial_word_fallback"
    assert plan.reconstructed is True
    assert plan.actual_cue_count == 2
    assert plan.interpolated_cue_count == 1


@pytest.mark.parametrize("offset", [0, 1_000_000])
def test_duplicate_or_overlapping_offsets_mark_only_the_shifted_cue(offset):
    events = [
        {"text": "One", "offset": 0, "duration": 3_000_000},
        {"text": "two", "offset": offset, "duration": 2_000_000},
        {"text": "four", "offset": 8_000_000, "duration": 4_000_000},
    ]
    plan = captions.build_video_captions(
        [{"scene_number": 1, "narration_en": "One two three four"}], [1.0], [events], "en"
    )
    timing = plan.scene_timings[0]
    # Word two moves, three is synthesized, and four is clipped to the audio end.
    assert [cue.source for cue in plan.cues] == [
        "word_boundary", "adjusted_word_boundary", "proportional_fallback", "adjusted_word_boundary",
    ]
    assert plan.cues[1].start_sec == plan.cues[0].end_sec
    assert plan.cues[-1].end_sec == 1.0
    assert timing.valid_event_count == 3
    for summary in (timing, plan):
        assert summary.reconstructed and summary.strategy == "partial_word_fallback"
        assert (summary.actual_cue_count, summary.adjusted_cue_count, summary.interpolated_cue_count) == (1, 2, 1)


def test_stale_approval_survives_pipeline_normalization_and_keeps_machine_translation():
    en_orig = "RBI held the repo rate steady today."
    en_changed = "RBI raised the repo rate by 50 basis points today."
    old_approved_te = "ఆర్‌బీఐ నేడు రెపో రేటును స్థిరంగా ఉంచింది."
    old_approved_hl = "రెపో రేటు స్థిరత్వం"
    orig_hash = script_analyzer.compute_source_text_hash(en_orig)

    # 1. Create a scene with a stale approved English source hash.
    initial_scene = {
        "scene_number": 1,
        "source_text_en": en_changed,
        "narration_en": en_changed,
        "approved_narration_te": old_approved_te,
        "telugu_approved": True,
        "approved_headline_te": old_approved_hl,
        "headline_te_approved": True,
        "approved_source_hash": orig_hash,
    }

    # 2. Verify apply_approved_telugu() invalidates the old manual Telugu approval.
    invalidated = script_analyzer.apply_approved_telugu(
        [initial_scene],
        approved_telugu={1: old_approved_te},
        approved_headlines_te={1: old_approved_hl},
        approved_source_hashes={1: orig_hash},
    )
    assert invalidated[0]["approval_stale"] is True
    assert invalidated[0]["telugu_approved"] is False
    assert invalidated[0]["telugu_status"] == "approval_stale"
    assert invalidated[0]["approved_narration_te"] == ""
    assert invalidated[0]["narration_te"] == ""
    assert invalidated[0]["headline_te_approved"] is False
    assert invalidated[0]["headline_te_status"] == "approval_stale"

    # 3. Simulate the machine-generated Telugu translation.
    machine_te = "ఆర్‌బీఐ నేడు రెపో రేటును 50 బేసిస్ పాయింట్లు పెంచింది."
    machine_hl_te = "రెపో రేటు పెంపు"
    invalidated[0]["narration_te"] = machine_te
    invalidated[0]["telugu_status"] = "machine_draft"
    invalidated[0]["headline_te"] = machine_hl_te
    invalidated[0]["headline_te_status"] = "machine_draft"

    # 4. Pass the scene through _normalize_planned_scenes().
    request = GenerateRequest(
        script=en_changed,
        approved_telugu={1: old_approved_te},
        approved_headlines_te={1: old_approved_hl},
        approved_source_hashes={1: orig_hash},
    )
    normalized = main._normalize_planned_scenes(invalidated, request)

    # 5. Verify the machine-generated Telugu translation survives.
    assert normalized[0]["narration_te"] == machine_te
    assert normalized[0]["telugu_status"] == "machine_draft"
    assert normalized[0]["approved_narration_te"] == ""

    # 6. Verify approval_stale remains True and telugu_approved remains False.
    assert normalized[0]["approval_stale"] is True
    assert normalized[0]["telugu_approved"] is False
    assert normalized[0]["headline_te_approved"] is False
