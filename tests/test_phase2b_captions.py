import json
import math
import re
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from backend import captions, main, renderer, visuals, voice
from backend.models import GenerateRequest


def _write_tone_wav(path: Path, duration_seconds: float, freq_hz: float = 440.0, sample_rate: int = 16000):
    n_samples = int(round(duration_seconds * sample_rate))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(7000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def test_word_boundary_tick_conversion_and_single_pass_tts_capture(monkeypatch, tmp_path):
    # Verify 100ns tick conversion and single-pass stream capture of audio + WordBoundary events.
    stream_calls = 0

    class FakeCommunicate:
        def __init__(self, text, voice, boundary=None):
            nonlocal stream_calls
            stream_calls += 1
            assert boundary == "WordBoundary"

        async def stream(self):
            yield {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_000_000, "text": "Kind"}
            yield {"type": "audio", "data": b"ID3-audio-bytes"}
            yield {"type": "WordBoundary", "offset": 3_250_000, "duration": 4_500_000, "text": "acts"}
            yield {"type": "SentenceBoundary", "offset": 1_000_000, "duration": 6_750_000, "text": "Kind acts."}

    monkeypatch.setattr(voice.edge_tts, "Communicate", FakeCommunicate)
    out_mp3 = tmp_path / "english_01.mp3"
    saved_path, events = voice.generate_voice_with_timings("Kind acts.", "en", out_mp3)

    assert stream_calls == 1
    assert saved_path == out_mp3
    assert out_mp3.read_bytes() == b"ID3-audio-bytes"
    assert len(events) == 2

    scene_res = captions.normalize_scene_word_boundaries("Kind acts.", 1.2, events, scene_number=1)
    assert scene_res.strategy == "word_boundary"
    assert scene_res.cues[0].text == "Kind"
    assert scene_res.cues[0].start_sec == pytest.approx(0.10, abs=1e-4)
    assert scene_res.cues[0].end_sec == pytest.approx(0.30, abs=1e-4)
    assert scene_res.cues[1].text == "acts."
    assert scene_res.cues[1].start_sec == pytest.approx(0.325, abs=1e-4)
    assert scene_res.cues[1].end_sec == pytest.approx(0.775, abs=1e-4)


def test_global_timestamp_offsets_across_multiple_scenes():
    scenes = [
        {"scene_number": 1, "narration_en": "One spark helps.", "narration_te": "ఒక చిన్న ఆలోచన."},
        {"scene_number": 2, "narration_en": "Neighbours unite fast.", "narration_te": "అందరూ త్వరగా కలుస్తారు."},
    ]
    durations = [2.5, 3.0]
    raw_boundaries = [
        [
            {"type": "WordBoundary", "offset": 1_000_000, "duration": 3_000_000, "text": "One"},
            {"type": "WordBoundary", "offset": 4_500_000, "duration": 5_000_000, "text": "spark"},
            {"type": "WordBoundary", "offset": 10_000_000, "duration": 6_000_000, "text": "helps"},
        ],
        [
            {"type": "WordBoundary", "offset": 1_000_000, "duration": 6_000_000, "text": "Neighbours"},
            {"type": "WordBoundary", "offset": 8_000_000, "duration": 5_000_000, "text": "unite"},
            {"type": "WordBoundary", "offset": 14_000_000, "duration": 6_000_000, "text": "fast"},
        ],
    ]
    plan = captions.build_video_captions(scenes, durations, raw_boundaries, "en")
    assert plan.strategy == "word_boundary"
    assert len(plan.cues) == 6
    # Scene 2 cues must be shifted by scene 1's actual audio duration (2.5s).
    scene2_cues = [c for c in plan.cues if c.scene_number == 2]
    assert scene2_cues[0].start_sec == pytest.approx(2.60, abs=1e-4)
    assert scene2_cues[1].start_sec == pytest.approx(3.30, abs=1e-4)
    assert scene2_cues[-1].end_sec <= sum(durations)


def test_missing_partial_invalid_and_non_monotonic_events():
    # 1) Missing events -> honest sentence_fallback (never claims word_boundary).
    missing = captions.normalize_scene_word_boundaries(
        "First sentence ends cleanly. Second sentence continues warmly.",
        4.0,
        [],
        scene_number=1,
    )
    assert missing.strategy == "sentence_fallback"
    assert all(c.source == "sentence_fallback" for c in missing.cues)
    assert missing.cues[0].start_sec == pytest.approx(0.0, abs=1e-3)
    assert missing.cues[-1].end_sec == pytest.approx(4.0, abs=1e-3)

    # 2) Partial events (<70% of words) -> partial_word_fallback preserving valid head + fallback tail.
    partial_events = [
        {"type": "WordBoundary", "offset": 1_000_000, "duration": 3_000_000, "text": "First"},
        {"type": "WordBoundary", "offset": 4_500_000, "duration": 4_000_000, "text": "sentence"},
    ]
    partial = captions.normalize_scene_word_boundaries(
        "First sentence ends cleanly. Second sentence continues warmly.",
        5.0,
        partial_events,
        scene_number=1,
    )
    assert partial.strategy == "partial_word_fallback"
    assert partial.cues[0].source == "word_boundary"
    assert any(c.source in ("sentence_fallback", "proportional_fallback") for c in partial.cues)
    assert partial.cues[-1].end_sec == pytest.approx(5.0, abs=1e-3)

    # 3) Invalid + non-monotonic timestamps -> invalid dropped, valid repaired strictly monotonic.
    messy_events = [
        {"type": "WordBoundary", "offset": -500, "duration": 2_000_000, "text": "bad_neg"},
        {"type": "WordBoundary", "offset": 1_000_000, "duration": 0, "text": "bad_zero"},
        {"type": "WordBoundary", "offset": "not_a_num", "duration": 1_000_000, "text": "bad_str"},
        {"type": "WordBoundary", "offset": 999_000_000, "duration": 1_000_000, "text": "too_late"},
        {"type": "WordBoundary", "offset": 10_000_000, "duration": 4_000_000, "text": "world"},
        {"type": "WordBoundary", "offset": 2_000_000, "duration": 3_000_000, "text": "Hello"},
    ]
    repaired = captions.normalize_scene_word_boundaries("Hello world", 2.0, messy_events, scene_number=1)
    assert repaired.strategy == "word_boundary"
    assert [c.text for c in repaired.cues] == ["Hello", "world"]
    assert repaired.cues[0].end_sec <= repaired.cues[1].start_sec
    assert repaired.cues[-1].end_sec <= 2.0


def test_karaoke_duration_rounding_and_gap_handling_prevents_drift():
    # Words with non-integer centisecond durations + a 200ms mid-phrase pause between "acts" and "heal".
    cues = [
        captions.WordCue("Small", 0.104, 0.317, "word_boundary", 1),
        captions.WordCue("acts", 0.324, 0.588, "word_boundary", 1),
        captions.WordCue("heal", 0.788, 1.096, "word_boundary", 1),
        captions.WordCue("homes.", 1.103, 1.547, "word_boundary", 1),
    ]
    phrase = captions.CaptionPhrase(scene_number=1, start_sec=0.104, end_sec=1.60, cues=cues)
    karaoke = captions.format_karaoke_phrase(phrase)

    # Sum of all \k and \kf centisecond tags MUST exactly match phrase length in centiseconds (no drift!).
    expected_total_cs = round(1.60 * 100) - round(0.104 * 100)
    tags = [int(m) for m in re.findall(r"\\kf?(\d+)", karaoke)]
    assert sum(tags) == expected_total_cs
    assert r"\k20}" in karaoke  # 200ms inter-word pause absorbed explicitly as silent wait tag!


def test_telugu_and_english_ass_generation_preserves_telugu_shaping(tmp_path):
    scenes_en = [{"scene_number": 1, "narration_en": "Small kind acts.", "_render_headline": "Kind Acts", "_render_language": "en"}]
    scenes_te = [{"scene_number": 1, "narration_te": "ఒక చిన్న దయగల పని.", "_render_headline": "దయ చర్య", "_render_language": "te"}]

    plan_en = captions.build_video_captions(
        scenes_en,
        [2.0],
        [[
            {"type": "WordBoundary", "offset": 1_000_000, "duration": 3_000_000, "text": "Small"},
            {"type": "WordBoundary", "offset": 4_200_000, "duration": 4_000_000, "text": "kind"},
            {"type": "WordBoundary", "offset": 8_500_000, "duration": 5_000_000, "text": "acts"},
        ]],
        "en",
    )
    plan_te = captions.build_video_captions(
        scenes_te,
        [2.4],
        [[
            {"type": "WordBoundary", "offset": 1_000_000, "duration": 2_625_000, "text": "ఒక"},
            {"type": "WordBoundary", "offset": 3_750_000, "duration": 3_375_000, "text": "చిన్న"},
            {"type": "WordBoundary", "offset": 7_250_000, "duration": 4_500_000, "text": "దయగల"},
            {"type": "WordBoundary", "offset": 11_900_000, "duration": 4_000_000, "text": "పని"},
        ]],
        "te",
    )

    en_ass = tmp_path / "english.ass"
    te_ass = tmp_path / "telugu.ass"
    assert captions.write_bilingual_ass(scenes_en, [2.0], en_ass, caption_plan=plan_en) is True
    assert captions.write_bilingual_ass(scenes_te, [2.4], te_ass, caption_plan=plan_te) is True

    en_txt = en_ass.read_text(encoding="utf-8-sig")
    te_txt = te_ass.read_text(encoding="utf-8-sig")
    assert "Style: CaptionEN,Segoe UI" in en_txt
    assert "Dialogue: 1," in en_txt
    assert r"{\kf" in en_txt

    assert "Style: CaptionTE,Nirmala UI" in te_txt
    assert "Dialogue: 1," in te_txt
    # Whole Telugu words remain unbroken inside {\kf...} so HarfBuzz shaping is never split.
    assert "దయగల" in te_txt
    assert "చిన్న" in te_txt


def test_bilingual_job_deduplicates_tts_and_reports_honest_caption_strategies(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    # Force legacy patched-style path vs native _ORIGINAL_GENERATE_VOICE: test real single-pass hook!
    monkeypatch.setattr(
        main,
        "analyze_script",
        lambda *a, **kw: [
            {
                "scene_number": 1,
                "source_text_en": "Kindness starts at home.",
                "expansion_en": "",
                "narration_en": "Kindness starts at home.",
                "narration_te": "దయ ఇంటి వద్ద మొదలవుతుంది.",
                "visual_prompt": "Morning light at home",
                "headline": "Home Kindness",
                "headline_te": "ఇంటి దయ",
                "motion": "ken_burns",
                "transition": "fade",
            },
            {
                "scene_number": 2,
                "source_text_en": "Neighbours share warm smiles.",
                "expansion_en": "",
                "narration_en": "Neighbours share warm smiles.",
                "narration_te": "పొరుగువారు చిరునవ్వులు పంచుకుంటారు.",
                "visual_prompt": "Warm street greeting",
                "headline": "Warm Smiles",
                "headline_te": "చిరునవ్వులు",
                "motion": "zoom_in",
                "transition": "fade",
            },
        ],
    )
    monkeypatch.setattr(
        main,
        "generate_visual",
        lambda s, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"img"), p)[2],
    )

    synth_calls = []

    def fake_voice_with_timings(text, lang, p):
        synth_calls.append((lang, p.name))
        _write_tone_wav(p, 2.2)
        if lang == "en":
            return p, [
                {"type": "WordBoundary", "offset": 1_000_000 + idx * 4_500_000, "duration": 3_500_000, "text": w}
                for idx, w in enumerate(text.split())
            ]
        # Simulate missing Telugu boundaries -> MUST honestly report sentence/proportional fallback!
        return p, []

    monkeypatch.setattr(main, "generate_voice_with_timings", fake_voice_with_timings)
    monkeypatch.setattr(
        main,
        "render_video",
        lambda scenes, audio, images, out, **kw: (
            out.parent.mkdir(parents=True, exist_ok=True),
            out.write_bytes(b"mp4"),
            sum(main.media_duration(a) for a in audio),
        )[2],
    )

    job_id = "bilingual-captions-job"
    main._jobs[job_id] = {"job_id": job_id, "status": "queued", "message": "queued", "outputs": {}, "warnings": [], "error": None}
    main._process_job(
        job_id,
        GenerateRequest(script="Kindness starts at home. Neighbours share warm smiles.", max_scenes=4),
    )

    job = main._jobs[job_id]
    assert job["status"] == "completed"
    # Strictly one TTS pass per scene per language (2 EN + 2 TE = 4 calls total).
    assert len(synth_calls) == 4
    assert job["outputs"]["english"]["caption_strategy"] == "word_boundary"
    assert job["outputs"]["telugu"]["caption_strategy"] == "proportional_fallback"
    assert (tmp_path / "jobs" / job_id / "english.ass").is_file()
    assert (tmp_path / "jobs" / job_id / "telugu.ass").is_file()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg not installed")
def test_real_ffmpeg_renders_bilingual_karaoke_captions_above_headlines(tmp_path):
    img1 = visuals.generate_visual({"scene_number": 1, "visual_prompt": "Dawn mountains"}, tmp_path / "s1.jpg")
    img2 = visuals.generate_visual({"scene_number": 2, "visual_prompt": "Warm lanterns"}, tmp_path / "s2.jpg")
    a1 = tmp_path / "a1.wav"
    a2 = tmp_path / "a2.wav"
    _write_tone_wav(a1, 2.0, 440.0)
    _write_tone_wav(a2, 2.0, 523.25)

    te_scenes = [
        {
            "scene_number": 1,
            "narration_te": "ఒక చిన్న దయ",
            "motion": "zoom_in",
            "transition": "fade",
            "_render_headline": "దయగల హృదయం",
            "_render_language": "te",
        },
        {
            "scene_number": 2,
            "narration_te": "పెద్ద మార్పు తెస్తుంది",
            "motion": "pan_right",
            "transition": "fade",
            "_render_headline": "చిన్న చర్యలు",
            "_render_language": "te",
        },
    ]
    te_plan = captions.build_video_captions(
        te_scenes,
        [2.0, 2.0],
        [
            [
                {"type": "WordBoundary", "offset": 1_000_000, "duration": 4_000_000, "text": "ఒక"},
                {"type": "WordBoundary", "offset": 5_500_000, "duration": 5_000_000, "text": "చిన్న"},
                {"type": "WordBoundary", "offset": 11_000_000, "duration": 6_000_000, "text": "దయ"},
            ],
            [
                {"type": "WordBoundary", "offset": 1_000_000, "duration": 5_000_000, "text": "పెద్ద"},
                {"type": "WordBoundary", "offset": 6_500_000, "duration": 5_000_000, "text": "మార్పు"},
                {"type": "WordBoundary", "offset": 12_000_000, "duration": 6_000_000, "text": "తెస్తుంది"},
            ],
        ],
        "te",
    )
    te_mp4 = tmp_path / "telugu_captioned.mp4"
    te_ass = tmp_path / "telugu.ass"
    dur = renderer.render_video(
        te_scenes,
        [a1, a2],
        [img1, img2],
        te_mp4,
        caption_plan=te_plan,
        ass_output_path=te_ass,
    )
    assert te_mp4.is_file()
    assert te_ass.is_file()
    assert abs(dur - 4.0) < 0.15

    # Inspect frame at t=0.8s (middle of scene 1 active karaoke word):
    # - Headline band y=1520..1740 has headline glyphs.
    # - Caption band y=1260..1500 has bright karaoke caption glyphs.
    frame_png = tmp_path / "frame.png"
    renderer._run(["ffmpeg", "-y", "-ss", "0.8", "-i", str(te_mp4), "-vframes", "1", str(frame_png)])
    with Image.open(frame_png) as im:
        arr = np.asarray(im)
        headline_band = arr[1520:1740, 120:960]
        caption_band = arr[1260:1500, 80:1000]
        assert int((headline_band.mean(axis=2) > 200).sum()) > 300
        assert int((caption_band.mean(axis=2) > 190).sum()) > 300
