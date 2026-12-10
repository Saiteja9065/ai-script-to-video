import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from backend import main, renderer, script_analyzer, visuals
from backend.config import VIDEO_FPS, VIDEO_HEIGHT, VIDEO_WIDTH
from backend.models import GenerateRequest


def _write_tone_wav(path: Path, duration_seconds: float, freq_hz: float = 440.0, sample_rate: int = 16000):
    n_samples = int(round(duration_seconds * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(8000 * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def _decode_video_frames(mp4_path: Path, width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    frame_size = width * height * 3
    count = len(raw) // frame_size
    return np.frombuffer(raw[: count * frame_size], dtype=np.uint8).reshape(count, height, width, 3)


# --- Unit & Mocked Tests ---


def test_motion_presets_generate_distinct_supersampled_zoompan_filters():
    filters = {
        preset: renderer.build_motion_filter(preset, total_frames=90)
        for preset in renderer.SUPPORTED_MOTIONS
    }
    assert len(set(filters.values())) == len(renderer.SUPPORTED_MOTIONS)
    for preset, vf in filters.items():
        assert f"scale={VIDEO_WIDTH * 2}:{VIDEO_HEIGHT * 2}" in vf
        assert "d=90:" in vf
        assert f"s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS}" in vf
        assert "on/89" in vf


def test_transition_aliases_and_motion_normalization():
    assert renderer.resolve_transition("slide_left") == "slideleft"
    assert renderer.resolve_transition("slide_right") == "slideright"
    assert renderer.resolve_transition("wipe") == "wipeleft"
    assert renderer.resolve_transition("dissolve") == "dissolve"
    assert renderer.resolve_transition("unknown") == "fade"

    assert script_analyzer.normalize_motion("slow_zoom", 1) != "slow_zoom"
    assert script_analyzer.normalize_motion("ken_burns", 1) == "ken_burns"
    assert script_analyzer.normalize_motion("pan_up", 2) == "pan_up"


def test_visual_generator_produces_text_free_supersampled_artwork(tmp_path):
    scene_en = {"scene_number": 1, "visual_prompt": "Sunrise over calm hills", "headline": "English Title"}
    scene_te = {"scene_number": 1, "visual_prompt": "Sunrise over calm hills", "headline": "తెలుగు శీర్షిక"}
    p1 = visuals.generate_visual(scene_en, tmp_path / "a.jpg")
    p2 = visuals.generate_visual(scene_te, tmp_path / "b.jpg")
    with Image.open(p1) as img1, Image.open(p2) as img2:
        assert img1.size == (visuals.ASSET_WIDTH, visuals.ASSET_HEIGHT)
        assert img1.size[0] / img1.size[1] == pytest.approx(9 / 16, rel=1e-3)
        # Visual asset must be independent of headline text.
        assert np.array_equal(np.asarray(img1), np.asarray(img2))


def test_write_headline_ass_routes_telugu_and_english_styles(tmp_path):
    ass_en = tmp_path / "en.ass"
    ass_te = tmp_path / "te.ass"
    scenes_en = [{"_render_headline": "Kindness Matters", "_render_language": "en"}]
    scenes_te = [{"_render_headline": "దయగల హృదయం", "_render_language": "te"}]

    assert renderer.write_headline_ass(scenes_en, [3.0], ass_en) is True
    assert renderer.write_headline_ass(scenes_te, [3.0], ass_te) is True
    assert renderer.write_headline_ass([{}], [3.0], tmp_path / "empty.ass") is False

    assert "HeadlineEN,,0,0,0,,{\\fad(220,220)}Kindness Matters" in ass_en.read_text(encoding="utf-8-sig")
    te_text = ass_te.read_text(encoding="utf-8-sig")
    assert "Nirmala UI" in te_text
    assert "HeadlineTE,,0,0,0,,{\\fad(220,220)}దయగల హృదయం" in te_text


def test_derive_telugu_headline_and_shared_asset_reuse(monkeypatch, tmp_path):
    assert main._derive_telugu_headline(
        {"headline": "English", "headline_te": "చిన్న చర్యలు", "narration_te": "ఇది ఒక కథ"}, 1
    ) == "చిన్న చర్యలు"
    derived = main._derive_telugu_headline(
        {"headline": "English", "narration_te": "ఒక చిన్న ఆలోచన గ్రామాన్ని మార్చగలదు."}, 1
    )
    assert "ఒక చిన్న" in derived

    main._jobs["reuse-test"] = {"job_id": "reuse-test", "status": "queued", "outputs": {}, "warnings": []}
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(main, "analyze_script", lambda script, max_scenes: [{
        "scene_number": 1,
        "narration_en": "A small spark.",
        "narration_te": "ఒక చిన్న వెలుగు.",
        "visual_prompt": "Warm lantern in mist",
        "headline": "Small Spark",
        "headline_te": "చిన్న వెలుగు",
        "motion": "ken_burns",
        "transition": "slideleft",
    }])
    visual_calls = []
    render_calls = []

    def fake_visual(scene, path):
        visual_calls.append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"img")
        return path

    def fake_voice(text, language, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mp3")
        return path

    def fake_render(scenes, audio, images, output):
        render_calls.append((scenes, images, output))
        return 5.0

    monkeypatch.setattr(main, "generate_visual", fake_visual)
    monkeypatch.setattr(main, "generate_voice", fake_voice)
    monkeypatch.setattr(main, "render_video", fake_render)

    main._process_job("reuse-test", GenerateRequest(script="A sufficiently long story script."))
    assert len(visual_calls) == 1
    assert len(render_calls) == 2
    assert render_calls[0][1] == render_calls[1][1]  # Exact same shared visual assets
    assert render_calls[0][0][0]["_render_headline"] == "Small Spark"
    assert render_calls[1][0][0]["_render_headline"] == "చిన్న వెలుగు"


def test_renderer_mocked_command_preserves_sequential_audio_and_xfade(monkeypatch, tmp_path):
    a1, a2 = tmp_path / "a1.mp3", tmp_path / "a2.mp3"
    i1, i2 = tmp_path / "i1.jpg", tmp_path / "i2.jpg"
    out = tmp_path / "out.mp4"
    for p in (a1, a2, i1, i2):
        p.touch()

    commands = []

    def fake_run(cmd):
        commands.append(cmd)
        target = Path(cmd[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"mp4")
        return ""

    monkeypatch.setattr(renderer, "_run", fake_run)
    monkeypatch.setattr(
        renderer,
        "media_duration",
        lambda path: 3.0 if path == a1 else (4.0 if path == a2 else 7.0),
    )

    scenes = [
        {"motion": "zoom_in", "transition": "slideleft", "_render_headline": "One", "_render_language": "en"},
        {"motion": "pan_right", "transition": "fade", "_render_headline": "Two", "_render_language": "en"},
    ]
    dur = renderer.render_video(scenes, [a1, a2], [i1, i2], out)
    assert dur == 7.0
    assert len(commands) == 3  # 2 segment encodes + 1 final composite
    final_cmd = commands[-1]
    final_target = Path(final_cmd[-1])
    assert final_target.parent == out.parent
    assert final_target.name.startswith(f"{out.stem}.")
    assert final_target.name.endswith(".part.mp4")
    assert out.is_file()
    assert not list(out.parent.glob("*.part.mp4"))
    filter_complex = final_cmd[final_cmd.index("-filter_complex") + 1]
    assert "xfade=transition=slideleft" in filter_complex
    assert "concat=n=2:v=0:a=1[aout]" in filter_complex
    assert "acrossfade" not in filter_complex
    assert "-shortest" not in final_cmd


# --- Real FFmpeg Rendering Tests ---


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg not installed")
@pytest.mark.parametrize("preset", renderer.SUPPORTED_MOTIONS)
def test_real_ffmpeg_all_motion_presets_move_visibly(tmp_path, preset):
    img = visuals.generate_visual(
        {"scene_number": 1, "visual_prompt": f"Motion test {preset}"},
        tmp_path / f"{preset}.jpg",
    )
    seg = tmp_path / f"{preset}.mp4"
    total_frames = 30
    vf = renderer.build_motion_filter(preset, total_frames=total_frames)
    renderer._run([
        "ffmpeg", "-y", "-i", str(img),
        "-vf", vf, "-frames:v", str(total_frames), "-r", str(VIDEO_FPS),
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
        str(seg),
    ])

    frames = _decode_video_frames(seg)
    assert len(frames) == total_frames
    start_f, mid_f, end_f = frames[0].astype(np.int16), frames[15].astype(np.int16), frames[-1].astype(np.int16)
    diff_start_mid = float(np.abs(mid_f - start_f).mean())
    diff_mid_end = float(np.abs(end_f - mid_f).mean())
    diff_start_end = float(np.abs(end_f - start_f).mean())

    assert diff_start_mid > 1.5, f"{preset} start->mid static: {diff_start_mid}"
    assert diff_mid_end > 1.5, f"{preset} mid->end static: {diff_mid_end}"
    assert diff_start_end > 3.0, f"{preset} start->end static: {diff_start_end}"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg not installed")
def test_real_ffmpeg_multiscene_transitions_telugu_text_and_audio_duration(tmp_path):
    img1 = visuals.generate_visual({"scene_number": 1, "visual_prompt": "Dawn mountains"}, tmp_path / "s1.jpg")
    img2 = visuals.generate_visual({"scene_number": 2, "visual_prompt": "Night lanterns"}, tmp_path / "s2.jpg")
    a1 = tmp_path / "a1.wav"
    a2 = tmp_path / "a2.wav"
    _write_tone_wav(a1, 2.20, 440.0)
    _write_tone_wav(a2, 2.40, 554.37)
    expected_total = renderer.media_duration(a1) + renderer.media_duration(a2)

    en_out = tmp_path / "english.mp4"
    te_out = tmp_path / "telugu.mp4"

    en_scenes = [
        {"motion": "zoom_in", "transition": "slideleft", "_render_headline": "Morning Hope", "_render_language": "en"},
        {"motion": "pan_right", "transition": "fade", "_render_headline": "Kind Actions", "_render_language": "en"},
    ]
    te_scenes = [
        {"motion": "zoom_out", "transition": "wipeleft", "_render_headline": "దయగల హృదయం", "_render_language": "te"},
        {"motion": "ken_burns", "transition": "dissolve", "_render_headline": "చిన్న చర్యలు", "_render_language": "te"},
    ]

    en_dur = renderer.render_video(en_scenes, [a1, a2], [img1, img2], en_out)
    te_dur = renderer.render_video(te_scenes, [a1, a2], [img1, img2], te_out)

    for mp4, actual_dur in ((en_out, en_dur), (te_out, te_dur)):
        assert mp4.exists()
        assert abs(actual_dur - expected_total) < 0.12
        meta = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries",
                "stream=codec_type,codec_name,width,height,r_frame_rate,duration",
                "-of", "default=noprint_wrappers=1", str(mp4),
            ],
            text=True,
        )
        assert "width=1080" in meta
        assert "height=1920" in meta
        assert "r_frame_rate=30/1" in meta
        assert "codec_name=h264" in meta
        assert "codec_name=aac" in meta

    # Verify the Telugu headline overlay rendered visible pixels into the lower-third band.
    te_mid_frame = tmp_path / "te_mid.png"
    renderer._run([
        "ffmpeg", "-y", "-ss", "1.1", "-i", str(te_out), "-vframes", "1", str(te_mid_frame)
    ])
    with Image.open(te_mid_frame) as im:
        arr = np.asarray(im)
        # Headline style sits around MarginV=240 on 1920px height -> y roughly 1550..1720.
        band = arr[1520:1740, 120:960]
        bright_pixels = int((band.mean(axis=2) > 210).sum())
        assert bright_pixels > 400, "Expected rendered Telugu headline glyphs in lower-third band"
