from contextvars import ContextVar
import math
import os
import re
import signal
import subprocess
from threading import Event
import time
from pathlib import Path
from uuid import uuid4
from backend.captions import VideoCaptionPlan, fit_headline_layout, write_bilingual_ass
from backend.config import (
    DEFAULT_MOTION,
    DEFAULT_TRANSITION,
    END_FADE_DURATION,
    FFMPEG_BINARY,
    FFPROBE_BINARY,
    RENDER_COMMAND_TIMEOUT_SECONDS,
    FONT_EN,
    FONT_TE,
    HEADLINE_MARGIN_X,
    HEADLINE_MAX_FONT_SIZE_EN,
    HEADLINE_MAX_FONT_SIZE_TE,
    HEADLINE_OUTLINE_PX,
    TRANSITION_DURATION,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)

SUPPORTED_MOTIONS = (
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "pan_up",
    "pan_down",
    "ken_burns",
)

SUPPORTED_TRANSITIONS = (
    "fade",
    "dissolve",
    "slideleft",
    "slideright",
    "wipeleft",
    "wiperight",
)

_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")


render_cancel_event: ContextVar[Event | None] = ContextVar("render_cancel_event", default=None)


def _stop_command(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        process.kill()


def _run(command: list[str]) -> str:
    cancel = render_cancel_event.get()
    if cancel is not None and cancel.is_set():
        raise RuntimeError("Render cancelled during worker shutdown")
    deadline = time.monotonic() + RENDER_COMMAND_TIMEOUT_SECONDS
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace", start_new_session=os.name != "nt",
    ) as process:
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise RuntimeError("Render cancelled during worker shutdown")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"{command[0]} timed out after {RENDER_COMMAND_TIMEOUT_SECONDS}s")
                wait_seconds = min(remaining, 0.25) if cancel is not None else remaining
                try:
                    stdout, stderr = process.communicate(timeout=wait_seconds)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                _stop_command(process)
                process.communicate()
        if process.returncode:
            raise RuntimeError(f"Command failed: {' '.join(command)}\n{stderr[-4000:]}")
        return stdout


def media_duration(path: Path) -> float:
    output = _run([FFPROBE_BINARY, "-v", "error", "-show_entries", "format=duration",
                   "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    return float(output.strip())


def resolve_motion(motion: str | None, scene_index: int = 1) -> str:
    """Resolve a scene motion label to one of the supported camera presets."""
    key = str(motion or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key == "slow_zoom":
        return "zoom_in"
    if key in SUPPORTED_MOTIONS:
        return key
    if DEFAULT_MOTION in SUPPORTED_MOTIONS and motion is None:
        return SUPPORTED_MOTIONS[(scene_index - 1) % len(SUPPORTED_MOTIONS)]
    return DEFAULT_MOTION if DEFAULT_MOTION in SUPPORTED_MOTIONS else "ken_burns"


def resolve_transition(transition: str | None) -> str:
    """Resolve a transition label to a supported FFmpeg xfade transition."""
    aliases = {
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
    key = str(transition or "").strip().lower().replace("-", "_").replace(" ", "_")
    return aliases.get(key, aliases.get(DEFAULT_TRANSITION, "fade"))


def build_motion_filter(motion: str, total_frames: int,
                        width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT,
                        fps: int = VIDEO_FPS) -> str:
    """Build a frame-accurate, 2x-supersampled zoompan filtergraph for a camera preset."""
    frames = max(1, int(total_frames))
    denom = max(1, frames - 1)
    # Cosine ease-in-out progress in [0, 1] across frames 0..denom.
    ease = f"(0.5*(1-cos(PI*min(on/{denom},1))))"
    preset = resolve_motion(motion)

    if preset == "zoom_in":
        z_expr = f"1.0+0.24*{ease}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif preset == "zoom_out":
        z_expr = f"1.24-0.24*{ease}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif preset == "pan_left":
        z_expr = "1.20"
        x_expr = f"(iw-iw/zoom)*(1-{ease})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif preset == "pan_right":
        z_expr = "1.20"
        x_expr = f"(iw-iw/zoom)*{ease}"
        y_expr = "ih/2-(ih/zoom/2)"
    elif preset == "pan_up":
        z_expr = "1.20"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(1-{ease})"
    elif preset == "pan_down":
        z_expr = "1.20"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*{ease}"
    else:  # ken_burns
        z_expr = f"1.06+0.22*{ease}"
        x_expr = f"(iw-iw/zoom)*(0.15+0.70*{ease})"
        y_expr = f"(ih-ih/zoom)*(0.20+0.55*{ease})"

    up_w, up_h = width * 2, height * 2
    return (
        f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={up_w}:{up_h},setsar=1,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={frames}:s={width}x{height}:fps={fps},"
        f"setsar=1,format=yuv420p"
    )


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    cleaned = str(text or "").replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")
    return cleaned.replace("\r\n", "\n").replace("\n", r"\N").strip()


def _escape_filter_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", r"\:").replace("'", r"\'")


def write_headline_ass(scenes: list[dict], audio_durations: list[float], ass_path: Path) -> bool:
    """Write an ASS subtitle file for per-language headlines; returns True if any events exist."""
    events: list[str] = []
    has_telugu = False
    cursor = 0.0
    for scene, dur in zip(scenes, audio_durations):
        if "_render_headline" in scene:
            headline = str(scene.get("_render_headline") or "").strip()
        else:
            headline = str(scene.get("headline") or "").strip()
        lang = str(scene.get("_render_language") or "").strip().lower()
        if headline:
            is_te = lang == "te" or bool(_TELUGU_RE.search(headline))
            has_telugu = has_telugu or is_te
            default_size = HEADLINE_MAX_FONT_SIZE_TE if is_te else HEADLINE_MAX_FONT_SIZE_EN
            fitted = fit_headline_layout(headline, is_telugu=is_te, max_font=default_size)
            if fitted is not None:
                fitted_text, fitted_size = fitted
                style = "HeadlineTE" if is_te else "HeadlineEN"
                start_s = cursor
                end_s = cursor + max(0.2, dur)
                fs_override = f"\\fs{fitted_size}" if fitted_size < default_size else ""
                events.append(
                    f"Dialogue: 0,{_format_ass_time(start_s)},{_format_ass_time(end_s)},{style},,0,0,0,,"
                    f"{{\\fad(220,220){fs_override}}}{fitted_text}"
                )
        cursor += dur

    if not events:
        return False

    content = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {VIDEO_WIDTH}\n"
        f"PlayResY: {VIDEO_HEIGHT}\n"
        "WrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: HeadlineEN,{FONT_EN},{HEADLINE_MAX_FONT_SIZE_EN},&H00FFFFFF,&H000000FF,&H00000000,&H99080F1E,-1,0,0,0,100,100,0,0,3,{HEADLINE_OUTLINE_PX},0,2,{HEADLINE_MARGIN_X},{HEADLINE_MARGIN_X},240,1\n"
        f"Style: HeadlineTE,{FONT_TE},{HEADLINE_MAX_FONT_SIZE_TE},&H00FFFFFF,&H000000FF,&H00000000,&H99080F1E,-1,0,0,0,100,100,0,0,3,{HEADLINE_OUTLINE_PX},0,2,{HEADLINE_MARGIN_X},{HEADLINE_MARGIN_X},240,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events)
        + "\n"
    )
    ass_path.write_text(content, encoding="utf-8-sig")
    return True


def render_video(
    scenes: list[dict],
    audio_paths: list[Path],
    image_paths: list[Path],
    output_path: Path,
    *,
    caption_plan: VideoCaptionPlan | None = None,
    ass_output_path: Path | None = None,
) -> float:
    if not scenes or not (len(scenes) == len(audio_paths) == len(image_paths)):
        raise ValueError("Scenes, audio and images must have matching non-zero lengths")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work = output_path.parent / f"{output_path.stem}_segments"
    work.mkdir(parents=True, exist_ok=True)

    audio_durations = [max(0.1, media_duration(audio)) for audio in audio_paths]
    total_audio_duration = sum(audio_durations)

    # Keep transition overlap strictly shorter than the shortest audio clip so no clip collapses.
    min_audio = min(audio_durations)
    trans_dur = min(TRANSITION_DURATION, max(0.1, min_audio * 0.4)) if len(scenes) > 1 else 0.0
    trans_frames = max(1, round(trans_dur * VIDEO_FPS)) if len(scenes) > 1 else 0

    segment_paths: list[Path] = []
    base_frame_counts: list[int] = []
    target_total_frames = max(len(scenes), math.ceil(total_audio_duration * VIDEO_FPS))
    for index, (scene, image, audio_dur) in enumerate(zip(scenes, image_paths, audio_durations), start=1):
        is_last = index == len(scenes)
        # Keep total video frames >= total audio duration without drifting across scenes.
        if is_last:
            base_frames = max(1, target_total_frames - sum(base_frame_counts))
        else:
            base_frames = max(1, round(audio_dur * VIDEO_FPS))
        base_frame_counts.append(base_frames)
        # Non-final segments get +trans_frames visual tail so xfade overlaps tails without touching speech.
        seg_frames = base_frames + (0 if is_last else trans_frames)
        motion = resolve_motion(scene.get("motion"), index)
        vf = build_motion_filter(motion, seg_frames, VIDEO_WIDTH, VIDEO_HEIGHT, VIDEO_FPS)

        segment = work / f"scene_{index:02d}.mp4"
        _run([
            FFMPEG_BINARY, "-y", "-i", str(image),
            "-vf", vf, "-frames:v", str(seg_frames), "-r", str(VIDEO_FPS),
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            str(segment),
        ])
        segment_paths.append(segment)

    ass_path = ass_output_path if ass_output_path is not None else (work / f"{output_path.stem}_headlines.ass")
    if caption_plan is not None:
        has_ass = write_bilingual_ass(scenes, audio_durations, ass_path, caption_plan=caption_plan)
    else:
        has_ass = write_headline_ass(scenes, audio_durations, ass_path)

    final_video_duration = sum(base_frame_counts) / VIDEO_FPS
    fade_d = min(END_FADE_DURATION, final_video_duration * 0.35)
    fade_out_start = max(0.0, final_video_duration - fade_d)

    inputs: list[str] = []
    for seg in segment_paths:
        inputs.extend(["-i", str(seg)])
    for audio in audio_paths:
        inputs.extend(["-i", str(audio)])

    filter_parts: list[str] = []
    n = len(segment_paths)
    if n == 1:
        v_label = "[0:v]"
    else:
        current = "[0:v]"
        cumulative_frames = 0
        exact_trans_dur = trans_frames / VIDEO_FPS
        for i in range(n - 1):
            cumulative_frames += base_frame_counts[i]
            offset_sec = cumulative_frames / VIDEO_FPS
            transition_name = resolve_transition(scenes[i].get("transition"))
            out_label = f"[vx{i}]"
            filter_parts.append(
                f"{current}[{i + 1}:v]xfade=transition={transition_name}:"
                f"duration={exact_trans_dur:.6f}:offset={offset_sec:.6f}{out_label}"
            )
            current = out_label
        v_label = current

    post_filters = [
        f"fade=t=in:st=0:d={fade_d:.3f}",
        f"fade=t=out:st={fade_out_start:.3f}:d={fade_d:.3f}",
    ]
    if has_ass:
        post_filters.append(f"ass=filename='{_escape_filter_path(ass_path)}'")
    post_filters.append("format=yuv420p")
    filter_parts.append(f"{v_label}{','.join(post_filters)}[vout]")

    # Concatenate spoken audio strictly sequentially (never crossfade or truncate narration).
    audio_inputs = "".join(f"[{n + i}:a]" for i in range(n))
    filter_parts.append(f"{audio_inputs}concat=n={n}:v=0:a=1[aout]")

    temp_output = output_path.with_name(f"{output_path.stem}.{uuid4().hex}.part{output_path.suffix}")
    try:
        _run([
            FFMPEG_BINARY, "-y", *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]", "-map", "[aout]",
            "-r", str(VIDEO_FPS),
            "-c:v", "libx264", "-preset", "medium", "-crf", "21",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(temp_output),
        ])
        if not temp_output.is_file() or temp_output.stat().st_size <= 0:
            raise RuntimeError(f"Rendered video file is missing or empty: {temp_output}")
        duration = media_duration(temp_output)
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Rendered video has invalid duration ({duration}): {temp_output}")
        os.replace(str(temp_output), str(output_path))
        return duration
    finally:
        temp_output.unlink(missing_ok=True)
