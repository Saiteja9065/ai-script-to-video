from pathlib import Path
import hashlib
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from backend.config import FONT_EN_FILE, FONT_TE_FILE, VIDEO_WIDTH, VIDEO_HEIGHT

# Render shared visuals at 1.5x vertical resolution so camera pan/zoom stays crisp.
ASSET_WIDTH = int(VIDEO_WIDTH * 1.5)
ASSET_HEIGHT = int(VIDEO_HEIGHT * 1.5)

PALETTES = [
    ((22, 42, 86), (92, 62, 134), (240, 148, 96)),     # Twilight amber
    ((14, 58, 74), (36, 114, 128), (144, 212, 198)),   # Coastal teal
    ((48, 28, 72), (126, 58, 116), (252, 178, 122)),   # Sunset plum
    ((24, 52, 44), (58, 108, 78), (218, 206, 138)),    # Forest dawn
    ((20, 30, 58), (56, 86, 146), (176, 206, 250)),    # Starlit indigo
    ((64, 34, 32), (146, 74, 56), (246, 196, 124)),    # Terracotta glow
]


def _font(size: int, telugu: bool = False):
    candidates = (
        [FONT_TE_FILE, "C:/Windows/Fonts/Nirmala.ttc", FONT_EN_FILE, "C:/Windows/Fonts/segoeui.ttf"]
        if telugu
        else [FONT_EN_FILE, "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _sky_gradient(width: int, height: int, top: tuple, mid: tuple, horizon: tuple) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_arr = np.array(top, dtype=np.float32)
    mid_arr = np.array(mid, dtype=np.float32)
    hor_arr = np.array(horizon, dtype=np.float32)
    upper = np.clip(t / 0.58, 0.0, 1.0)
    lower = np.clip((t - 0.58) / 0.42, 0.0, 1.0)
    sky = np.where(
        t < 0.58,
        top_arr * (1.0 - upper) + mid_arr * upper,
        mid_arr * (1.0 - lower) + hor_arr * lower,
    )
    frame = np.broadcast_to(sky, (height, width, 3)).astype(np.uint8)
    return Image.fromarray(frame, mode="RGB")


def _ridge_polygon(rng: random.Random, width: int, base_y: int, amp: int, steps: int, height: int) -> list[tuple[int, int]]:
    points = [(0, height)]
    phase = rng.uniform(0, math.tau)
    freq1 = rng.uniform(1.2, 2.4)
    freq2 = rng.uniform(2.8, 4.8)
    for i in range(steps + 1):
        u = i / steps
        x = int(u * width)
        wave = math.sin(u * math.pi * freq1 + phase) * 0.65 + math.cos(u * math.pi * freq2 + phase * 0.7) * 0.35
        jitter = rng.uniform(-0.18, 0.18) * amp
        y = int(base_y - wave * amp + jitter)
        points.append((x, y))
    points.append((width, height))
    return points


def generate_visual(scene: dict, output_path: Path) -> Path:
    """Create deterministic, text-free layered scene artwork for shared EN/TE reuse."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seed_src = f"{scene.get('scene_number', 1)}:{scene.get('visual_prompt', '')}"
    seed = int(hashlib.sha256(seed_src.encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)
    top, mid, accent = PALETTES[seed % len(PALETTES)]

    width, height = ASSET_WIDTH, ASSET_HEIGHT
    base = _sky_gradient(width, height, top, mid, accent).convert("RGBA")

    # Soft radial light glow & celestial orb positioned off-center for clear parallax/pan.
    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow_layer)
    orb_x = int(width * rng.uniform(0.28, 0.72))
    orb_y = int(height * rng.uniform(0.22, 0.42))
    orb_r = int(width * rng.uniform(0.11, 0.16))
    for mult, alpha in ((3.4, 24), (2.4, 42), (1.6, 75)):
        r = int(orb_r * mult)
        gdraw.ellipse((orb_x - r, orb_y - r, orb_x + r, orb_y + r), fill=(*accent, alpha))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=45))
    base = Image.alpha_composite(base, glow_layer)

    detail = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(detail)

    # Diagonal light rays behind the celestial orb.
    for _ in range(3):
        rx = rng.randint(int(width * 0.15), int(width * 0.85))
        rw = rng.randint(90, 200)
        poly = [(orb_x, orb_y), (rx - rw, height), (rx + rw, height)]
        draw.polygon(poly, fill=(*accent, 22))

    # Atmospheric stars / bokeh motes so pan and zoom motion read clearly across the frame.
    for _ in range(42):
        sx = rng.randint(40, width - 40)
        sy = rng.randint(40, int(height * 0.56))
        sr = rng.randint(3, 12)
        alpha = rng.randint(55, 165)
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(255, 255, 255, alpha))

    draw.ellipse((orb_x - orb_r, orb_y - orb_r, orb_x + orb_r, orb_y + orb_r), fill=(255, 248, 232, 215))

    # Three depth-layered terrain ridges from far to near.
    far_color = tuple(max(12, int(c * 0.55)) for c in mid) + (220,)
    mid_color = tuple(max(8, int(c * 0.38)) for c in top) + (242,)
    near_color = (10, 14, 26, 255)
    draw.polygon(_ridge_polygon(rng, width, int(height * 0.60), int(height * 0.055), 14, height), fill=far_color)
    draw.polygon(_ridge_polygon(rng, width, int(height * 0.70), int(height * 0.070), 12, height), fill=mid_color)
    draw.polygon(_ridge_polygon(rng, width, int(height * 0.81), int(height * 0.060), 10, height), fill=near_color)

    # Stylized foreground focal silhouettes (trees/pillars/arcs) for clear spatial reference.
    for _ in range(rng.randint(3, 6)):
        px = rng.randint(int(width * 0.08), int(width * 0.92))
        py = rng.randint(int(height * 0.73), int(height * 0.84))
        trunk_h = rng.randint(int(height * 0.07), int(height * 0.14))
        crown_r = rng.randint(int(width * 0.045), int(width * 0.09))
        draw.rectangle((px - 8, py - trunk_h, px + 8, py + 90), fill=(12, 16, 28, 255))
        draw.ellipse((px - crown_r, py - trunk_h - crown_r, px + crown_r, py - trunk_h + crown_r // 2),
                     fill=(18, 24, 42, 245), outline=(*accent, 85), width=3)

    final_img = Image.alpha_composite(base, detail).convert("RGB")
    final_img.save(output_path, quality=92)
    return output_path
