from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", PROJECT_ROOT / "storage")).resolve()
JOBS_DIR = STORAGE_DIR / "jobs"
ASSETS_DIR = STORAGE_DIR / "assets"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
OLLAMA_CONCURRENCY = max(1, int(os.getenv("OLLAMA_CONCURRENCY", "1")))
os.environ.setdefault("OLLAMA_NUM_PARALLEL", str(OLLAMA_CONCURRENCY))
JOB_QUEUE_MAXSIZE = max(1, int(os.getenv("JOB_QUEUE_MAXSIZE", "8")))
TELUGU_TRANSLATION_BATCH_SIZE = max(1, int(os.getenv("TELUGU_TRANSLATION_BATCH_SIZE", "1")))

ENGLISH_VOICE = os.getenv("ENGLISH_VOICE", "en-IN-NeerjaNeural")
TELUGU_VOICE = os.getenv("TELUGU_VOICE", "te-IN-ShrutiNeural")
FFMPEG_BINARY = os.getenv("FFMPEG_BINARY", "ffmpeg")
RENDER_COMMAND_TIMEOUT_SECONDS = max(1, int(os.getenv("RENDER_COMMAND_TIMEOUT_SECONDS", "1800")))
FFPROBE_BINARY = os.getenv("FFPROBE_BINARY", "ffprobe")

VIDEO_WIDTH = int(os.getenv("VIDEO_WIDTH", "1080"))
VIDEO_HEIGHT = int(os.getenv("VIDEO_HEIGHT", "1920"))
VIDEO_FPS = int(os.getenv("VIDEO_FPS", "30"))

TARGET_DURATION_OPTIONS = (30, 45, 60, 90)
DEFAULT_DURATION_MODE = os.getenv("DEFAULT_DURATION_MODE", "preserve_script")
DURATION_TOLERANCE_RATIO = float(os.getenv("DURATION_TOLERANCE_RATIO", "0.10"))
MAX_EXPANSION_PASSES = int(os.getenv("MAX_EXPANSION_PASSES", "1"))
MAX_TELUGU_ADJUSTMENT_PASSES = int(os.getenv("MAX_TELUGU_ADJUSTMENT_PASSES", "1"))

DEFAULT_MOTION = os.getenv("DEFAULT_MOTION", "ken_burns")
DEFAULT_TRANSITION = os.getenv("DEFAULT_TRANSITION", "fade")
TRANSITION_DURATION = float(os.getenv("TRANSITION_DURATION", "0.35"))
END_FADE_DURATION = float(os.getenv("END_FADE_DURATION", "0.35"))

FONT_EN = os.getenv("FONT_EN", "Segoe UI")
FONT_TE = os.getenv("FONT_TE", "Nirmala UI")
FONT_EN_FILE = os.getenv("FONT_EN_FILE", "C:/Windows/Fonts/segoeui.ttf")
FONT_TE_FILE = os.getenv("FONT_TE_FILE", "C:/Windows/Fonts/Nirmala.ttc")
FONT_EN_BOLD_FILE = os.getenv("FONT_EN_BOLD_FILE", "C:/Windows/Fonts/segoeuib.ttf")

HEADLINE_MARGIN_X = int(os.getenv("HEADLINE_MARGIN_X", "90"))
HEADLINE_OUTLINE_PX = int(os.getenv("HEADLINE_OUTLINE_PX", "22"))
HEADLINE_MAX_WIDTH_PX = int(os.getenv("HEADLINE_MAX_WIDTH_PX", "840"))
HEADLINE_MAX_LINES = int(os.getenv("HEADLINE_MAX_LINES", "2"))
HEADLINE_MIN_FONT_SIZE = int(os.getenv("HEADLINE_MIN_FONT_SIZE", "36"))
HEADLINE_MAX_FONT_SIZE_EN = int(os.getenv("HEADLINE_MAX_FONT_SIZE_EN", "62"))
HEADLINE_MAX_FONT_SIZE_TE = int(os.getenv("HEADLINE_MAX_FONT_SIZE_TE", "60"))

for directory in (STORAGE_DIR, JOBS_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)
