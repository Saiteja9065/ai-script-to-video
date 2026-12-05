import asyncio
from pathlib import Path
import edge_tts
from backend.config import ENGLISH_VOICE, TELUGU_VOICE


async def _save_speech_with_boundaries(text: str, voice: str, output_path: Path) -> list[dict]:
    """Synthesize speech and capture WordBoundary events in a single Edge TTS stream."""
    communicate = edge_tts.Communicate(text=text, voice=voice, boundary="WordBoundary")
    boundaries: list[dict] = []
    audio_chunks: list[bytes] = []
    async for chunk in communicate.stream():
        chunk_type = chunk.get("type")
        if chunk_type == "audio":
            audio_chunks.append(chunk["data"])
        elif chunk_type == "WordBoundary":
            boundaries.append({
                "type": "WordBoundary",
                "offset": chunk.get("offset"),
                "duration": chunk.get("duration"),
                "text": chunk.get("text"),
            })
    output_path.write_bytes(b"".join(audio_chunks))
    return boundaries


def generate_voice_with_timings(text: str, language: str, output_path: Path) -> tuple[Path, list[dict]]:
    """Synthesize MP3 audio and return (output_path, raw_word_boundary_events) in one pass."""
    voice = ENGLISH_VOICE if language == "en" else TELUGU_VOICE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    boundaries = asyncio.run(_save_speech_with_boundaries(text, voice, output_path))
    return output_path, boundaries


def generate_voice(text: str, language: str, output_path: Path) -> Path:
    path, _ = generate_voice_with_timings(text, language, output_path)
    return path
