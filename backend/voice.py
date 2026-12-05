import asyncio
from pathlib import Path
import edge_tts
from backend.config import ENGLISH_VOICE, TELUGU_VOICE

async def _save_speech(text: str, voice: str, output_path: Path):
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_path))

def generate_voice(text: str, language: str, output_path: Path) -> Path:
    voice = ENGLISH_VOICE if language == "en" else TELUGU_VOICE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(_save_speech(text, voice, output_path))
    return output_path
