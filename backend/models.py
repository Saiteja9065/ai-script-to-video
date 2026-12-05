from typing import Optional
from pydantic import BaseModel, Field

class GenerateRequest(BaseModel):
    script: str = Field(min_length=10, description="Narration or story script")
    title: str = Field(default="AI Generated Video", max_length=120)
    generate_english: bool = True
    generate_telugu: bool = True
    use_ai_images: bool = False  # Reserved for a future image-provider adapter
    max_scenes: int = Field(default=6, ge=1, le=12)
    target_duration_seconds: Optional[int] = Field(default=60, ge=15, le=180)
    aspect_ratio: str = "9:16"
    transition: Optional[str] = None
    motion: Optional[str] = None

class JobStatus(BaseModel):
    job_id: str
    status: str
    message: str
    outputs: dict[str, str] = {}
    error: Optional[str] = None
