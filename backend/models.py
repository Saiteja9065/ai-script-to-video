from typing import Literal, Optional
from pydantic import BaseModel, Field

DurationMode = Literal["preserve_script", "expand_to_target"]


class GenerateRequest(BaseModel):
    script: str = Field(min_length=10, description="Narration or story script")
    title: str = Field(default="AI Generated Video", max_length=120)
    generate_english: bool = True
    generate_telugu: bool = True
    use_ai_images: bool = False  # Reserved for a future image-provider adapter
    max_scenes: int = Field(default=6, ge=1, le=12)
    target_duration_seconds: Optional[int] = Field(default=60, ge=15, le=180)
    duration_mode: DurationMode = Field(
        default="preserve_script",
        description="preserve_script keeps exact original sentences; expand_to_target adds meaningful elaboration",
    )
    aspect_ratio: str = "9:16"
    transition: Optional[str] = None
    motion: Optional[str] = None
    approved_telugu: Optional[dict[int, str] | list[str]] = Field(
        default=None,
        description="Optional manually approved Telugu narration keyed by 1-based scene number or ordered list.",
    )
    approved_headlines_te: Optional[dict[int, str] | list[str]] = Field(
        default=None,
        description="Optional manually approved Telugu scene headlines keyed by 1-based scene number or ordered list.",
    )
    approved_source_hashes: Optional[dict[int, str] | list[str]] = Field(
        default=None,
        description="Optional English source-text hashes binding approved Telugu narration/headlines to exact source text.",
    )

class JobStatus(BaseModel):
    job_id: str
    status: str
    message: str
    outputs: dict[str, str] = {}
    error: Optional[str] = None
