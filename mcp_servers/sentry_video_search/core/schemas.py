"""Native retrieval result schema."""
from dataclasses import dataclass, asdict, field
from typing import Any

@dataclass
class VideoSearchResult:
    requirement: str
    video_path: str
    run_dir: str
    mode: str
    match_score: float
    timings: dict[str, float]
    source_file: str | None = None
    source_segment: dict[str, float] | None = None
    scene_ref: dict[str, Any] | None = None
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    catalog_summary: dict[str, Any] | None = None
    retrieval_meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data.get("alternatives"):
            data.pop("alternatives", None)
        if data.get("catalog_summary") is None:
            data.pop("catalog_summary", None)
        if data.get("retrieval_meta") is None:
            data.pop("retrieval_meta", None)
        return data
