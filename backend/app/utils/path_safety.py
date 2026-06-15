from pathlib import Path
import re
import uuid


SAFE_PATH_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_path_segment(value: str, *, fallback_prefix: str = "job") -> str:
    """Return a single filesystem-safe path segment."""

    cleaned = SAFE_PATH_SEGMENT_RE.sub("_", str(value or "")).strip("._-")
    if not cleaned:
        cleaned = f"{fallback_prefix}_{uuid.uuid4().hex}"
    return cleaned[:128]


def safe_child_dir(base_dir: Path, segment: str) -> Path:
    """Resolve a child directory and ensure it remains inside base_dir."""

    base = Path(base_dir).resolve()
    child = (base / safe_path_segment(segment)).resolve()
    if base != child and base not in child.parents:
        raise ValueError("Unsafe child path")
    return child
