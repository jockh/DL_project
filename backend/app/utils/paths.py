from pathlib import Path
from typing import Any


# backend/app/utils/paths.py
# parents[0] = utils
# parents[1] = app
# parents[2] = backend
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(path: str | Path) -> Path:
    """
    Convert a project-relative path to an absolute path.

    Example:
    data/uploads/a.jpg
    -> backend/data/uploads/a.jpg
    """
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def to_project_relative_path(path: str | Path) -> str:
    """
    Convert an absolute project path back to a project-relative path.

    Example:
    C:/.../backend/data/uploads/a.jpg
    -> data/uploads/a.jpg
    """
    path = Path(path)

    try:
        relative_path = path.resolve().relative_to(PROJECT_ROOT.resolve())
        return relative_path.as_posix()
    except ValueError:
        return path.as_posix()


def safe_project_file_path(
    path: str | Path,
    *,
    allowed_suffixes: set[str],
    description: str,
    must_exist: bool = True,
) -> Path:
    """
    Safely resolve a project file path.

    This function prevents:
    - path traversal such as ../../../secret.txt
    - unexpected file extensions
    - missing files
    - directory paths being used as files

    Example:
    safe_project_file_path(
        "food101_faiss/food.index",
        allowed_suffixes={".index"},
        description="FAISS index",
    )
    """

    resolved = resolve_project_path(path).resolve()
    project_root = PROJECT_ROOT.resolve()

    try:
        resolved.relative_to(project_root)
    except ValueError:
        raise ValueError(
            f"{description} path is outside project root: {resolved}"
        )

    if resolved.suffix.lower() not in allowed_suffixes:
        raise ValueError(
            f"{description} has invalid file extension: {resolved.suffix}. "
            f"Allowed suffixes: {sorted(allowed_suffixes)}"
        )

    if must_exist and not resolved.exists():
        raise FileNotFoundError(
            f"{description} not found: {resolved}"
        )

    if must_exist and not resolved.is_file():
        raise FileNotFoundError(
            f"{description} is not a file: {resolved}"
        )

    return resolved


def safe_project_dir_path(
    path: str | Path,
    *,
    description: str,
    create: bool = False,
) -> Path:
    """
    Safely resolve a project directory path.

    Example:
    safe_project_dir_path(
        "data/temp/crops",
        description="Temporary crop directory",
        create=True,
    )
    """

    resolved = resolve_project_path(path).resolve()
    project_root = PROJECT_ROOT.resolve()

    try:
        resolved.relative_to(project_root)
    except ValueError:
        raise ValueError(
            f"{description} path is outside project root: {resolved}"
        )

    if create:
        resolved.mkdir(parents=True, exist_ok=True)

    if not resolved.exists():
        raise FileNotFoundError(
            f"{description} not found: {resolved}"
        )

    if not resolved.is_dir():
        raise NotADirectoryError(
            f"{description} is not a directory: {resolved}"
        )

    return resolved


def normalize_paths_for_response(data: Any) -> Any:
    """
    Recursively convert project absolute paths in API response to relative paths.

    It converts fields like:
    - image_path
    - crop_path
    - model_path
    - index_path
    - metadata_path
    - threshold_path
    - crop_dir
    """

    if isinstance(data, dict):
        normalized = {}

        for key, value in data.items():
            if isinstance(value, (str, Path)) and key.endswith(("_path", "_dir")):
                normalized[key] = to_project_relative_path(value)
            else:
                normalized[key] = normalize_paths_for_response(value)

        return normalized

    if isinstance(data, list):
        return [normalize_paths_for_response(item) for item in data]

    return data