from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
import os
import shutil

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - python-dotenv is optional in some envs
    load_dotenv = None

from app.utils.paths import PROJECT_ROOT, to_project_relative_path


if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


TEMP_ROOT = (PROJECT_ROOT / "data" / "temp").resolve()
PROTECTED_ROOTS = [
    PROJECT_ROOT / "data" / "uploads",
    PROJECT_ROOT / "data" / "review",
    PROJECT_ROOT / "data" / "outputs",
    PROJECT_ROOT / "data" / "db",
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "configs",
]
ALLOWLISTED_TEMP_SUBDIRS = {"crops", "debug", "cache", "inference"}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


class TempCleanupService:
    """
    Remove only inference temporary files under backend/data/temp.

    Review samples, uploads, DB files, models, configs, and output
    visualizations are intentionally outside this service's delete surface.
    """

    def __init__(self):
        self.enabled = _env_bool("TEMP_CLEANUP_ENABLED", True)
        self.cleanup_on_job_finish = _env_bool("TEMP_CLEANUP_ON_JOB_FINISH", True)
        self.default_max_age_hours = _env_int("TEMP_CLEANUP_MAX_AGE_HOURS", 24)
        self.default_dry_run = _env_bool("TEMP_CLEANUP_DRY_RUN", False)

    def cleanup_job_temp_files(self, job_id: str) -> dict[str, Any]:
        result = self._empty_result(job_id=job_id)

        if not self.enabled:
            result["skipped"].append({
                "path": "data/temp",
                "reason": "TEMP_CLEANUP_ENABLED=false",
            })
            return result

        if not self.cleanup_on_job_finish:
            result["skipped"].append({
                "path": "data/temp",
                "reason": "TEMP_CLEANUP_ON_JOB_FINISH=false",
            })
            return result

        candidates = [
            TEMP_ROOT / "crops" / job_id,
            TEMP_ROOT / "debug" / job_id,
            TEMP_ROOT / "cache" / job_id,
            TEMP_ROOT / "inference" / job_id,
            TEMP_ROOT / job_id,
        ]

        for candidate in candidates:
            remove_result = self.safe_remove_dir(candidate)
            self._merge_remove_result(result, remove_result)

        return result

    def cleanup_old_temp_files(
        self,
        max_age_hours: int | None = None,
        *,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        max_age = self.default_max_age_hours if max_age_hours is None else max_age_hours
        use_dry_run = self.default_dry_run if dry_run is None else dry_run
        result = self._empty_result(max_age_hours=max_age, dry_run=use_dry_run)

        if not self.enabled:
            result["skipped"].append({
                "path": "data/temp",
                "reason": "TEMP_CLEANUP_ENABLED=false",
            })
            return result

        threshold = datetime.now() - timedelta(hours=max(0, max_age))
        for candidate in self._iter_cleanup_candidates(threshold):
            result["candidates"].append(self._safe_relative(candidate))
            if use_dry_run:
                continue
            remove_result = self.safe_remove_dir(candidate)
            self._merge_remove_result(result, remove_result)

        return result

    def cleanup_orphan_temp_dirs(
        self,
        active_job_ids: set[str] | None = None,
        max_age_hours: int | None = None,
        *,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        active_ids = active_job_ids or set()
        max_age = self.default_max_age_hours if max_age_hours is None else max_age_hours
        use_dry_run = self.default_dry_run if dry_run is None else dry_run
        threshold = datetime.now() - timedelta(hours=max(0, max_age))
        result = self._empty_result(max_age_hours=max_age, dry_run=use_dry_run)

        if not self.enabled:
            result["skipped"].append({
                "path": "data/temp",
                "reason": "TEMP_CLEANUP_ENABLED=false",
            })
            return result

        for candidate in self._iter_cleanup_candidates(threshold):
            if candidate.name in active_ids:
                result["skipped"].append({
                    "path": self._safe_relative(candidate),
                    "reason": "active_job_id",
                })
                continue
            result["candidates"].append(self._safe_relative(candidate))
            if use_dry_run:
                continue
            remove_result = self.safe_remove_dir(candidate)
            self._merge_remove_result(result, remove_result)

        return result

    def safe_remove_dir(self, path: Path) -> dict[str, Any]:
        result = {"deleted_dirs": [], "deleted_files": [], "skipped": [], "errors": []}
        try:
            resolved = path.resolve()

            if not path.exists():
                result["skipped"].append({
                    "path": self._safe_relative(path),
                    "reason": "path_not_found",
                })
                return result

            if not path.is_dir():
                result["skipped"].append({
                    "path": self._safe_relative(path),
                    "reason": "not_directory",
                })
                return result

            if not self.is_safe_temp_path(resolved):
                result["skipped"].append({
                    "path": self._safe_relative(path),
                    "reason": "unsafe_temp_path",
                })
                return result

            shutil.rmtree(resolved)
            result["deleted_dirs"].append(self._safe_relative(resolved))
        except Exception as exc:
            result["errors"].append({
                "path": self._safe_relative(path),
                "error": str(exc) or type(exc).__name__,
            })

        return result

    def safe_remove_file(self, path: Path) -> dict[str, Any]:
        result = {"deleted_dirs": [], "deleted_files": [], "skipped": [], "errors": []}
        try:
            resolved = path.resolve()

            if not path.exists():
                result["skipped"].append({
                    "path": self._safe_relative(path),
                    "reason": "path_not_found",
                })
                return result

            if not path.is_file():
                result["skipped"].append({
                    "path": self._safe_relative(path),
                    "reason": "not_file",
                })
                return result

            if not self.is_safe_temp_path(resolved):
                result["skipped"].append({
                    "path": self._safe_relative(path),
                    "reason": "unsafe_temp_path",
                })
                return result

            resolved.unlink()
            result["deleted_files"].append(self._safe_relative(resolved))
        except Exception as exc:
            result["errors"].append({
                "path": self._safe_relative(path),
                "error": str(exc) or type(exc).__name__,
            })

        return result

    def is_safe_temp_path(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
            temp_root = TEMP_ROOT.resolve()
            project_root = PROJECT_ROOT.resolve()

            if not resolved.is_relative_to(temp_root):
                return False
            if resolved == temp_root:
                return False
            if resolved in {project_root, PROJECT_ROOT.parent.resolve(), project_root / "data"}:
                return False
            if any(
                resolved == protected.resolve()
                or resolved.is_relative_to(protected.resolve())
                for protected in PROTECTED_ROOTS
            ):
                return False

            relative_parts = resolved.relative_to(temp_root).parts
            if not relative_parts:
                return False

            first_part = relative_parts[0]
            if first_part in ALLOWLISTED_TEMP_SUBDIRS:
                return len(relative_parts) >= 2

            return len(relative_parts) == 1
        except Exception:
            return False

    def _iter_cleanup_candidates(self, threshold: datetime):
        if not TEMP_ROOT.exists() or not TEMP_ROOT.is_dir():
            return

        for child in TEMP_ROOT.iterdir():
            if not child.is_dir():
                continue

            if child.name in ALLOWLISTED_TEMP_SUBDIRS:
                for job_dir in child.iterdir():
                    if job_dir.is_dir() and self._is_older_than(job_dir, threshold):
                        yield job_dir
                continue

            if self._is_older_than(child, threshold):
                yield child

    def _is_older_than(self, path: Path, threshold: datetime) -> bool:
        try:
            return datetime.fromtimestamp(path.stat().st_mtime) <= threshold
        except OSError:
            return False

    def _empty_result(self, **extra: Any) -> dict[str, Any]:
        result = {
            "deleted_dirs": [],
            "deleted_files": [],
            "skipped": [],
            "errors": [],
            "candidates": [],
        }
        result.update(extra)
        return result

    def _merge_remove_result(self, result: dict[str, Any], remove_result: dict[str, Any]):
        result["deleted_dirs"].extend(remove_result.get("deleted_dirs", []))
        result["deleted_files"].extend(remove_result.get("deleted_files", []))
        result["skipped"].extend(remove_result.get("skipped", []))
        result["errors"].extend(remove_result.get("errors", []))

    def _safe_relative(self, path: Path) -> str:
        return to_project_relative_path(path)
