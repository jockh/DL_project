from pathlib import Path
from typing import Any
from datetime import datetime
import json

from app.utils.paths import (
    resolve_project_path,
    to_project_relative_path,
    safe_project_dir_path,
)


class ReviewService:
    """
    ReviewService

    Responsibility:
    - List unknown / controversial review samples.
    - Read one review sample metadata.
    - Update manual label for review sample.
    """

    def __init__(
        self,
        base_review_dir: str = "data/review",
    ):
        self.base_review_dir = safe_project_dir_path(
            base_review_dir,
            description="Review directory",
            create=True,
        )

        self.unknown_dir = safe_project_dir_path(
            self.base_review_dir / "unknown",
            description="Unknown review directory",
            create=True,
        )

        self.controversial_dir = safe_project_dir_path(
            self.base_review_dir / "controversial",
            description="Controversial review directory",
            create=True,
        )

    def list_samples(
        self,
        *,
        status: str | None = None,
        decision_status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """
        List review samples.

        status:
            pending / labeled / ignored

        decision_status:
            unknown / controversial
        """

        samples: list[dict[str, Any]] = []

        target_dirs = []

        if decision_status in {None, "unknown"}:
            target_dirs.append(("unknown", self.unknown_dir))

        if decision_status in {None, "controversial"}:
            target_dirs.append(("controversial", self.controversial_dir))

        for folder_status, folder_path in target_dirs:
            if not folder_path.exists():
                continue

            for metadata_path in folder_path.glob("*/*.json"):
                try:
                    sample = self._load_metadata(metadata_path)
                except Exception:
                    continue

                sample["sample_id"] = self._build_sample_id(metadata_path)
                sample["decision_group"] = folder_status
                sample["metadata_path"] = to_project_relative_path(metadata_path)

                if status is not None and sample.get("review_status") != status:
                    continue

                samples.append(sample)

        samples.sort(
            key=lambda x: x.get("updated_at") or x.get("created_at") or "",
            reverse=True,
        )

        return samples[:limit]

    def get_sample(
        self,
        sample_id: str,
    ) -> dict[str, Any] | None:
        """
        Get one review sample by sample_id.

        sample_id format:
            unknown:{job_id}:{crop_id}
            controversial:{job_id}:{crop_id}
        """

        metadata_path = self._metadata_path_from_sample_id(sample_id)

        if metadata_path is None or not metadata_path.exists():
            return None

        sample = self._load_metadata(metadata_path)
        sample["sample_id"] = sample_id
        sample["metadata_path"] = to_project_relative_path(metadata_path)

        return sample

    def update_sample_label(
        self,
        *,
        sample_id: str,
        manual_label: str,
        review_status: str = "labeled",
        note: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Update manual label for a review sample.
        """

        metadata_path = self._metadata_path_from_sample_id(sample_id)

        if metadata_path is None or not metadata_path.exists():
            return None

        sample = self._load_metadata(metadata_path)

        sample["manual_label"] = manual_label
        sample["review_status"] = review_status
        sample["review_note"] = note
        sample["updated_at"] = datetime.now().isoformat()

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(sample, f, indent=2, ensure_ascii=False)

        sample["sample_id"] = sample_id
        sample["metadata_path"] = to_project_relative_path(metadata_path)

        return sample

    def _load_metadata(
        self,
        metadata_path: Path,
    ) -> dict[str, Any]:
        with open(metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        data.setdefault("review_status", "pending")
        data.setdefault("manual_label", None)

        return data

    def _build_sample_id(
        self,
        metadata_path: Path,
    ) -> str:
        """
        Convert metadata path to sample_id.

        Example:
        data/review/unknown/job_xxx/crop_001.json
        -> unknown:job_xxx:crop_001
        """

        relative = metadata_path.resolve().relative_to(self.base_review_dir.resolve())

        decision_group = relative.parts[0]
        job_id = relative.parts[1]
        crop_id = metadata_path.stem

        return f"{decision_group}:{job_id}:{crop_id}"

    def _metadata_path_from_sample_id(
        self,
        sample_id: str,
    ) -> Path | None:
        """
        Convert sample_id to metadata path.

        Expected:
            unknown:{job_id}:{crop_id}
            controversial:{job_id}:{crop_id}
        """

        parts = sample_id.split(":")

        if len(parts) != 3:
            return None

        decision_group, job_id, crop_id = parts

        if decision_group == "unknown":
            base_dir = self.unknown_dir
        elif decision_group == "controversial":
            base_dir = self.controversial_dir
        else:
            return None

        metadata_path = base_dir / job_id / f"{crop_id}.json"

        try:
            metadata_path.resolve().relative_to(self.base_review_dir.resolve())
        except ValueError:
            return None

        return metadata_path