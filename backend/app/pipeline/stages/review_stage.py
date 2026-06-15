from pathlib import Path
from time import perf_counter
from typing import Any
import shutil
import json

from app.utils.paths import (
    resolve_project_path,
    to_project_relative_path,
    safe_project_dir_path,
)


class ReviewStage:
    """
    ReviewStage

    Responsibility:
    - Save valuable review samples for future model improvement.
    - Only save crops with:
      1. decision_status == "unknown"
      2. decision_status == "controversial"

    Why:
    - unknown samples may be out-of-distribution or not in Food101.
    - controversial samples are confusing classes.
    - These samples can be manually labeled later.
    """

    def __init__(
        self,
        base_review_dir: str = "data/review",
        save_unknown: bool = True,
        save_controversial: bool = True,
        save_metadata: bool = True,
    ):
        self.stage_name = "review"
        self.base_review_dir = safe_project_dir_path(
            base_review_dir,
            description="Review sample directory",
            create=True,
        )

        self.save_unknown = save_unknown
        self.save_controversial = save_controversial
        self.save_metadata = save_metadata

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

    def run(
        self,
        *,
        job_id: str,
        detections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Save unknown / controversial crop images for review.

        Input:
            detections:
                pipeline final detections.
                Each detection should include:
                - crop.crop_path
                - decision.decision_status
                - classification.clip_prediction
                - classification.top_k

        Output:
            review summary and saved sample list.
        """

        start_time = perf_counter()

        saved_samples: list[dict[str, Any]] = []
        skipped_samples: list[dict[str, Any]] = []
        self._mark_total_inclusion(detections)

        for detection in detections:
            detection_index = detection.get("detection_index")
            crop = detection.get("crop", {}) or {}
            classification = detection.get("classification", {}) or {}
            decision = detection.get("decision", {}) or {}

            decision_status = decision.get("decision_status")
            crop_path = crop.get("crop_path")

            if decision_status not in {"unknown", "controversial"}:
                skipped_samples.append({
                    "detection_index": detection_index,
                    "reason": "not_review_target",
                    "decision_status": decision_status,
                })
                continue

            if decision_status == "unknown" and not self.save_unknown:
                skipped_samples.append({
                    "detection_index": detection_index,
                    "reason": "unknown_review_disabled",
                    "decision_status": decision_status,
                })
                continue

            if decision_status == "controversial" and not self.save_controversial:
                skipped_samples.append({
                    "detection_index": detection_index,
                    "reason": "controversial_review_disabled",
                    "decision_status": decision_status,
                })
                continue

            if not crop_path:
                skipped_samples.append({
                    "detection_index": detection_index,
                    "reason": "missing_crop_path",
                    "decision_status": decision_status,
                })
                continue

            source_crop_path = resolve_project_path(crop_path)

            if not source_crop_path.exists():
                skipped_samples.append({
                    "detection_index": detection_index,
                    "reason": "crop_file_not_found",
                    "crop_path": crop_path,
                    "decision_status": decision_status,
                })
                continue

            if decision_status == "unknown":
                target_job_dir = self.unknown_dir / job_id
            else:
                target_job_dir = self.controversial_dir / job_id

            target_job_dir.mkdir(parents=True, exist_ok=True)

            crop_id = crop.get("crop_id") or f"crop_{detection_index:03d}"
            target_crop_name = f"{crop_id}.jpg"
            target_crop_path = target_job_dir / target_crop_name

            shutil.copy2(source_crop_path, target_crop_path)

            metadata = self._build_metadata(
                job_id=job_id,
                detection=detection,
                source_crop_path=source_crop_path,
                target_crop_path=target_crop_path,
            )

            metadata_path = None

            if self.save_metadata:
                metadata_path = target_job_dir / f"{crop_id}.json"

                with open(metadata_path, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, indent=2, ensure_ascii=False)

            saved_samples.append({
                "detection_index": detection_index,
                "decision_status": decision_status,
                "crop_id": crop_id,
                "source_crop_path": to_project_relative_path(source_crop_path),
                "review_crop_path": to_project_relative_path(target_crop_path),
                "metadata_path": (
                    to_project_relative_path(metadata_path)
                    if metadata_path
                    else None
                ),
                "clip_prediction": classification.get("clip_prediction")
                    or classification.get("weighted_vote_pred")
                    or classification.get("best_match"),
                "confidence": classification.get("confidence"),
            })

        latency_ms = round((perf_counter() - start_time) * 1000, 2)

        return {
            "stage": self.stage_name,
            "status": "success",
            "latency_ms": latency_ms,
            "base_review_dir": to_project_relative_path(self.base_review_dir),
            "num_saved_samples": len(saved_samples),
            "num_skipped_samples": len(skipped_samples),
            "saved_samples": saved_samples,
            "skipped_samples": skipped_samples,
        }

    def _mark_total_inclusion(self, detections: list[dict[str, Any]]) -> None:
        """
        Add conservative nutrition total flags without changing review behavior.

        Large uncertain boxes that mostly contain multiple smaller classified
        boxes are likely whole-meal containers, so they should not be counted
        again in nutrition totals.
        """

        for detection in detections:
            detection.setdefault("include_in_total", True)
            detection.setdefault("exclusion_reason", None)

        if len(detections) <= 1:
            return

        for detection in detections:
            decision = detection.get("decision", {}) or {}
            status = decision.get("decision_status") or detection.get("decision_status")
            if status not in {"unknown", "controversial"}:
                continue

            bbox = self._coerce_bbox(detection.get("bbox"))
            if bbox is None:
                continue

            area_ratio = float(detection.get("area_ratio") or 0)
            if area_ratio < 0.45:
                continue

            inner_classified_count = 0
            for other in detections:
                if other is detection:
                    continue

                other_decision = other.get("decision", {}) or {}
                other_status = (
                    other_decision.get("decision_status")
                    or other.get("decision_status")
                )
                if other_status != "classified":
                    continue

                other_bbox = self._coerce_bbox(other.get("bbox"))
                if other_bbox is None:
                    continue

                if self._intersection_over_smaller(bbox, other_bbox) >= 0.90:
                    inner_classified_count += 1

            if inner_classified_count >= 2:
                detection["include_in_total"] = False
                detection["exclusion_reason"] = "large_overlapping_detection"

    def _coerce_bbox(self, bbox: Any) -> list[float] | None:
        if isinstance(bbox, dict):
            values = [bbox.get("x1"), bbox.get("y1"), bbox.get("x2"), bbox.get("y2")]
        elif isinstance(bbox, (list, tuple)):
            values = list(bbox[:4])
        else:
            return None

        if len(values) != 4:
            return None

        try:
            return [float(value) for value in values]
        except (TypeError, ValueError):
            return None

    def _intersection_over_smaller(
        self,
        first_bbox: list[float],
        second_bbox: list[float],
    ) -> float:
        x1 = max(first_bbox[0], second_bbox[0])
        y1 = max(first_bbox[1], second_bbox[1])
        x2 = min(first_bbox[2], second_bbox[2])
        y2 = min(first_bbox[3], second_bbox[3])

        inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        first_area = max(0.0, first_bbox[2] - first_bbox[0]) * max(
            0.0,
            first_bbox[3] - first_bbox[1],
        )
        second_area = max(0.0, second_bbox[2] - second_bbox[0]) * max(
            0.0,
            second_bbox[3] - second_bbox[1],
        )
        smaller_area = min(first_area, second_area)

        if smaller_area <= 0:
            return 0.0

        return inter_area / smaller_area

    def _build_metadata(
        self,
        *,
        job_id: str,
        detection: dict[str, Any],
        source_crop_path: Path,
        target_crop_path: Path,
    ) -> dict[str, Any]:
        """
        Build metadata for manual review.

        This metadata helps later:
        - human labeling
        - retraining CNN
        - rebuilding FAISS index
        - analyzing unknown / controversial cases
        """

        classification = detection.get("classification", {}) or {}
        decision = detection.get("decision", {}) or {}
        crop = detection.get("crop", {}) or {}

        return {
            "job_id": job_id,
            "detection_index": detection.get("detection_index"),
            "decision_status": decision.get("decision_status"),

            "food_name": classification.get("food_name"),
            "clip_prediction": classification.get("clip_prediction")
                or classification.get("weighted_vote_pred")
                or classification.get("best_match"),

            "confidence": classification.get("confidence"),
            "top1_score": classification.get("top1_score"),
            "top2_score": classification.get("top2_score"),
            "margin": classification.get("margin"),
            "vote_ratio": classification.get("vote_ratio"),
            "weighted_vote_ratio": classification.get("weighted_vote_ratio"),

            "top_k": classification.get("top_k", []),
            "coarse": classification.get("coarse"),

            "bbox": detection.get("bbox"),
            "crop": {
                "crop_id": crop.get("crop_id"),
                "crop_width": crop.get("crop_width"),
                "crop_height": crop.get("crop_height"),
                "source_crop_path": to_project_relative_path(source_crop_path),
                "review_crop_path": to_project_relative_path(target_crop_path),
            },

            "manual_label": None,
            "review_status": "pending",
        }
