from __future__ import annotations

from pathlib import Path
import logging
import shutil
from time import perf_counter
from typing import Any

from app.config import VolumeSettings, get_volume_settings
from app.models.model_registry import ModelRegistry
from app.pipeline.stages.area_estimation_stage import AreaEstimationStage
from app.pipeline.stages.food_segmentation_stage import FoodSegmentationStage
from app.pipeline.stages.monocular_depth_stage import MonocularDepthStage
from app.pipeline.stages.plate_segmentation_stage import PlateSegmentationStage
from app.pipeline.stages.volume_estimation_stage import VolumeEstimationStage
from app.schemas.plate import PlateSizeInput
from app.schemas.volume import stage_error
from app.utils.path_safety import safe_child_dir
from app.utils.paths import resolve_project_path


logger = logging.getLogger(__name__)


class VolumePipeline:
    """Serial branch that estimates crop mask, plate scale, area, depth, and volume."""

    def __init__(
        self,
        *,
        settings: VolumeSettings | None = None,
        registry: ModelRegistry | None = None,
    ):
        self.settings = settings or get_volume_settings()
        self.registry = registry or ModelRegistry(settings=self.settings)

    def run(
        self,
        *,
        image_path: Path,
        job_id: str,
        crops: list[dict[str, Any]],
        image_width: int,
        image_height: int,
        plate_input: PlateSizeInput,
    ) -> dict[str, Any]:
        start = perf_counter()
        mask_deleted = False
        result: dict[str, Any] | None = None
        if not self.settings.volume_estimation_enabled:
            updates = [
                self._disabled_update(int(crop.get("crop_index", index)))
                for index, crop in enumerate(crops)
            ]
            return self._result("disabled", updates, None, start)

        try:
            food_stage = FoodSegmentationStage(
            model=self.registry.get_food_segmentation_model(),
            model_type=self.settings.food_seg_model_type,
            model_path=self.settings.food_seg_model_path,
            )
            plate_stage = PlateSegmentationStage(
                model=self.registry.get_plate_segmentation_model(),
                model_type=self.settings.plate_seg_model_type,
                model_path=self.settings.plate_seg_model_path,
                enabled=self.settings.plate_segmentation_enabled,
            )
            depth_stage = MonocularDepthStage(
                model=self.registry.get_depth_model(),
                model_type=self.settings.depth_model_type,
                model_path=self.settings.depth_model_path,
                enabled=self.settings.depth_estimation_enabled,
                food_height_min_m=self.settings.food_height_min_m,
                food_height_max_m=self.settings.food_height_max_m,
                food_height_overflow_fallback_m=self.settings.food_height_overflow_fallback_m,
            )
            food_result = food_stage.run(
                crops=crops,
                job_id=job_id,
                image_width=image_width,
                image_height=image_height,
            )
            plate_result = plate_stage.run(
                image_path=image_path,
                job_id=job_id,
                plate_input=plate_input,
            )
            area_result = AreaEstimationStage().run(
                food_items=food_result["items"],
                plate_estimation=plate_result["plate_estimation"],
                plate_mask=plate_result.get("_plate_mask"),
            )
            depth_result = depth_stage.run(
                image_path=image_path,
                food_items=area_result["items"],
                plate_mask=plate_result.get("_plate_mask"),
            )
            volume_result = VolumeEstimationStage().run(
                food_items=food_result["items"],
                area_items=area_result["items"],
                depth_items=depth_result["items"],
                plate_estimation=plate_result["plate_estimation"],
            )
            updates = self._merge_items(
                food_items=food_result["items"],
                area_items=area_result["items"],
                depth_items=depth_result["items"],
                volume_items=volume_result["items"],
            )
            status = self._combined_status(updates, plate_result["plate_estimation"])
            result = self._result(
                status,
                updates,
                plate_result["plate_estimation"],
                start,
                plate_segmentation=plate_result.get("plate_segmentation"),
            )
            result["raw"] = {
                "food_segmentation": self._strip_internal(food_result),
                "plate_segmentation": self._strip_internal(plate_result),
                "area_estimation": self._strip_internal(area_result),
                "monocular_depth": self._strip_internal(depth_result),
                "volume_estimation": self._strip_internal(volume_result),
            }
        finally:
            mask_deleted = self._cleanup_masks(job_id)
        if result is None:
            raise RuntimeError("Volume pipeline did not produce a result.")
        self._mark_mask_cleanup(result, mask_deleted)
        return result

    def _merge_items(
        self,
        *,
        food_items: list[dict[str, Any]],
        area_items: list[dict[str, Any]],
        depth_items: list[dict[str, Any]],
        volume_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        by_index: dict[int, dict[str, Any]] = {}
        for collection in (food_items, area_items, depth_items, volume_items):
            for item in collection:
                index = int(item["detection_index"])
                by_index.setdefault(index, {"detection_index": index})
                for key in ("segmentation", "area", "depth", "volume"):
                    if key in item:
                        by_index[index][key] = item[key]
        return [by_index[index] for index in sorted(by_index)]

    def _disabled_update(self, detection_index: int) -> dict[str, Any]:
        error = stage_error(
            code="volume_disabled",
            message="Volume estimation is disabled.",
            stage="volume_estimation",
            detection_index=detection_index,
        )
        return {
            "detection_index": detection_index,
            "segmentation": {"status": "disabled", "error": error},
            "area": {"status": "disabled", "estimated_area_cm2": None, "error": error},
            "depth": {"status": "disabled", "error": error},
            "volume": {
                "status": "disabled",
                "estimated_volume_cm3": None,
                "volume_min_cm3": None,
                "volume_max_cm3": None,
                "confidence": 0.0,
                "error": error,
            },
        }

    def _result(
        self,
        status: str,
        updates: list[dict[str, Any]],
        plate_estimation: dict[str, Any] | None,
        start: float,
        plate_segmentation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        success_statuses = {"succeeded", "succeeded_with_correction"}
        successful = sum(1 for item in updates if (item.get("volume") or {}).get("status") in success_statuses)
        failed = sum(1 for item in updates if (item.get("volume") or {}).get("status") not in {*success_statuses, "disabled"})
        return {
            "status": status,
            "latency_ms": round((perf_counter() - start) * 1000, 2),
            "plate_segmentation": plate_segmentation,
            "plate_estimation": plate_estimation,
            "updates": updates,
            "summary": {
                "status": status,
                "successful_count": successful,
                "failed_count": failed,
                "timeout_count": 0,
                "errors": [
                    volume.get("error")
                    for item in updates
                    for volume in [item.get("volume") or {}]
                    if volume.get("error")
                ],
            },
        }

    def _combined_status(
        self,
        updates: list[dict[str, Any]],
        plate_estimation: dict[str, Any],
    ) -> str:
        if plate_estimation.get("status") == "unavailable":
            return "unavailable"
        statuses = {(item.get("volume") or {}).get("status") for item in updates}
        success_statuses = {"succeeded", "succeeded_with_correction"}
        if statuses and statuses <= success_statuses:
            return "succeeded"
        if statuses & success_statuses:
            return "partial"
        if "unavailable" in statuses:
            return "unavailable"
        return "failed"

    def _strip_internal(self, data: Any) -> Any:
        if isinstance(data, dict):
            return {
                key: self._strip_internal(value)
                for key, value in data.items()
                if not key.startswith("_")
            }
        if isinstance(data, list):
            return [self._strip_internal(item) for item in data]
        return data

    def _cleanup_masks(self, job_id: str) -> bool:
        mask_dir = safe_child_dir(Path(resolve_project_path("data/temp/masks")), job_id)
        if not mask_dir.exists():
            return True
        try:
            shutil.rmtree(mask_dir)
            return True
        except Exception:
            logger.warning("Failed to clean volume mask directory: %s", mask_dir)
            return False

    def _mark_mask_cleanup(self, result: dict[str, Any], mask_deleted: bool) -> None:
        plate_segmentation = result.get("plate_segmentation")
        if isinstance(plate_segmentation, dict):
            plate_segmentation["mask_deleted"] = mask_deleted
            if mask_deleted:
                plate_segmentation["mask_path"] = None
        plate_estimation = result.get("plate_estimation")
        if isinstance(plate_estimation, dict) and mask_deleted:
            plate_estimation["mask_path"] = None
