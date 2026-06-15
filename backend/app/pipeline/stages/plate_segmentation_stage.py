from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image

from app.exceptions.volume import VolumeModelUnavailable
from app.schemas.plate import PlateSizeInput
from app.schemas.volume import stage_error
from app.services.area_estimation_service import estimate_plate_area
from app.utils.paths import resolve_project_path
from app.utils.path_safety import safe_child_dir


class PlateSegmentationStage:
    def __init__(
        self,
        *,
        model: Any,
        model_type: str,
        model_path: str,
        enabled: bool = True,
        base_mask_dir: str = "data/temp/masks",
    ):
        self.model = model
        self.model_type = model_type
        self.model_path = model_path
        self.enabled = enabled
        self.base_mask_dir = Path(resolve_project_path(base_mask_dir))

    def run(
        self,
        *,
        image_path: Path,
        job_id: str,
        plate_input: PlateSizeInput,
    ) -> dict[str, Any]:
        start = perf_counter()
        if not self.enabled:
            return self._failed(
                "plate_segmentation_disabled",
                "Plate segmentation is disabled by configuration.",
                start,
                plate_input,
            )
        mask_dir = safe_child_dir(self.base_mask_dir, job_id)
        mask_dir.mkdir(parents=True, exist_ok=True)
        try:
            prediction = self.model.predict(image_path)
            if prediction.plate_pixel_count <= 0:
                if prediction.candidate_count > 0:
                    return self._failed("plate_mask_empty", "Plate mask is empty.", start, plate_input)
                return self._failed("plate_not_detected", "No plate mask detected.", start, plate_input)
            mask_path = mask_dir / "plate.png"
            self._save_mask(prediction.mask, mask_path)
            geometry = estimate_plate_area(
                diameter_cm=float(plate_input.diameter_cm or 24.0),
                plate_pixel_count=prediction.plate_pixel_count,
            )
            image_pixel_count = prediction.mask_width * prediction.mask_height
            plate_image_ratio = (
                prediction.plate_pixel_count / image_pixel_count
                if image_pixel_count > 0
                else 0.0
            )
            return {
                "stage": "plate_segmentation",
                "status": "succeeded",
                "latency_ms": round((perf_counter() - start) * 1000, 2),
                "plate_segmentation": {
                    "status": "succeeded",
                    "candidate_count": prediction.candidate_count,
                    "selected_candidate_index": prediction.selected_candidate_index,
                    "selection_rule": prediction.selection_rule,
                    "class_id": prediction.class_id,
                    "class_name": prediction.class_name,
                    "confidence": prediction.confidence,
                    "plate_pixel_count": prediction.plate_pixel_count,
                    "plate_image_ratio": round(max(0.0, plate_image_ratio), 6),
                    "plate_image_percent": round(max(0.0, min(plate_image_ratio * 100, 100)), 4),
                    "mask_path": str(mask_path),
                    "inference_ms": prediction.inference_ms,
                    "error": None,
                },
                "plate_estimation": {
                    "status": "succeeded",
                    **geometry,
                    "plate_pixel_count": prediction.plate_pixel_count,
                    "pixel_area_cm2": geometry["pixel_area_cm2"],
                    "mask_path": str(mask_path),
                    "confidence": prediction.confidence,
                    "source": plate_input.source,
                    "model_type": self.model_type,
                    "inference_ms": prediction.inference_ms,
                    "error": None,
                },
                "_plate_mask": prediction.mask,
            }
        except (VolumeModelUnavailable, NotImplementedError) as exc:
            return self._failed("model_not_found", str(exc), start, plate_input)
        except Exception as exc:
            return self._failed("plate_not_detected", str(exc), start, plate_input)

    def _failed(
        self,
        code: str,
        detail: str,
        start: float,
        plate_input: PlateSizeInput,
    ) -> dict[str, Any]:
        status = "unavailable" if code == "model_not_found" else "disabled" if code == "plate_segmentation_disabled" else "failed"
        message = (
            "Plate segmentation is disabled."
            if code == "plate_segmentation_disabled"
            else "Plate segmentation is unavailable."
        )
        error = stage_error(
            code=code,
            message=message,
            detail=detail,
            stage="plate_segmentation",
        )
        return {
            "stage": "plate_segmentation",
            "status": status,
            "latency_ms": round((perf_counter() - start) * 1000, 2),
            "plate_estimation": {
                "status": status,
                "diameter_cm": plate_input.diameter_cm,
                "radius_cm": round(float(plate_input.diameter_cm or 0) / 2.0, 3),
                "real_area_cm2": None,
                "plate_pixel_count": None,
                "pixel_area_cm2": None,
                "mask_path": None,
                "confidence": 0.0,
                "source": plate_input.source,
                "model_type": self.model_type,
                "inference_ms": None,
                "error": error,
            },
            "plate_segmentation": {
                "status": status,
                "candidate_count": 0,
                "selected_candidate_index": None,
                "selection_rule": "largest_mask_area",
                "class_id": None,
                "class_name": "plate",
                "confidence": 0.0,
                "plate_pixel_count": None,
                "plate_image_ratio": None,
                "plate_image_percent": None,
                "mask_path": None,
                "inference_ms": None,
                "error": error,
            },
            "_plate_mask": None,
        }

    def _save_mask(self, mask: list[list[int]], path: Path) -> None:
        height = len(mask)
        width = len(mask[0]) if height else 0
        image = Image.new("L", (width, height))
        image.putdata([255 if value else 0 for row in mask for value in row])
        image.save(path)
