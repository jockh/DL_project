from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image

from app.exceptions.volume import VolumeModelUnavailable
from app.schemas.volume import stage_error
from app.services.mask_alignment_service import align_crop_mask_to_original, count_mask_pixels
from app.utils.paths import resolve_project_path
from app.utils.path_safety import safe_child_dir


class FoodSegmentationStage:
    def __init__(
        self,
        *,
        model: Any,
        model_type: str,
        model_path: str,
        base_mask_dir: str = "data/temp/masks",
    ):
        self.model = model
        self.model_type = model_type
        self.model_path = model_path
        self.base_mask_dir = Path(resolve_project_path(base_mask_dir))

    def run(
        self,
        *,
        crops: list[dict[str, Any]],
        job_id: str,
        image_width: int,
        image_height: int,
    ) -> dict[str, Any]:
        start = perf_counter()
        mask_dir = safe_child_dir(self.base_mask_dir, job_id)
        mask_dir.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []

        for crop in crops:
            detection_index = int(crop.get("crop_index", len(results)))
            try:
                prediction = self.model.predict(Path(resolve_project_path(crop["crop_path"])))
                crop_pixel_count = int(crop.get("crop_width") or 0) * int(crop.get("crop_height") or 0)
                food_pixel_count = int(prediction.food_pixel_count or count_mask_pixels(prediction.mask))
                if food_pixel_count <= 0:
                    results.append(self._failed(detection_index, "food_mask_empty", "Food segmentation returned an empty mask."))
                    continue
                mask_path = mask_dir / f"food_{detection_index:03d}.png"
                self._save_mask(prediction.mask, mask_path)
                original_mask = align_crop_mask_to_original(
                    crop_mask=prediction.mask,
                    crop=crop,
                    image_width=image_width,
                    image_height=image_height,
                )
                ratio = food_pixel_count / crop_pixel_count if crop_pixel_count > 0 else 0.0
                results.append({
                    "detection_index": detection_index,
                    "segmentation": {
                        "status": "succeeded",
                        "model_type": self.model_type,
                        "model_path": self.model_path,
                        "mask_path": str(mask_path),
                        "crop_width": crop.get("crop_width"),
                        "crop_height": crop.get("crop_height"),
                        "crop_pixel_count": crop_pixel_count,
                        "food_pixel_count": food_pixel_count,
                        "food_mask_ratio": round(max(0.0, ratio), 6),
                        "food_mask_percent": round(max(0.0, ratio) * 100, 4),
                        "confidence": prediction.confidence,
                        "inference_ms": prediction.inference_ms,
                        "error": None,
                    },
                    "_food_mask_original": original_mask,
                })
            except VolumeModelUnavailable as exc:
                results.append(self._failed(detection_index, "model_not_found", str(exc)))
            except NotImplementedError as exc:
                results.append(self._failed(detection_index, "model_not_found", str(exc)))
            except Exception as exc:
                results.append(self._failed(detection_index, "food_segmentation_failed", str(exc)))

        succeeded = sum(1 for item in results if item["segmentation"]["status"] == "succeeded")
        return {
            "stage": "food_segmentation",
            "status": "succeeded" if succeeded == len(results) else "partial" if succeeded else "unavailable",
            "latency_ms": round((perf_counter() - start) * 1000, 2),
            "items": results,
        }

    def _failed(self, detection_index: int, code: str, detail: str) -> dict[str, Any]:
        return {
            "detection_index": detection_index,
            "segmentation": {
                "status": "unavailable" if code == "model_not_found" else "failed",
                "model_type": self.model_type,
                "model_path": self.model_path,
                "mask_path": None,
                "food_pixel_count": None,
                "food_mask_ratio": None,
                "food_mask_percent": None,
                "confidence": 0.0,
                "inference_ms": None,
                "error": stage_error(
                    code=code,
                    message="Food segmentation is unavailable.",
                    detail=detail,
                    stage="food_segmentation",
                    detection_index=detection_index,
                ),
            },
        }

    def _save_mask(self, mask: list[list[int]], path: Path) -> None:
        height = len(mask)
        width = len(mask[0]) if height else 0
        image = Image.new("L", (width, height))
        image.putdata([255 if value else 0 for row in mask for value in row])
        image.save(path)
