from __future__ import annotations

from typing import Any

from app.schemas.volume import stage_error
from app.services.area_estimation_service import estimate_food_area


class AreaEstimationStage:
    def run(
        self,
        *,
        food_items: list[dict[str, Any]],
        plate_estimation: dict[str, Any],
        plate_mask: list[list[int]] | None,
    ) -> dict[str, Any]:
        areas: list[dict[str, Any]] = []
        if plate_estimation.get("status") != "succeeded" or plate_mask is None:
            error = plate_estimation.get("error")
            for item in food_items:
                areas.append({
                    "detection_index": item["detection_index"],
                    "area": self._failed(error),
                })
            return {"stage": "area_estimation", "status": "failed", "items": areas}

        for item in food_items:
            segmentation = item.get("segmentation") or {}
            food_mask = item.get("_food_mask_original")
            if segmentation.get("status") != "succeeded" or food_mask is None:
                areas.append({
                    "detection_index": item["detection_index"],
                    "area": self._failed(segmentation.get("error")),
                })
                continue
            areas.append({
                "detection_index": item["detection_index"],
                "area": estimate_food_area(
                    food_mask_original=food_mask,
                    plate_mask=plate_mask,
                    plate_real_area_cm2=float(plate_estimation.get("real_area_cm2") or 0),
                    plate_pixel_count=int(plate_estimation.get("plate_pixel_count") or 0),
                    plate_diameter_cm=plate_estimation.get("diameter_cm"),
                    confidence=min(
                        float(segmentation.get("confidence") or 0),
                        float(plate_estimation.get("confidence") or 0),
                    ),
                ),
                "_food_mask_original": food_mask,
            })

        return {
            "stage": "area_estimation",
            "status": "succeeded" if all(i["area"]["status"] == "succeeded" for i in areas) else "partial",
            "items": areas,
        }

    def _failed(self, source_error: Any) -> dict[str, Any]:
        return {
            "status": "failed",
            "food_pixel_count_raw": None,
            "food_pixel_count_inside_plate": None,
            "food_to_plate_pixel_ratio": None,
            "food_to_plate_percent": None,
            "estimated_area_cm2": None,
            "method": None,
            "confidence": 0.0,
            "assumptions": [],
            "error": source_error or stage_error(
                code="invalid_geometry",
                message="Area estimation could not run.",
                stage="area_estimation",
            ),
        }
