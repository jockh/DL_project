from __future__ import annotations

from typing import Any

from app.services.volume_estimation_service import estimate_volume


class VolumeEstimationStage:
    def run(
        self,
        *,
        food_items: list[dict[str, Any]],
        area_items: list[dict[str, Any]],
        depth_items: list[dict[str, Any]],
        plate_estimation: dict[str, Any],
    ) -> dict[str, Any]:
        area_by_index = {item["detection_index"]: item["area"] for item in area_items}
        depth_by_index = {item["detection_index"]: item["depth"] for item in depth_items}
        segmentation_by_index = {
            item["detection_index"]: item.get("segmentation") or {}
            for item in food_items
        }
        items: list[dict[str, Any]] = []
        for detection_index, area in area_by_index.items():
            segmentation = segmentation_by_index.get(detection_index, {})
            volume = estimate_volume(
                area=area,
                depth=depth_by_index.get(detection_index, {}),
                segmentation_confidence=float(segmentation.get("confidence") or 0),
                plate_confidence=float(plate_estimation.get("confidence") or 0),
            )
            items.append({"detection_index": detection_index, "volume": volume})

        return {
            "stage": "volume_estimation",
            "status": "succeeded" if all(i["volume"]["status"] in {"succeeded", "succeeded_with_correction"} for i in items) else "partial",
            "items": items,
        }
