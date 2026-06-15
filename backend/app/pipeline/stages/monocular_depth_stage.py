from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from app.exceptions.volume import VolumeModelUnavailable
from app.schemas.volume import stage_error
from app.services.depth_estimation_service import estimate_depth_features, visible_plate_mask


class MonocularDepthStage:
    def __init__(
        self,
        *,
        model: Any,
        model_type: str,
        model_path: str,
        enabled: bool = True,
        food_height_min_m: float = 0.005,
        food_height_max_m: float = 0.20,
        food_height_overflow_fallback_m: float = 0.05,
    ):
        self.model = model
        self.model_type = model_type
        self.model_path = model_path
        self.enabled = enabled
        self.food_height_min_m = food_height_min_m
        self.food_height_max_m = food_height_max_m
        self.food_height_overflow_fallback_m = food_height_overflow_fallback_m

    def run(
        self,
        *,
        image_path: Path,
        food_items: list[dict[str, Any]],
        plate_mask: list[list[int]] | None,
    ) -> dict[str, Any]:
        start = perf_counter()
        if not self.enabled:
            return self._failed_for_items(
                food_items,
                "depth_disabled",
                "Depth estimation is disabled by configuration.",
                start,
            )
        if plate_mask is None:
            return self._failed_for_items(food_items, "plate_mask_empty", "Plate mask is missing.", start)
        try:
            prediction = self.model.predict(image_path)
            depth_map = prediction.depth_map
            visible_mask = visible_plate_mask(
                plate_mask=plate_mask,
                food_masks=[
                    item["_food_mask_original"]
                    for item in food_items
                    if item.get("_food_mask_original") is not None
                ],
            )
            items: list[dict[str, Any]] = []
            for item in food_items:
                food_mask = item.get("_food_mask_original")
                if food_mask is None:
                    depth = self._failed("food_mask_empty", "Food mask is missing.")
                else:
                    depth = estimate_depth_features(
                        depth_map=depth_map,
                        food_mask=food_mask,
                        plate_visible_mask=visible_mask,
                        depth_direction=prediction.depth_direction,
                        is_metric_depth=prediction.is_metric_depth,
                        unit=prediction.unit,
                        confidence=prediction.confidence,
                        food_height_min_m=self.food_height_min_m,
                        food_height_max_m=self.food_height_max_m,
                        food_height_overflow_fallback_m=self.food_height_overflow_fallback_m,
                    )
                    if depth.get("status") in {"succeeded", "succeeded_with_correction"}:
                        depth.update({
                            "model_type": self.model_type,
                            "inference_ms": prediction.inference_ms,
                        })
                items.append({"detection_index": item["detection_index"], "depth": depth})
            return {
                "stage": "monocular_depth",
                "status": "succeeded" if all(i["depth"]["status"] in {"succeeded", "succeeded_with_correction"} for i in items) else "partial",
                "latency_ms": round((perf_counter() - start) * 1000, 2),
                "items": items,
            }
        except (VolumeModelUnavailable, NotImplementedError) as exc:
            return self._failed_for_items(food_items, getattr(exc, "code", "depth_model_not_found"), str(exc), start)
        except Exception as exc:
            return self._failed_for_items(food_items, "depth_model_failed", str(exc), start)

    def _failed_for_items(
        self,
        food_items: list[dict[str, Any]],
        code: str,
        detail: str,
        start: float,
    ) -> dict[str, Any]:
        return {
            "stage": "monocular_depth",
            "status": "unavailable" if code in {"model_not_found", "depth_model_not_found", "depth_disabled"} else "failed",
            "latency_ms": round((perf_counter() - start) * 1000, 2),
            "items": [
                {"detection_index": item["detection_index"], "depth": self._failed(code, detail)}
                for item in food_items
            ],
        }

    def _failed(self, code: str, detail: str) -> dict[str, Any]:
        return {
            "status": "unavailable" if code in {"model_not_found", "depth_model_not_found", "depth_disabled"} else "failed",
            "model_type": self.model_type,
            "is_metric_depth": None,
            "depth_unit": None,
            "confidence": 0.0,
            "error": stage_error(
                code=code,
                message="Depth estimation is unavailable.",
                detail=detail,
                stage="monocular_depth",
            ),
        }
