from __future__ import annotations

import math
from statistics import median
from typing import Any

from app.services.mask_alignment_service import union_masks


def visible_plate_mask(
    *,
    plate_mask: list[list[int]],
    food_masks: list[list[list[int]]],
) -> list[list[int]]:
    height = len(plate_mask)
    width = len(plate_mask[0]) if height else 0
    food_union = union_masks(food_masks, width, height)
    return [
        [
            1 if plate_mask[y][x] and not food_union[y][x] else 0
            for x in range(width)
        ]
        for y in range(height)
    ]


def masked_values(
    values: list[list[float]],
    mask: list[list[int]],
) -> list[float]:
    output: list[float] = []
    for y in range(min(len(values), len(mask))):
        for x in range(min(len(values[y]), len(mask[y]))):
            value = values[y][x]
            if mask[y][x] and isinstance(value, (int, float)):
                if value == value and value not in {float("inf"), float("-inf")}:
                    output.append(float(value))
    return output


def estimate_depth_features(
    *,
    depth_map: list[list[float]],
    food_mask: list[list[int]],
    plate_visible_mask: list[list[int]],
    depth_direction: str,
    is_metric_depth: bool,
    unit: str,
    confidence: float,
    food_height_min_m: float = 0.005,
    food_height_max_m: float = 0.20,
    food_height_overflow_fallback_m: float = 0.05,
) -> dict[str, Any]:
    if not is_metric_depth or unit != "meter":
        return {
            "status": "unavailable",
            "is_metric_depth": bool(is_metric_depth),
            "depth_unit": unit,
            "error": {
                "code": "metric_depth_unavailable",
                "message": "Metric depth is required for volume estimation.",
            },
        }

    plate_values = masked_values(depth_map, plate_visible_mask)
    food_depth_values: list[float] = []
    for y in range(min(len(depth_map), len(food_mask))):
        for x in range(min(len(depth_map[y]), len(food_mask[y]))):
            if food_mask[y][x]:
                value = depth_map[y][x]
                if isinstance(value, (int, float)):
                    food_depth_values.append(float(value))
                else:
                    food_depth_values.append(float("nan"))
    finite_food_values = [value for value in food_depth_values if math.isfinite(value)]
    if not finite_food_values:
        return {
            "status": "unavailable",
            "is_metric_depth": True,
            "depth_unit": "meter",
            "error": {
                "code": "no_valid_food_depth_pixels",
                "message": "No valid food depth pixels were available.",
            },
        }
    if len(plate_values) < 3:
        return {
            "status": "failed",
            "error": {
                "code": "insufficient_valid_depth",
                "message": "Not enough valid depth pixels.",
            },
        }

    plate_ref = median(plate_values)
    food_mean = sum(finite_food_values) / len(finite_food_values)
    food_median = median(finite_food_values)
    if depth_direction == "closer_is_larger":
        raw_heights = [value - plate_ref if math.isfinite(value) else float("nan") for value in food_depth_values]
    else:
        raw_heights = [plate_ref - value if math.isfinite(value) else float("nan") for value in food_depth_values]

    valid_count = len(finite_food_values)
    invalid_count = len(food_depth_values) - valid_count
    negative_count = sum(1 for height in raw_heights if math.isfinite(height) and height < 0)
    minimum_count = sum(1 for height in raw_heights if math.isfinite(height) and height <= food_height_min_m)
    overflow_count = sum(
        1
        for height in raw_heights
        if math.isfinite(height) and height > food_height_max_m
    )
    corrected_heights_m = []
    for height in raw_heights:
        if not math.isfinite(height):
            continue
        if height <= food_height_min_m:
            corrected_heights_m.append(food_height_min_m)
        elif height > food_height_max_m:
            corrected_heights_m.append(food_height_overflow_fallback_m)
        else:
            corrected_heights_m.append(height)

    if not corrected_heights_m:
        return {
            "status": "failed",
            "error": {
                "code": "depth_map_invalid",
                "message": "Food depth pixels are invalid.",
            },
        }

    heights_cm = [height * 100.0 for height in corrected_heights_m]
    finite_raw_heights = [height for height in raw_heights if math.isfinite(height)]
    raw_height_mean_m = sum(finite_raw_heights) / len(finite_raw_heights) if finite_raw_heights else 0.0
    corrected_height_mean_m = sum(corrected_heights_m) / len(corrected_heights_m)
    negative_ratio = negative_count / valid_count if valid_count else 0.0
    minimum_ratio = minimum_count / valid_count if valid_count else 0.0
    overflow_ratio = overflow_count / valid_count if valid_count else 0.0
    invalid_ratio = invalid_count / len(food_depth_values) if food_depth_values else 0.0
    height_mean = sum(heights_cm) / len(heights_cm) if heights_cm else 0.0
    warnings: list[str] = []
    if overflow_count > 0:
        warnings.append(
            "Some food height pixels exceeded the configured maximum and were replaced with the fallback height.",
        )
    if minimum_count > 0:
        warnings.append(
            "Some food height pixels were at or below the configured minimum and were raised to the minimum height.",
        )
    if overflow_ratio > 0.50:
        warnings.append("depth_scale_unreliable")
    status = "succeeded_with_correction" if overflow_count > 0 or minimum_count > 0 or invalid_count > 0 else "succeeded"
    return {
        "status": status,
        "is_metric_depth": True,
        "depth_unit": "meter",
        "food_depth_median_m": round(food_median, 6),
        "food_depth_mean_m": round(food_mean, 6),
        "plate_reference_depth_m": round(plate_ref, 6),
        "raw_height_mean_m": round(raw_height_mean_m, 6),
        "corrected_height_mean_m": round(corrected_height_mean_m, 6),
        "height_sum_cm": round(sum(heights_cm), 6),
        "height_mean_cm": round(height_mean, 3),
        "height_median_cm": round(median(heights_cm), 3) if heights_cm else 0.0,
        "height_min_cm": round(min(heights_cm), 3) if heights_cm else None,
        "height_max_cm": round(max(heights_cm), 3) if heights_cm else 0.0,
        "minimum_height_m": food_height_min_m,
        "maximum_height_m": food_height_max_m,
        "overflow_threshold_m": food_height_max_m,
        "overflow_fallback_m": food_height_overflow_fallback_m,
        "minimum_corrected_pixel_count": minimum_count,
        "minimum_corrected_pixel_ratio": round(minimum_ratio, 6),
        "overflow_pixel_count": overflow_count,
        "overflow_pixel_ratio": round(overflow_ratio, 6),
        "invalid_pixel_count": invalid_count,
        "invalid_pixel_ratio": round(invalid_ratio, 6),
        "negative_height_pixel_count": negative_count,
        "negative_height_pixel_ratio": negative_ratio,
        "valid_depth_pixel_count": len(finite_food_values),
        "confidence": round(max(0.0, min(confidence * (1.0 - min(overflow_ratio, 0.8)), 1.0)), 3),
        "method": "metric_plate_reference_depth",
        "height_correction_method": (
            "minimum_and_overflow_height_correction"
            if minimum_count > 0 and overflow_count > 0
            else "minimum_height_correction"
            if minimum_count > 0
            else "over_0.2m_replace_with_0.05m"
            if overflow_count > 0
            else None
        ),
        "assumptions": [
            "metric monocular depth is referenced against visible plate pixels",
            "negative food heights are treated as plate-level pixels",
        ],
        "warnings": warnings,
        "error": None,
    }
