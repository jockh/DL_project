from __future__ import annotations

from typing import Any


def estimate_volume(
    *,
    area: dict[str, Any],
    depth: dict[str, Any],
    segmentation_confidence: float,
    plate_confidence: float,
) -> dict[str, Any]:
    usable_area_statuses = {"succeeded", "succeeded_with_fallback"}
    usable_depth_statuses = {"succeeded", "succeeded_with_correction"}
    if area.get("status") not in usable_area_statuses or depth.get("status") not in usable_depth_statuses:
        status = "unavailable" if depth.get("status") == "unavailable" else "failed"
        return {
            "status": status,
            "estimated_volume_cm3": None,
            "volume_min_cm3": None,
            "volume_max_cm3": None,
            "estimated_area_cm2": area.get("estimated_area_cm2"),
            "confidence": 0.0,
            "method": None,
            "area_method": area.get("method"),
            "warnings": area.get("warnings") or [],
            "error": area.get("error") or depth.get("error"),
        }
    if depth.get("is_metric_depth") is not True or depth.get("depth_unit") != "meter":
        return {
            "status": "unavailable",
            "estimated_volume_cm3": None,
            "volume_min_cm3": None,
            "volume_max_cm3": None,
            "estimated_area_cm2": area.get("estimated_area_cm2"),
            "confidence": 0.0,
            "method": None,
            "area_method": area.get("method"),
            "warnings": area.get("warnings") or [],
            "error": {
                "code": "metric_depth_unavailable",
                "message": "Metric depth is required for formal volume estimation.",
            },
        }

    estimated_area = float(area.get("estimated_area_cm2") or 0)
    height_mean = float(depth.get("height_mean_cm") or 0)
    pixel_area = area.get("pixel_area_cm2")
    height_sum = depth.get("height_sum_cm")
    if pixel_area is not None and height_sum is not None:
        estimate = max(0.0, float(pixel_area) * float(height_sum))
    else:
        estimate = max(0.0, estimated_area * height_mean)
    confidence = min(
        max(float(segmentation_confidence or 0), 0.0),
        max(float(plate_confidence or 0), 0.0),
        max(float(depth.get("confidence") or 0), 0.0),
    )
    corrected = depth.get("status") == "succeeded_with_correction" or bool(depth.get("overflow_pixel_count")) or bool(depth.get("minimum_corrected_pixel_count"))
    minimum_corrected = bool(depth.get("minimum_corrected_pixel_count"))
    overflow_corrected = bool(depth.get("overflow_pixel_count"))
    if minimum_corrected and overflow_corrected:
        method = "metric_depth_with_multiple_height_corrections"
    elif minimum_corrected:
        method = "metric_depth_with_minimum_height_correction"
    elif overflow_corrected:
        method = "metric_depth_with_height_overflow_fallback"
    else:
        method = "metric_depth_mask_integration"
    warnings = [*(area.get("warnings") or []), *(depth.get("warnings") or [])]
    return {
        "status": "succeeded_with_correction" if corrected else "succeeded",
        "estimated_volume_cm3": round(estimate, 3),
        "volume_min_cm3": round(estimate * 0.75, 3),
        "volume_max_cm3": round(estimate * 1.30, 3),
        "estimated_area_cm2": round(estimated_area, 3),
        "height_mean_cm": depth.get("height_mean_cm"),
        "height_median_cm": depth.get("height_median_cm"),
        "height_max_cm": depth.get("height_max_cm"),
        "valid_pixel_count": depth.get("valid_depth_pixel_count"),
        "invalid_pixel_count": None,
        "negative_height_pixel_ratio": 0.0,
        "method": method,
        "height_correction_method": depth.get("height_correction_method"),
        "minimum_corrected_pixel_ratio": depth.get("minimum_corrected_pixel_ratio"),
        "minimum_corrected_pixel_count": depth.get("minimum_corrected_pixel_count"),
        "overflow_pixel_ratio": depth.get("overflow_pixel_ratio"),
        "overflow_pixel_count": depth.get("overflow_pixel_count"),
        "area_method": area.get("method"),
        "confidence": round(confidence, 3),
        "assumptions": [
            "plate diameter is approximate",
            "depth-derived height is approximate",
        ],
        "warnings": warnings,
        "error": None,
    }
