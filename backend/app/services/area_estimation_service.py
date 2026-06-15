from __future__ import annotations

from math import pi
from typing import Any

from app.services.mask_alignment_service import count_mask_pixels, mask_intersection_count


def estimate_plate_area(
    *,
    diameter_cm: float,
    plate_pixel_count: int,
) -> dict[str, float]:
    real_area_cm2 = pi * (diameter_cm / 2.0) ** 2
    pixel_area_cm2 = real_area_cm2 / plate_pixel_count if plate_pixel_count > 0 else 0.0
    return {
        "diameter_cm": round(diameter_cm, 3),
        "radius_cm": round(diameter_cm / 2.0, 3),
        "real_area_cm2": round(real_area_cm2, 3),
        "pixel_area_cm2": pixel_area_cm2,
    }


def estimate_food_area(
    *,
    food_mask_original: list[list[int]],
    plate_mask: list[list[int]],
    plate_real_area_cm2: float,
    plate_pixel_count: int,
    confidence: float,
    plate_diameter_cm: float | None = None,
    fallback_inside_ratio_threshold: float = 0.50,
) -> dict[str, Any]:
    raw_count = count_mask_pixels(food_mask_original)
    inside_count = mask_intersection_count(food_mask_original, plate_mask)
    inside_ratio = inside_count / max(raw_count, 1)
    image_height = len(food_mask_original)
    image_width = len(food_mask_original[0]) if image_height else 0
    original_image_pixel_count = image_width * image_height

    if (
        raw_count > 0
        and inside_ratio < fallback_inside_ratio_threshold
        and plate_diameter_cm
        and original_image_pixel_count > 0
    ):
        estimated_width_cm = plate_diameter_cm * 1.8
        estimated_height_cm = plate_diameter_cm * 1.8
        estimated_image_area_cm2 = estimated_width_cm * estimated_height_cm
        food_image_ratio = raw_count / original_image_pixel_count
        return {
            "status": "succeeded_with_fallback",
            "food_pixel_count_raw": raw_count,
            "food_pixel_count_inside_plate": inside_count,
            "food_to_plate_pixel_ratio": None,
            "food_to_plate_percent": None,
            "estimated_area_cm2": round(food_image_ratio * estimated_image_area_cm2, 3),
            "method": "full_image_scale_fallback",
            "fallback_reason": "plate_smaller_than_food",
            "plate_diameter_cm": round(float(plate_diameter_cm), 3),
            "estimated_full_image_width_cm": round(estimated_width_cm, 3),
            "estimated_full_image_height_cm": round(estimated_height_cm, 3),
            "estimated_full_image_area_cm2": round(estimated_image_area_cm2, 3),
            "food_image_ratio": round(food_image_ratio, 6),
            "confidence": min(max(confidence, 0.0), 0.35),
            "assumptions": [
                "plate mask covers less than half of the food mask",
                "full image scale estimated as plate diameter times 1.8",
            ],
            "warnings": [
                "Plate mask appears smaller than the food region; used full-image scale fallback.",
            ],
            "error": None,
        }

    ratio = inside_count / plate_pixel_count if plate_pixel_count > 0 else 0.0
    pixel_area_cm2 = plate_real_area_cm2 / plate_pixel_count if plate_pixel_count > 0 else 0.0
    return {
        "status": "succeeded" if inside_count > 0 and plate_pixel_count > 0 else "failed",
        "food_pixel_count_raw": raw_count,
        "food_pixel_count_inside_plate": inside_count,
        "food_to_plate_pixel_ratio": round(max(0.0, ratio), 6),
        "food_to_plate_percent": round(max(0.0, ratio) * 100.0, 4),
        "estimated_area_cm2": round(max(0.0, inside_count * pixel_area_cm2), 3),
        "pixel_area_cm2": pixel_area_cm2,
        "method": "plate_mask_reference",
        "confidence": max(0.0, min(confidence, 1.0)),
        "assumptions": [
            "plate is approximately circular",
            "plate diameter is supplied by user/default",
            "camera perspective is not corrected",
        ],
        "warnings": [],
        "error": None,
    }
