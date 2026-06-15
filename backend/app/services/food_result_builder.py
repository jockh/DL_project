from datetime import datetime
from typing import Any
import uuid


def build_user_food_result(
    *,
    job_id: str,
    user_id: str,
    image_id: str,
    inference_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Convert full model output into the compact user-facing food result.

    Full debug output belongs in inference_results.raw_json; this function
    intentionally returns only summary and display-ready item data.
    """

    detections = inference_result.get("detections", []) or []
    items: list[dict[str, Any]] = []

    for detection in detections:
        bbox = detection.get("bbox", [None, None, None, None])
        crop = detection.get("crop", {}) or {}
        classification = detection.get("classification", {}) or {}
        decision = detection.get("decision", {}) or {}
        segmentation = detection.get("segmentation")
        area = detection.get("area")
        depth = detection.get("depth")
        volume = detection.get("volume")

        decision_status = decision.get("decision_status", "unknown")
        food_name = classification.get("food_name", "unknown_food")
        classification_confidence = classification.get("confidence")
        detection_confidence = detection.get("detection_confidence")

        clip_prediction = (
            classification.get("clip_prediction")
            or classification.get("weighted_vote_pred")
            or classification.get("best_match")
        )
        clip_confidence = (
            classification.get("top1_score")
            or classification_confidence
        )
        top_k = classification.get("top_k", []) or []
        nutrition = detection.get("nutrition")
        nutrition_payload = (
            _compact_nutrition(nutrition)
            if isinstance(nutrition, dict)
            else None
        )

        if decision_status == "classified":
            display_name = food_name
            user_message = "Food classified successfully."
        elif decision_status == "unknown":
            display_name = (
                f"Unknown (maybe {clip_prediction})"
                if clip_prediction
                else "Unknown"
            )
            user_message = (
                f"The model is not confident enough. CLIP suggests {clip_prediction}."
                if clip_prediction
                else "The model is not confident enough."
            )
        elif decision_status == "controversial":
            display_name = (
                f"Uncertain (maybe {clip_prediction})"
                if clip_prediction
                else "Uncertain"
            )
            user_message = (
                f"The model found conflicting evidence. CLIP suggests {clip_prediction}."
                if clip_prediction
                else "The model found conflicting evidence."
            )
        else:
            display_name = food_name
            user_message = "Food result generated."

        items.append({
            "detection_index": detection.get("detection_index"),
            "display_name": display_name,
            "food_name": food_name,
            "decision_status": decision_status,
            "message": user_message,
            "confidence": classification_confidence,
            "detection_confidence": detection_confidence,
            "classification_confidence": classification_confidence,
            "clip_prediction": clip_prediction,
            "clip_confidence": clip_confidence,
            "bbox": {
                "x1": bbox[0] if len(bbox) > 0 else None,
                "y1": bbox[1] if len(bbox) > 1 else None,
                "x2": bbox[2] if len(bbox) > 2 else None,
                "y2": bbox[3] if len(bbox) > 3 else None,
            },
            "crop": {
                "has_crop": crop.get("has_crop"),
                "crop_id": crop.get("crop_id"),
                "crop_path": crop.get("crop_path"),
                "crop_width": crop.get("crop_width"),
                "crop_height": crop.get("crop_height"),
                "original_image_width": crop.get("original_image_width"),
                "original_image_height": crop.get("original_image_height"),
                "crop_area_pixels": crop.get("crop_area_pixels"),
                "original_image_area_pixels": crop.get("original_image_area_pixels"),
                "crop_area_ratio": crop.get("crop_area_ratio"),
                "crop_area_percent": crop.get("crop_area_percent"),
                "source_x1": crop.get("source_x1"),
                "source_y1": crop.get("source_y1"),
                "source_x2": crop.get("source_x2"),
                "source_y2": crop.get("source_y2"),
                "padding_ratio": crop.get("padding_ratio"),
            },
            "segmentation": _compact_block(segmentation),
            "area": _compact_block(area),
            "depth": _compact_block(depth),
            "volume": _compact_block(volume),
            "estimated_area_cm2": detection.get("estimated_area_cm2"),
            "estimated_volume_cm3": detection.get("estimated_volume_cm3"),
            "volume_status": detection.get("volume_status"),
            "volume_confidence": detection.get("volume_confidence"),
            "volume_error_code": detection.get("volume_error_code"),
            "suggestions": [
                {
                    "food_name": top_item.get("class_name"),
                    "score": top_item.get("score"),
                }
                for top_item in top_k[:3]
            ],
            "include_in_total": detection.get("include_in_total", True),
            "exclusion_reason": detection.get("exclusion_reason"),
        })

        if nutrition_payload is not None:
            items[-1]["nutrition"] = nutrition_payload

    summary = {
        "job_id": job_id,
        "user_id": user_id,
        "image_id": image_id,
        "num_items": len(items),
        "num_classified": sum(
            1 for item in items
            if item["decision_status"] == "classified"
        ),
        "num_unknown": sum(
            1 for item in items
            if item["decision_status"] == "unknown"
        ),
        "num_controversial": sum(
            1 for item in items
            if item["decision_status"] == "controversial"
        ),
        "has_food_detected": len(items) > 0,
        "has_uncertain_result": any(
            item["decision_status"] in {"unknown", "controversial"}
            for item in items
        ),
    }

    nutrition_result = inference_result.get("nutrition")
    nutrition_summary = (inference_result.get("summary") or {}).get("nutrition")
    if nutrition_summary:
        summary["nutrition"] = nutrition_summary
    if inference_result.get("plate_input"):
        summary["plate_input"] = inference_result.get("plate_input")
    if inference_result.get("plate_estimation"):
        summary["plate_estimation"] = inference_result.get("plate_estimation")
    if inference_result.get("plate_segmentation"):
        summary["plate_segmentation"] = inference_result.get("plate_segmentation")
    if inference_result.get("volume_estimation"):
        summary["volume_estimation"] = inference_result.get("volume_estimation")
    if inference_result.get("parallel_analysis"):
        summary["parallel_analysis"] = inference_result.get("parallel_analysis")
    if inference_result.get("nutrition_storage"):
        summary["nutrition_storage"] = inference_result.get("nutrition_storage")

    now = datetime.now().isoformat()

    result = {
        "id": str(uuid.uuid4()),
        "job_id": job_id,
        "user_id": user_id,
        "image_id": image_id,
        "summary": summary,
        "items": items,
        "created_at": now,
        "updated_at": now,
    }
    if isinstance(nutrition_result, dict):
        result["nutrition"] = _compact_meal_nutrition(nutrition_result)
    if isinstance(inference_result.get("nutrition_storage"), dict):
        result["nutrition_storage"] = inference_result.get("nutrition_storage")

    return result


def _compact_meal_nutrition(nutrition: dict[str, Any]) -> dict[str, Any]:
    """Keep meal-level nutrition response without debug payloads or secrets."""

    allowed_fields = {
        "status",
        "provider",
        "model",
        "request_count",
        "items",
        "totals",
        "meal_advice",
        "warnings",
        "error",
        "method",
    }
    return {
        key: value
        for key, value in nutrition.items()
        if key in allowed_fields
    }


def _compact_nutrition(nutrition: dict[str, Any]) -> dict[str, Any]:
    """
    Keep user-facing nutrition fields while preserving forward compatibility.
    """

    allowed_fields = {
        "food_name",
        "display_name_zh",
        "decision_status",
        "recognition_reliability",
        "portion_basis",
        "estimated_volume_cm3",
        "estimated_weight_g",
        "calories_kcal",
        "calories_min_kcal",
        "calories_max_kcal",
        "protein_g",
        "fat_g",
        "carbohydrate_g",
        "nutrition_confidence",
        "assumptions",
        "include_in_total",
        "exclusion_reason",
    }

    compact = {
        key: value
        for key, value in nutrition.items()
        if key in allowed_fields
    }

    return compact


def _compact_block(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        key: item
        for key, item in value.items()
        if not key.startswith("_")
    }
