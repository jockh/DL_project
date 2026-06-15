from typing import Any


INVALID_FOOD_NAMES = {
    "",
    "unknown",
    "unknown_food",
    "none",
    "null",
    "food",
}


def normalize_food_name(value: Any) -> str | None:
    """Normalize a model food label into a human-readable food name."""

    if not isinstance(value, str):
        return None

    normalized = value.strip().lower().replace("-", "_")
    normalized = "_".join(part for part in normalized.split("_") if part)

    if normalized in INVALID_FOOD_NAMES:
        return None

    return normalized.replace("_", " ")


def parse_positive_float(value: Any) -> float | None:
    """Parse a positive float, returning None for invalid or non-positive input."""

    if value is None or isinstance(value, bool):
        return None

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None

    if numeric <= 0:
        return None

    return numeric


def _clamp_confidence(value: Any) -> float:
    parsed = parse_positive_float(value)
    if parsed is None:
        return 0.0
    return max(0.0, min(parsed, 1.0))


def _nested_get(data: dict[str, Any], *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _decision_status(detection: dict[str, Any]) -> str:
    decision = detection.get("decision")
    if isinstance(decision, dict):
        return str(decision.get("decision_status") or "unknown")
    return str(detection.get("decision_status") or "unknown")


def get_recognition_confidence(detection: dict[str, Any]) -> float:
    """Return the best available classification confidence clamped to 0..1."""

    candidates = [
        detection.get("classification_confidence"),
        detection.get("confidence"),
        _nested_get(detection, "classification", "confidence"),
        detection.get("clip_confidence"),
        _nested_get(detection, "classification", "top1_score"),
        _nested_get(detection, "classification", "weighted_vote_ratio"),
    ]

    for candidate in candidates:
        confidence = _clamp_confidence(candidate)
        if confidence > 0:
            return confidence

    return 0.0


def _first_suggestion_name(detection: dict[str, Any]) -> str | None:
    suggestions = detection.get("suggestions")
    if isinstance(suggestions, list):
        for suggestion in suggestions:
            if isinstance(suggestion, dict):
                name = normalize_food_name(
                    suggestion.get("food_name") or suggestion.get("class_name"),
                )
                if name:
                    return name

    top_k = _nested_get(detection, "classification", "top_k")
    if isinstance(top_k, list):
        for suggestion in top_k:
            if isinstance(suggestion, dict):
                name = normalize_food_name(
                    suggestion.get("food_name") or suggestion.get("class_name"),
                )
                if name:
                    return name

    return None


def _display_name(detection: dict[str, Any]) -> str | None:
    value = (
        detection.get("display_name")
        or _nested_get(detection, "classification", "display_name")
    )
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _candidate_labels(detection: dict[str, Any]) -> list[dict[str, str | float | None]]:
    candidates: list[dict[str, str | float | None]] = []

    def add(label: Any, confidence: Any = None) -> None:
        name = normalize_food_name(label)
        if not name or name == "unknown_food":
            return
        if any(item["label"] == name for item in candidates):
            return
        candidates.append({
            "label": name,
            "confidence": _clamp_confidence(confidence) if confidence is not None else None,
        })

    add(detection.get("clip_prediction"), detection.get("clip_confidence"))
    add(_nested_get(detection, "classification", "clip_prediction"), _nested_get(detection, "classification", "top1_score"))
    add(_nested_get(detection, "classification", "weighted_vote_pred"), _nested_get(detection, "classification", "weighted_vote_ratio"))
    add(_nested_get(detection, "classification", "best_match"), _nested_get(detection, "classification", "top1_score"))

    suggestions = detection.get("suggestions")
    if isinstance(suggestions, list):
        for suggestion in suggestions:
            if isinstance(suggestion, dict):
                add(
                    suggestion.get("food_name") or suggestion.get("class_name"),
                    suggestion.get("confidence") or suggestion.get("score"),
                )

    top_k = _nested_get(detection, "classification", "top_k")
    if isinstance(top_k, list):
        for suggestion in top_k:
            if isinstance(suggestion, dict):
                add(
                    suggestion.get("food_name") or suggestion.get("class_name"),
                    suggestion.get("confidence") or suggestion.get("score"),
                )

    return candidates


def _recognition_reliability(status: str, confidence: float) -> str:
    if status == "unknown":
        return "low"
    if status == "controversial":
        return "medium" if confidence >= 0.70 else "low"
    if confidence >= 0.85:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"


def choose_food_name(
    detection: dict[str, Any],
    *,
    include_uncertain: bool = False,
) -> str | None:
    """Choose the food name used for nutrition estimation."""

    status = _decision_status(detection)

    if status == "classified":
        return (
            normalize_food_name(detection.get("food_name"))
            or normalize_food_name(_nested_get(detection, "classification", "food_name"))
        )

    if status in {"unknown", "controversial"} and include_uncertain:
        return (
            normalize_food_name(detection.get("clip_prediction"))
            or normalize_food_name(_nested_get(detection, "classification", "clip_prediction"))
            or normalize_food_name(_nested_get(detection, "classification", "weighted_vote_pred"))
            or normalize_food_name(_nested_get(detection, "classification", "best_match"))
            or _first_suggestion_name(detection)
            or "unknown_food"
        )

    return None


def get_volume_cm3(detection: dict[str, Any]) -> float | None:
    """Read supported volume fields from a detection."""

    for value in (
        detection.get("volume_cm3"),
        detection.get("estimated_volume_cm3"),
        _nested_get(detection, "volume", "estimated_volume_cm3"),
        _nested_get(detection, "volume", "volume_cm3"),
    ):
        parsed = parse_positive_float(value)
        if parsed is not None:
            return parsed
    return None


def get_area_cm2(detection: dict[str, Any]) -> float | None:
    """Read supported area fields from a detection."""

    for value in (
        detection.get("estimated_area_cm2"),
        _nested_get(detection, "area", "estimated_area_cm2"),
    ):
        parsed = parse_positive_float(value)
        if parsed is not None:
            return parsed
    return None


def get_area_method(detection: dict[str, Any]) -> str | None:
    value = detection.get("area_method") or _nested_get(detection, "area", "method")
    return str(value) if value else None


def get_area_status(detection: dict[str, Any]) -> str | None:
    value = detection.get("area_status") or _nested_get(detection, "area", "status")
    return str(value) if value else None


def get_volume_status(detection: dict[str, Any]) -> tuple[str | None, float, str | None, float | None, float | None]:
    """Return volume status, confidence, error code, and uncertainty bounds."""

    volume = detection.get("volume")
    volume = volume if isinstance(volume, dict) else {}
    error = volume.get("error") if isinstance(volume.get("error"), dict) else {}
    confidence = _clamp_confidence(
        detection.get("volume_confidence") or volume.get("confidence"),
    )
    return (
        detection.get("volume_status") or volume.get("status"),
        confidence,
        detection.get("volume_error_code") or error.get("code"),
        parse_positive_float(volume.get("volume_min_cm3")),
        parse_positive_float(volume.get("volume_max_cm3")),
    )


def get_weight_g(detection: dict[str, Any]) -> float | None:
    """Read supported weight fields from a detection."""

    for value in (
        detection.get("estimated_weight_g"),
        detection.get("weight_g"),
        _nested_get(detection, "weight", "estimated_weight_g"),
        _nested_get(detection, "weight", "weight_g"),
        _nested_get(detection, "nutrition", "estimated_weight_g"),
    ):
        parsed = parse_positive_float(value)
        if parsed is not None:
            return parsed
    return None


def get_preparation(detection: dict[str, Any]) -> str | None:
    """Return a normalized preparation hint if one exists."""

    value = detection.get("preparation") or _nested_get(detection, "nutrition", "preparation")
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized or None


def build_nutrition_input(
    detections: list[dict],
    include_uncertain: bool = True,
    minimum_confidence: float = 0.0,
) -> dict:
    """Build the compact payload used by nutrition estimation."""

    foods: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    min_confidence = max(0.0, min(float(minimum_confidence), 1.0))

    for fallback_index, detection in enumerate(detections or []):
        if not isinstance(detection, dict):
            skipped_items.append({
                "detection_index": fallback_index,
                "reason": "invalid_detection",
            })
            continue

        detection_index = detection.get("detection_index", fallback_index)
        status = _decision_status(detection)

        if status not in {"classified", "unknown", "controversial"}:
            skipped_items.append({
                "detection_index": detection_index,
                "reason": "decision_status_not_included",
                "decision_status": status,
            })
            continue

        food_name = choose_food_name(
            detection,
            include_uncertain=include_uncertain,
        )
        if food_name is None:
            skipped_items.append({
                "detection_index": detection_index,
                "reason": "missing_valid_food_name",
                "decision_status": status,
            })
            continue

        confidence = get_recognition_confidence(detection)
        include_in_total = bool(detection.get("include_in_total", True))
        (
            volume_status,
            volume_confidence,
            volume_error_code,
            volume_min_cm3,
            volume_max_cm3,
        ) = get_volume_status(detection)

        area_method = get_area_method(detection)
        foods.append({
            "detection_index": int(detection_index),
            "food_name": food_name,
            "display_name": _display_name(detection),
            "decision_status": status,
            "recognition_reliability": _recognition_reliability(status, confidence),
            "recognition_confidence": confidence,
            "candidate_labels": _candidate_labels(detection),
            "estimated_area_cm2": get_area_cm2(detection),
            "area_method": area_method,
            "area_status": get_area_status(detection),
            "volume_cm3": get_volume_cm3(detection),
            "volume_min_cm3": volume_min_cm3,
            "volume_max_cm3": volume_max_cm3,
            "volume_confidence": volume_confidence,
            "volume_status": volume_status,
            "volume_method": _nested_get(detection, "volume", "method"),
            "height_overflow_pixel_ratio": _nested_get(detection, "volume", "overflow_pixel_ratio"),
            "height_minimum_corrected_pixel_ratio": _nested_get(detection, "volume", "minimum_corrected_pixel_ratio"),
            "volume_error_code": volume_error_code,
            "estimated_weight_g": get_weight_g(detection),
            "preparation": get_preparation(detection),
            "include_in_total": include_in_total,
            "exclusion_reason": detection.get("exclusion_reason"),
            "assumptions": [
                *(
                    ["area was estimated with full-image fallback"]
                    if area_method == "full_image_scale_fallback"
                    else []
                ),
                *(
                    ["food height over 20 cm used 5 cm fallback"]
                    if _nested_get(detection, "volume", "height_correction_method")
                    else []
                ),
                *(
                    ["food height at or below 0.5 cm used minimum height correction"]
                    if _nested_get(detection, "volume", "minimum_corrected_pixel_ratio")
                    else []
                ),
            ],
        })

    return {
        "foods": foods,
        "metadata": {
            "original_detection_count": len(detections or []),
            "included_food_count": len(foods),
            "skipped_food_count": len(skipped_items),
            "include_uncertain": include_uncertain,
            "minimum_confidence": min_confidence,
        },
        "skipped_items": skipped_items,
    }
