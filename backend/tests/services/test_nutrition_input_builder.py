from app.services.nutrition_input_builder import build_nutrition_input


def test_classified_food_is_included():
    payload = build_nutrition_input([
        {
            "detection_index": 0,
            "food_name": "french_fries",
            "decision_status": "classified",
            "classification_confidence": 0.9,
        },
    ])

    assert payload["foods"][0]["food_name"] == "french fries"
    assert payload["metadata"]["included_food_count"] == 1


def test_unknown_is_included_by_default_with_candidate():
    payload = build_nutrition_input([
        {
            "detection_index": 1,
            "food_name": "unknown_food",
            "decision_status": "unknown",
            "clip_prediction": "pizza",
            "clip_confidence": 0.9,
        },
    ])

    food = payload["foods"][0]
    assert food["food_name"] == "pizza"
    assert food["decision_status"] == "unknown"
    assert food["recognition_reliability"] == "low"
    assert food["include_in_total"] is True


def test_uncertain_uses_clip_prediction_when_enabled():
    payload = build_nutrition_input(
        [
            {
                "detection_index": 2,
                "food_name": "unknown_food",
                "decision_status": "unknown",
                "clip_prediction": "pizza",
                "clip_confidence": 0.91,
            },
        ],
        include_uncertain=True,
    )

    assert payload["foods"][0]["food_name"] == "pizza"


def test_suggestions_fallback_for_uncertain_food():
    payload = build_nutrition_input(
        [
            {
                "detection_index": 3,
                "food_name": "unknown_food",
                "decision_status": "controversial",
                "confidence": 0.9,
                "suggestions": [{"food_name": "ramen", "score": 0.8}],
            },
        ],
        include_uncertain=True,
    )

    assert payload["foods"][0]["food_name"] == "ramen"


def test_controversial_uses_canonical_food_name_not_display_label():
    payload = build_nutrition_input(
        [
            {
                "detection_index": 10,
                "display_name": "Uncertain (maybe pizza)",
                "food_name": "unknown_food",
                "decision_status": "controversial",
                "clip_prediction": "pizza",
                "clip_confidence": 0.88,
            },
        ],
        include_uncertain=True,
        minimum_confidence=0.5,
    )

    assert payload["foods"][0]["food_name"] == "pizza"
    assert payload["foods"][0]["display_name"] == "Uncertain (maybe pizza)"
    assert payload["foods"][0]["decision_status"] == "controversial"
    assert payload["foods"][0]["recognition_reliability"] == "medium"


def test_unknown_without_candidate_is_still_sent_as_unknown_food():
    payload = build_nutrition_input(
        [
            {
                "detection_index": 11,
                "food_name": "unknown_food",
                "display_name": "Unknown food",
                "decision_status": "unknown",
                "confidence": 0.31,
                "estimated_area_cm2": 80.2,
                "volume": {"estimated_volume_cm3": 145.7},
            },
        ],
    )

    food = payload["foods"][0]
    assert food["food_name"] == "unknown_food"
    assert food["display_name"] == "Unknown food"
    assert food["decision_status"] == "unknown"
    assert food["recognition_confidence"] == 0.31
    assert food["candidate_labels"] == []
    assert food["include_in_total"] is True


def test_unknown_food_name_is_skipped():
    payload = build_nutrition_input([
        {
            "detection_index": 4,
            "food_name": "unknown_food",
            "decision_status": "classified",
            "confidence": 0.9,
        },
    ])

    assert payload["foods"] == []
    assert payload["skipped_items"][0]["reason"] == "missing_valid_food_name"


def test_nested_volume_and_weight_are_read():
    payload = build_nutrition_input([
        {
            "detection_index": 5,
            "food_name": "pizza",
            "decision_status": "classified",
            "confidence": 0.9,
            "volume": {"estimated_volume_cm3": 120},
            "weight": {"estimated_weight_g": 95},
        },
    ])

    food = payload["foods"][0]
    assert food["volume_cm3"] == 120
    assert food["estimated_weight_g"] == 95


def test_volume_timeout_payload_is_preserved_without_zero_volume():
    payload = build_nutrition_input([
        {
            "detection_index": 7,
            "food_name": "pizza",
            "decision_status": "classified",
            "confidence": 0.9,
            "area": {"estimated_area_cm2": 86.52},
            "volume": {
                "status": "timeout",
                "estimated_volume_cm3": None,
                "volume_min_cm3": None,
                "volume_max_cm3": None,
                "confidence": 0,
                "error": {"code": "volume_estimation_timeout"},
            },
        },
    ])

    food = payload["foods"][0]
    assert food["estimated_area_cm2"] == 86.52
    assert food["volume_cm3"] is None
    assert food["volume_min_cm3"] is None
    assert food["volume_max_cm3"] is None
    assert food["volume_confidence"] == 0.0
    assert food["volume_status"] == "timeout"
    assert food["volume_error_code"] == "volume_estimation_timeout"


def test_succeeded_volume_bounds_and_confidence_are_preserved():
    payload = build_nutrition_input([
        {
            "detection_index": 8,
            "food_name": "ramen",
            "decision_status": "classified",
            "confidence": 0.91,
            "estimated_area_cm2": 120.5,
            "volume": {
                "status": "succeeded",
                "estimated_volume_cm3": 300,
                "volume_min_cm3": 240,
                "volume_max_cm3": 390,
                "confidence": 0.62,
            },
        },
    ])

    food = payload["foods"][0]
    assert food["estimated_area_cm2"] == 120.5
    assert food["volume_cm3"] == 300
    assert food["volume_min_cm3"] == 240
    assert food["volume_max_cm3"] == 390
    assert food["volume_confidence"] == 0.62
    assert food["volume_status"] == "succeeded"


def test_area_method_and_fallback_assumption_are_preserved():
    payload = build_nutrition_input([
        {
            "detection_index": 9,
            "food_name": "pizza",
            "decision_status": "classified",
            "confidence": 0.91,
            "area": {
                "status": "succeeded_with_fallback",
                "estimated_area_cm2": 93.5,
                "method": "full_image_scale_fallback",
            },
        },
    ])

    food = payload["foods"][0]
    assert food["estimated_area_cm2"] == 93.5
    assert food["area_status"] == "succeeded_with_fallback"
    assert food["area_method"] == "full_image_scale_fallback"
    assert food["assumptions"] == ["area was estimated with full-image fallback"]


def test_low_confidence_is_included_with_low_reliability():
    payload = build_nutrition_input([
        {
            "detection_index": 6,
            "food_name": "pizza",
            "decision_status": "classified",
            "confidence": 0.2,
        },
    ])

    assert payload["foods"][0]["food_name"] == "pizza"
    assert payload["foods"][0]["recognition_reliability"] == "low"
