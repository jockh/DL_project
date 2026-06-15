import pytest

from app.config import NutritionSettings
from pydantic import ValidationError

from app.schemas.nutrition import MealAdvice, NutritionItemEstimate, NutritionResult, NutritionTotals
from app.services.openai_nutrition_service import OpenAINutritionService, validation_issues
from app.utils.exceptions import NutritionParseError


def _settings():
    return NutritionSettings(
        openai_api_key="test-key",
        openai_nutrition_model="test-model",
        nutrition_enabled=True,
        nutrition_include_uncertain=False,
        nutrition_min_confidence=0.7,
        nutrition_timeout_seconds=60,
    )


def _item(index: int, include_in_total: bool = True):
    return NutritionItemEstimate(
        detection_index=index,
        food_name="pizza",
        display_name_zh="披薩",
        decision_status="classified",
        recognition_reliability="high",
        portion_basis="standard_portion_estimate",
        estimated_volume_cm3=None,
        estimated_weight_g=150,
        calories_kcal=390,
        calories_min_kcal=500,
        calories_max_kcal=300,
        protein_g=16,
        fat_g=15,
        carbohydrate_g=48,
        nutrition_confidence=0.7,
        assumptions=[],
        include_in_total=include_in_total,
        exclusion_reason=None,
    )


def _result(items):
    return NutritionResult(
        items=items,
        totals=NutritionTotals(),
        meal_advice=MealAdvice(meal_summary="測試", nutritional_summary="測試"),
    )


def _input_foods():
    return [
        {
            "detection_index": 0,
            "food_name": "pizza",
            "decision_status": "classified",
            "include_in_total": True,
        },
        {
            "detection_index": 1,
            "food_name": "fries",
            "decision_status": "classified",
            "include_in_total": False,
            "exclusion_reason": "large_overlapping_detection",
        },
    ]


def test_include_in_total_false_is_excluded_from_totals():
    service = OpenAINutritionService(settings=_settings(), client=object())
    result = service._postprocess_result(_result([_item(0), _item(1)]), _input_foods())

    assert result.totals.included_item_count == 1
    assert result.totals.excluded_item_count == 1
    assert result.totals.calories_kcal == 390
    assert result.items[1].include_in_total is False


def test_missing_detection_index_raises_parse_error():
    service = OpenAINutritionService(settings=_settings(), client=object())

    with pytest.raises(NutritionParseError):
        service._postprocess_result(_result([_item(0)]), _input_foods())


def test_extra_detection_index_raises_parse_error():
    service = OpenAINutritionService(settings=_settings(), client=object())

    with pytest.raises(NutritionParseError):
        service._postprocess_result(_result([_item(0), _item(1), _item(2)]), _input_foods())


def test_duplicate_detection_index_raises_parse_error():
    service = OpenAINutritionService(settings=_settings(), client=object())

    with pytest.raises(NutritionParseError):
        service._postprocess_result(_result([_item(0), _item(0)]), _input_foods())


def test_calorie_range_is_sorted_and_negative_values_are_clamped():
    item = NutritionItemEstimate(
        detection_index=0,
        food_name="pizza",
        display_name_zh="披薩",
        decision_status="classified",
        recognition_reliability="high",
        portion_basis="standard_portion_estimate",
        estimated_volume_cm3=None,
        estimated_weight_g=-10,
        calories_kcal=390,
        calories_min_kcal=500,
        calories_max_kcal=300,
        protein_g=-1,
        fat_g=15,
        carbohydrate_g=48,
        nutrition_confidence=0.7,
        assumptions=[],
    )

    assert item.estimated_weight_g == 0
    assert item.protein_g == 0
    assert item.calories_min_kcal <= item.calories_kcal <= item.calories_max_kcal


def test_nan_and_inf_values_are_not_persisted_as_numbers():
    item = NutritionItemEstimate(
        detection_index=0,
        food_name="pizza",
        display_name_zh="pizza",
        decision_status="classified",
        recognition_reliability="high",
        portion_basis="standard_portion_estimate",
        estimated_volume_cm3=float("inf"),
        estimated_weight_g=float("nan"),
        calories_kcal=390,
        calories_min_kcal=300,
        calories_max_kcal=500,
        protein_g=16,
        fat_g=15,
        carbohydrate_g=48,
        nutrition_confidence=float("nan"),
        assumptions=[],
    )

    assert item.estimated_volume_cm3 is None
    assert item.estimated_weight_g == 0
    assert item.nutrition_confidence == 0


def test_python_totals_include_weight_and_exclude_marked_items():
    service = OpenAINutritionService(settings=_settings(), client=object())
    result = service._postprocess_result(_result([_item(0), _item(1, include_in_total=False)]), _input_foods())

    assert result.totals.estimated_weight_g == 150
    assert result.totals.calories_kcal == 390
    assert result.totals.excluded_item_count == 1


def test_postprocess_requires_all_uncertain_input_indices_and_preserves_status():
    service = OpenAINutritionService(settings=_settings(), client=object())
    input_foods = [
        {
            "detection_index": 10,
            "food_name": "pizza",
            "decision_status": "controversial",
            "include_in_total": True,
        },
        {
            "detection_index": 11,
            "food_name": "unknown_food",
            "decision_status": "unknown",
            "include_in_total": True,
        },
    ]
    result = service._postprocess_result(
        _result([
            NutritionItemEstimate(
                detection_index=10,
                food_name="wrong",
                display_name_zh="pizza",
                decision_status="classified",
                recognition_reliability="medium",
                portion_basis="typical_portion",
                estimated_weight_g=150,
                calories_kcal=390,
                calories_min_kcal=280,
                calories_max_kcal=540,
                protein_g=16,
                fat_g=17,
                carbohydrate_g=49,
                nutrition_confidence=0.52,
                assumptions=["uncertain candidate"],
                include_in_total=True,
            ),
            NutritionItemEstimate(
                detection_index=11,
                food_name="wrong",
                display_name_zh="unknown food",
                decision_status="classified",
                recognition_reliability="low",
                portion_basis="typical_portion",
                estimated_weight_g=120,
                calories_kcal=220,
                calories_min_kcal=100,
                calories_max_kcal=420,
                protein_g=8,
                fat_g=9,
                carbohydrate_g=25,
                nutrition_confidence=0.25,
                assumptions=["unknown visible food"],
                include_in_total=True,
            ),
        ]),
        input_foods,
    )

    assert [item.detection_index for item in result.items] == [10, 11]
    assert result.items[0].food_name == "pizza"
    assert result.items[0].decision_status == "controversial"
    assert result.items[1].food_name == "unknown_food"
    assert result.items[1].decision_status == "unknown"
    assert result.totals.included_item_count == 2


def test_old_portion_basis_aliases_are_normalized():
    item = _item(0)

    assert item.portion_basis == "typical_portion"


def test_extra_fields_are_rejected_with_safe_validation_issues():
    with pytest.raises(ValidationError) as exc_info:
        NutritionItemEstimate.model_validate({
            "detection_index": 0,
            "food_name": "fried_rice",
            "display_name_zh": "炒飯",
            "decision_status": "classified",
            "recognition_reliability": "high",
            "portion_basis": "volume_and_density",
            "estimated_weight_g": 180,
            "calories_kcal": 320,
            "calories_min_kcal": 260,
            "calories_max_kcal": 390,
            "protein_g": 9,
            "fat_g": 11,
            "carbohydrate_g": 48,
            "nutrition_confidence": 0.72,
            "assumptions": [],
            "unexpected": "nope",
        })

    issues = validation_issues(exc_info.value)
    assert issues[0]["location"] == "unexpected"
    assert issues[0]["type"] == "extra_forbidden"


def test_invalid_enum_reports_location_type_and_message():
    with pytest.raises(ValidationError) as exc_info:
        NutritionItemEstimate.model_validate({
            "detection_index": 0,
            "food_name": "fried_rice",
            "display_name_zh": "炒飯",
            "decision_status": "classified",
            "recognition_reliability": "very_high",
            "portion_basis": "volume_and_density",
            "estimated_weight_g": 180,
            "calories_kcal": 320,
            "calories_min_kcal": 260,
            "calories_max_kcal": 390,
            "protein_g": 9,
            "fat_g": 11,
            "carbohydrate_g": 48,
            "nutrition_confidence": 0.72,
            "assumptions": [],
        })

    issue = validation_issues(exc_info.value)[0]
    assert issue["location"] == "recognition_reliability"
    assert issue["type"] == "literal_error"
    assert "Input should be" in issue["message"]
