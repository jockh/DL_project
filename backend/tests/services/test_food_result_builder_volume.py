from app.services.food_result_builder import build_user_food_result


def test_food_result_builder_exposes_plate_and_volume_blocks():
    result = build_user_food_result(
        job_id="job-1",
        user_id="user-1",
        image_id="image-1",
        inference_result={
            "summary": {
                "nutrition": {"status": "succeeded"},
            },
            "nutrition": {
                "status": "succeeded",
                "provider": "openai",
                "model": "test-model",
                "request_count": 1,
                "items": [{"detection_index": 0}],
                "totals": {
                    "estimated_weight_g": 150,
                    "calories_kcal": 390,
                    "calories_min_kcal": 320,
                    "calories_max_kcal": 470,
                    "protein_g": 16,
                    "fat_g": 15,
                    "carbohydrate_g": 48,
                },
                "meal_advice": {"meal_summary": "test"},
                "warnings": [],
                "error": None,
                "debug_prompt": "must not leak",
            },
            "plate_input": {
                "size_option": "medium",
                "diameter_cm": 24.0,
                "source": "user",
            },
            "plate_estimation": {"status": "succeeded", "diameter_cm": 24.0},
            "volume_estimation": {"status": "succeeded", "successful_count": 1},
            "parallel_analysis": {
                "status": "succeeded",
                "volume_status": "succeeded",
            },
            "nutrition_storage": {
                "status": "succeeded",
                "meal_id": "meal-1",
                "item_count": 1,
                "error": None,
            },
            "detections": [
                {
                    "detection_index": 0,
                    "bbox": [1, 2, 3, 4],
                    "detection_confidence": 0.8,
                    "classification": {
                        "food_name": "pizza",
                        "confidence": 0.9,
                        "top_k": [],
                    },
                    "decision": {"decision_status": "classified"},
                    "crop": {
                        "has_crop": True,
                        "crop_id": "crop_000",
                        "crop_path": "data/temp/crops/job/crop_000.jpg",
                        "crop_width": 20,
                        "crop_height": 10,
                        "crop_area_percent": 12.5,
                        "source_x1": 1,
                        "source_y1": 2,
                        "source_x2": 21,
                        "source_y2": 12,
                    },
                    "segmentation": {
                        "status": "succeeded",
                        "food_mask_percent": 45.0,
                        "confidence": 0.8,
                        "_food_mask_original": [[1]],
                    },
                    "area": {
                        "status": "succeeded",
                        "estimated_area_cm2": 86.5,
                    },
                    "depth": {
                        "status": "succeeded",
                        "height_mean_cm": 2.1,
                    },
                    "volume": {
                        "status": "succeeded",
                        "estimated_volume_cm3": 181.65,
                        "volume_min_cm3": 140,
                        "volume_max_cm3": 230,
                        "confidence": 0.61,
                    },
                    "estimated_area_cm2": 86.5,
                    "estimated_volume_cm3": 181.65,
                    "volume_status": "succeeded",
                    "volume_confidence": 0.61,
                    "include_in_total": True,
                },
            ],
        },
    )

    item = result["items"][0]
    assert result["summary"]["plate_input"]["diameter_cm"] == 24.0
    assert result["summary"]["nutrition"]["status"] == "succeeded"
    assert result["nutrition"]["status"] == "succeeded"
    assert result["nutrition"]["totals"]["calories_kcal"] == 390
    assert result["nutrition"]["meal_advice"]["meal_summary"] == "test"
    assert "debug_prompt" not in result["nutrition"]
    assert result["nutrition_storage"]["status"] == "succeeded"
    assert result["summary"]["nutrition_storage"]["meal_id"] == "meal-1"
    assert result["summary"]["plate_estimation"]["status"] == "succeeded"
    assert result["summary"]["volume_estimation"]["successful_count"] == 1
    assert result["summary"]["parallel_analysis"]["volume_status"] == "succeeded"
    assert item["crop"]["crop_area_percent"] == 12.5
    assert item["segmentation"]["food_mask_percent"] == 45.0
    assert "_food_mask_original" not in item["segmentation"]
    assert item["area"]["estimated_area_cm2"] == 86.5
    assert item["depth"]["height_mean_cm"] == 2.1
    assert item["volume"]["estimated_volume_cm3"] == 181.65
