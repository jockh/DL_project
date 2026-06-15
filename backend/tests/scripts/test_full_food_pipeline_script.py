from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "test_full_food_pipeline.py"
SPEC = importlib.util.spec_from_file_location("test_full_food_pipeline_script", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(module)


def test_build_stage_report_keeps_required_counts():
    report = module.build_stage_report(
        {
            "detect": {"status": "success", "latency_ms": 1},
            "detection_deduplication": {
                "status": "succeeded",
                "input_count": 5,
                "kept_count": 3,
                "removed_count": 2,
                "latency_ms": 2,
            },
            "crop": {"status": "success", "latency_ms": 3},
            "classification": {"status": "success", "latency_ms": 4},
            "review": {"status": "success", "latency_ms": 5},
            "parallel_analysis": {"status": "succeeded", "latency_ms": 6},
            "volume": {"status": "succeeded_with_correction", "latency_ms": 7},
            "nutrition_input": {"status": "succeeded", "duration_ms": 8},
            "nutrition": {"status": "succeeded", "duration_ms": 9},
            "meal_history": {"status": "succeeded", "duration_ms": 10},
        },
    )

    assert report["missing"] == []
    assert report["failed"] == []
    assert report["detection_deduplication"]["input_count"] == 5
    assert report["detection_deduplication"]["output_count"] == 3
    assert report["detection_deduplication"]["removed_count"] == 2


def test_validate_nutrition_reports_real_failures():
    output = {"errors": []}
    module.validate_nutrition(
        {
            "status": "failed",
            "provider": "openai",
            "request_count": 0,
            "has_items": False,
            "has_totals": False,
            "has_meal_advice": False,
        },
        {"status": "skipped"},
        output,
    )

    assert any("nutrition status" in error for error in output["errors"])
    assert any("request_count" in error for error in output["errors"])
    assert any("nutrition_storage" in error for error in output["errors"])


def test_summarize_nutrition_preserves_detection_index_mapping():
    summary = module.summarize_nutrition(
        {
            "status": "succeeded",
            "provider": "openai",
            "request_count": 1,
            "items": [{"detection_index": 4, "food_name": "pizza"}],
            "totals": {"calories_kcal": 390},
            "meal_advice": {"meal_summary": "ok"},
        },
        [{"detection_index": 4}],
    )

    assert summary["nutrition_detection_indices"] == [4]
    assert summary["detection_indices"] == [4]
    assert summary["has_totals"] is True
    assert summary["has_meal_advice"] is True
