from __future__ import annotations

from pathlib import Path
from time import sleep

import pytest
from PIL import Image
from pydantic import ValidationError

from app.config import VolumeSettings
from app.models.adapters.base import (
    DepthPrediction,
    FoodSegmentationPrediction,
    PlateSegmentationPrediction,
)
from app.pipeline.stages.crop_stage import CropStage
from app.pipeline.stages.parallel_analysis_stage import ParallelAnalysisStage
from app.pipeline.stages.volume_pipeline import VolumePipeline
from app.schemas.plate import PlateSizeInput, default_plate_input
from app.services.depth_estimation_service import estimate_depth_features
from app.services.area_estimation_service import estimate_food_area, estimate_plate_area
from app.services.mask_alignment_service import align_crop_mask_to_original, resize_mask_nearest
from app.services.volume_estimation_service import estimate_volume


def volume_settings(timeout_seconds: int = 30) -> VolumeSettings:
    return VolumeSettings(
        volume_estimation_enabled=True,
        volume_timeout_seconds=timeout_seconds,
        food_seg_model_path="missing-food.pt",
        plate_seg_model_path="missing-plate.pt",
        depth_model_path="missing-depth.pt",
        food_seg_model_type="ultralytics",
        plate_seg_model_type="ultralytics",
        depth_model_type="depth_anything",
        volume_device="cpu",
        volume_model_lazy_load=True,
        volume_max_workers=1,
        volume_gpu_serialize=True,
    )


def test_plate_input_presets_and_custom_validation():
    assert default_plate_input().diameter_cm == 24.0
    assert default_plate_input().source == "default"
    assert PlateSizeInput(size_option="small").diameter_cm == 18.0
    assert PlateSizeInput(size_option="large", diameter_cm=24).diameter_cm == 28.0
    assert PlateSizeInput(size_option="custom", diameter_cm=31.5).diameter_cm == 31.5

    with pytest.raises(ValidationError):
        PlateSizeInput(size_option="custom")
    with pytest.raises(ValidationError):
        PlateSizeInput(size_option="custom", diameter_cm=8)


def test_crop_stage_adds_area_and_source_coordinates(tmp_path: Path):
    image_path = tmp_path / "food.jpg"
    Image.new("RGB", (100, 100), "white").save(image_path)
    stage = CropStage(
        base_crop_dir=str(tmp_path / "crops"),
        padding_ratio=0.1,
        min_crop_size=1,
        min_crop_area_ratio=0,
    )

    result = stage.run(
        image_path=str(image_path),
        detections=[{"bbox": [20, 30, 40, 50], "label": "food", "class_id": 0, "confidence": 0.9}],
        job_id="job-1",
    )

    crop = result["crops"][0]
    assert crop["source_x1"] == 18
    assert crop["source_y1"] == 28
    assert crop["source_x2"] == 42
    assert crop["source_y2"] == 52
    assert crop["crop_area_pixels"] == 576
    assert crop["original_image_area_pixels"] == 10000
    assert crop["crop_area_ratio"] == 0.0576
    assert crop["crop_area_percent"] == 5.76


def test_mask_resize_alignment_and_area_estimation():
    resized = resize_mask_nearest([[1, 0], [0, 1]], 4, 4)
    assert resized[0][:2] == [1, 1]
    assert resized[3][3] == 1

    aligned = align_crop_mask_to_original(
        crop_mask=[[1, 1], [0, 1]],
        crop={"source_x1": 1, "source_y1": 1, "source_x2": 3, "source_y2": 3},
        image_width=4,
        image_height=4,
    )
    assert aligned[1][1] == 1
    assert aligned[2][1] == 0
    assert aligned[2][2] == 1

    plate = estimate_plate_area(diameter_cm=24, plate_pixel_count=16)
    area = estimate_food_area(
        food_mask_original=aligned,
        plate_mask=[[1, 1, 1, 1] for _ in range(4)],
        plate_real_area_cm2=plate["real_area_cm2"],
        plate_pixel_count=16,
        confidence=0.8,
    )
    assert area["status"] == "succeeded"
    assert area["food_pixel_count_inside_plate"] == 3
    assert area["estimated_area_cm2"] == pytest.approx(84.823, abs=0.001)


def test_area_uses_full_image_fallback_when_plate_is_smaller_than_food():
    area = estimate_food_area(
        food_mask_original=[
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        plate_mask=[
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        plate_real_area_cm2=452.389,
        plate_pixel_count=1,
        plate_diameter_cm=24,
        confidence=0.9,
    )

    assert area["status"] == "succeeded_with_fallback"
    assert area["method"] == "full_image_scale_fallback"
    assert area["fallback_reason"] == "plate_smaller_than_food"
    assert area["estimated_full_image_width_cm"] == 43.2
    assert area["estimated_full_image_area_cm2"] == pytest.approx(1866.24)
    assert area["estimated_area_cm2"] == pytest.approx(933.12)
    assert area["confidence"] == 0.35
    assert area["warnings"]


def test_volume_formula_uses_area_and_depth():
    volume = estimate_volume(
        area={"status": "succeeded", "estimated_area_cm2": 50},
        depth={
            "status": "succeeded",
            "is_metric_depth": True,
            "depth_unit": "meter",
            "height_mean_cm": 2,
            "confidence": 0.7,
        },
        segmentation_confidence=0.9,
        plate_confidence=0.8,
    )
    assert volume["estimated_volume_cm3"] == 100
    assert volume["volume_min_cm3"] <= volume["estimated_volume_cm3"] <= volume["volume_max_cm3"]
    assert volume["confidence"] == 0.7


def test_volume_accepts_area_fallback_result():
    volume = estimate_volume(
        area={
            "status": "succeeded_with_fallback",
            "estimated_area_cm2": 40,
            "method": "full_image_scale_fallback",
            "warnings": ["fallback used"],
        },
        depth={
            "status": "succeeded",
            "is_metric_depth": True,
            "depth_unit": "meter",
            "height_mean_cm": 1.5,
            "confidence": 0.6,
        },
        segmentation_confidence=0.9,
        plate_confidence=0.8,
    )

    assert volume["status"] == "succeeded"
    assert volume["estimated_volume_cm3"] == 60
    assert volume["area_method"] == "full_image_scale_fallback"
    assert volume["warnings"] == ["fallback used"]


def test_volume_rejects_relative_depth_as_unavailable():
    volume = estimate_volume(
        area={"status": "succeeded", "estimated_area_cm2": 50},
        depth={
            "status": "succeeded",
            "is_metric_depth": False,
            "depth_unit": "relative",
            "height_mean_cm": 2,
            "confidence": 0.7,
        },
        segmentation_confidence=0.9,
        plate_confidence=0.8,
    )

    assert volume["status"] == "unavailable"
    assert volume["estimated_volume_cm3"] is None
    assert volume["error"]["code"] == "metric_depth_unavailable"


def test_volume_uses_pixel_area_and_height_sum_when_available():
    volume = estimate_volume(
        area={
            "status": "succeeded",
            "estimated_area_cm2": 8,
            "pixel_area_cm2": 2,
        },
        depth={
            "status": "succeeded",
            "is_metric_depth": True,
            "depth_unit": "meter",
            "height_sum_cm": 12,
            "height_mean_cm": 3,
            "confidence": 0.8,
        },
        segmentation_confidence=0.9,
        plate_confidence=0.8,
    )

    assert volume["estimated_volume_cm3"] == 24
    assert volume["method"] == "metric_depth_mask_integration"


def test_depth_height_overflow_correction_and_volume_formula():
    depth = estimate_depth_features(
        depth_map=[
            [0.97, 0.75],
            [1.01, 0.90],
            [1.00, 1.00],
            [1.00, 1.00],
        ],
        food_mask=[
            [1, 1],
            [1, 1],
            [0, 0],
            [0, 0],
        ],
        plate_visible_mask=[
            [0, 0],
            [0, 0],
            [1, 1],
            [1, 1],
        ],
        depth_direction="farther_is_larger",
        is_metric_depth=True,
        unit="meter",
        confidence=0.9,
        food_height_max_m=0.20,
        food_height_overflow_fallback_m=0.05,
    )
    volume = estimate_volume(
        area={"status": "succeeded", "estimated_area_cm2": 8, "pixel_area_cm2": 2},
        depth=depth,
        segmentation_confidence=0.9,
        plate_confidence=0.9,
    )

    assert depth["status"] == "succeeded_with_correction"
    assert depth["overflow_pixel_count"] == 1
    assert depth["negative_height_pixel_count"] == 1
    assert depth["height_sum_cm"] == pytest.approx(18.5)
    assert volume["estimated_volume_cm3"] == 37
    assert volume["status"] == "succeeded_with_correction"
    assert volume["method"] == "metric_depth_with_multiple_height_corrections"


def test_depth_minimum_height_correction_matches_hand_calculation():
    depth = estimate_depth_features(
        depth_map=[
            [1.02, 1.00, 0.997, 0.99],
            [0.80, 0.799, float("nan"), float("inf")],
            [1.00, 1.00, 1.00, 1.00],
        ],
        food_mask=[
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
        ],
        plate_visible_mask=[
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 1, 1],
        ],
        depth_direction="farther_is_larger",
        is_metric_depth=True,
        unit="meter",
        confidence=0.9,
        food_height_min_m=0.005,
        food_height_max_m=0.20,
        food_height_overflow_fallback_m=0.05,
    )
    volume = estimate_volume(
        area={"status": "succeeded", "estimated_area_cm2": 12, "pixel_area_cm2": 2},
        depth=depth,
        segmentation_confidence=0.9,
        plate_confidence=0.9,
    )

    assert depth["status"] == "succeeded_with_correction"
    assert depth["minimum_corrected_pixel_count"] == 3
    assert depth["overflow_pixel_count"] == 1
    assert depth["invalid_pixel_count"] == 2
    assert depth["height_min_cm"] == 0.5
    assert depth["height_sum_cm"] == pytest.approx(27.5)
    assert volume["estimated_volume_cm3"] == 55
    assert volume["method"] == "metric_depth_with_multiple_height_corrections"


class FakeFoodSeg:
    def predict(self, image_path: Path) -> FoodSegmentationPrediction:
        return FoodSegmentationPrediction(
            mask=[[1, 1], [1, 1]],
            mask_width=2,
            mask_height=2,
            food_pixel_count=4,
            confidence=0.9,
            inference_ms=1.0,
        )


class FakePlateSeg:
    def predict(self, image_path: Path) -> PlateSegmentationPrediction:
        return PlateSegmentationPrediction(
            mask=[[1, 1, 1, 1] for _ in range(4)],
            mask_width=4,
            mask_height=4,
            plate_pixel_count=16,
            confidence=0.8,
            inference_ms=1.0,
        )


class EmptyPlateSeg:
    def predict(self, image_path: Path) -> PlateSegmentationPrediction:
        return PlateSegmentationPrediction(
            mask=[[0, 0], [0, 0]],
            mask_width=2,
            mask_height=2,
            plate_pixel_count=0,
            confidence=0.4,
            inference_ms=1.0,
        )


class FakeDepth:
    def predict(self, image_path: Path) -> DepthPrediction:
        return DepthPrediction(
            depth_map=[
                [0.98, 0.98, 1.0, 1.0],
                [0.98, 0.98, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
            ],
            depth_width=4,
            depth_height=4,
            is_metric_depth=True,
            unit="meter",
            confidence=0.7,
            inference_ms=1.0,
        )


class FakeRegistry:
    def get_food_segmentation_model(self):
        return FakeFoodSeg()

    def get_plate_segmentation_model(self):
        return FakePlateSeg()

    def get_depth_model(self):
        return FakeDepth()


class EmptyPlateRegistry(FakeRegistry):
    def get_plate_segmentation_model(self):
        return EmptyPlateSeg()


def test_volume_pipeline_with_fake_models_succeeds(tmp_path: Path):
    image_path = tmp_path / "food.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    crop_path = tmp_path / "crop.jpg"
    Image.new("RGB", (2, 2), "white").save(crop_path)
    pipeline = VolumePipeline(settings=volume_settings(), registry=FakeRegistry())

    result = pipeline.run(
        image_path=image_path,
        job_id="job-fake",
        crops=[{
            "crop_index": 0,
            "crop_path": str(crop_path),
            "crop_width": 2,
            "crop_height": 2,
            "source_x1": 0,
            "source_y1": 0,
            "source_x2": 2,
            "source_y2": 2,
        }],
        image_width=4,
        image_height=4,
        plate_input=PlateSizeInput(size_option="medium", source="user"),
    )

    update = result["updates"][0]
    assert result["status"] == "succeeded"
    assert update["segmentation"]["status"] == "succeeded"
    assert update["area"]["estimated_area_cm2"] == pytest.approx(113.097, abs=0.001)
    assert update["volume"]["status"] == "succeeded"
    assert update["volume"]["estimated_volume_cm3"] > 0


def test_volume_pipeline_missing_model_paths_are_unavailable(tmp_path: Path):
    image_path = tmp_path / "food.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    crop_path = tmp_path / "crop.jpg"
    Image.new("RGB", (2, 2), "white").save(crop_path)

    result = VolumePipeline(settings=volume_settings()).run(
        image_path=image_path,
        job_id="job-missing-models",
        crops=[{
            "crop_index": 0,
            "crop_path": str(crop_path),
            "crop_width": 2,
            "crop_height": 2,
            "source_x1": 0,
            "source_y1": 0,
            "source_x2": 2,
            "source_y2": 2,
        }],
        image_width=4,
        image_height=4,
        plate_input=PlateSizeInput(size_option="medium"),
    )

    update = result["updates"][0]
    assert result["status"] == "unavailable"
    assert update["segmentation"]["status"] == "unavailable"
    assert update["segmentation"]["error"]["code"] == "model_not_found"
    assert update["volume"]["estimated_volume_cm3"] is None


def test_empty_plate_mask_fails_area_and_volume(tmp_path: Path):
    image_path = tmp_path / "food.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    crop_path = tmp_path / "crop.jpg"
    Image.new("RGB", (2, 2), "white").save(crop_path)

    result = VolumePipeline(settings=volume_settings(), registry=EmptyPlateRegistry()).run(
        image_path=image_path,
        job_id="job-empty-plate",
        crops=[{
            "crop_index": 0,
            "crop_path": str(crop_path),
            "crop_width": 2,
            "crop_height": 2,
            "source_x1": 0,
            "source_y1": 0,
            "source_x2": 2,
            "source_y2": 2,
        }],
        image_width=4,
        image_height=4,
        plate_input=PlateSizeInput(size_option="medium"),
    )

    update = result["updates"][0]
    assert result["status"] == "failed"
    assert result["plate_estimation"]["status"] == "failed"
    assert result["plate_estimation"]["error"]["code"] == "plate_not_detected"
    assert update["area"]["status"] == "failed"
    assert update["volume"]["status"] == "failed"
    assert update["volume"]["estimated_volume_cm3"] is None


def test_depth_features_filter_nan_inf_and_clamp_negative_height():
    depth = estimate_depth_features(
        depth_map=[
            [1.2, float("nan"), 1.0],
            [float("inf"), 1.0, 1.0],
            [1.0, 1.0, float("-inf")],
        ],
        food_mask=[
            [1, 1, 0],
            [1, 0, 0],
            [0, 0, 0],
        ],
        plate_visible_mask=[
            [0, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
        ],
        depth_direction="farther_is_larger",
        is_metric_depth=True,
        unit="meter",
        confidence=0.6,
    )

    assert depth["status"] == "succeeded_with_correction"
    assert depth["valid_depth_pixel_count"] == 1
    assert depth["height_mean_cm"] == 0.5
    assert depth["height_min_cm"] == 0.5
    assert depth["confidence"] == 0.6


class SlowVolumePipeline:
    def run(self, **kwargs):
        sleep(0.2)
        return {"status": "succeeded", "updates": []}


class BrokenVolumePipeline:
    def run(self, **kwargs):
        raise RuntimeError("volume boom")


def test_parallel_analysis_stage_times_out_volume_branch(tmp_path: Path):
    image_path = tmp_path / "food.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    stage = ParallelAnalysisStage(
        volume_pipeline=SlowVolumePipeline(),
        settings=volume_settings(timeout_seconds=0),
    )

    result = stage.run(
        image_path=image_path,
        job_id="job-timeout",
        image_width=4,
        image_height=4,
        crop_result={"crops": [{"crop_index": 2}]},
        plate_input=PlateSizeInput(size_option="medium"),
        classification_branch=lambda: {
            "classification_result": {"classifications": []},
            "review_result": None,
            "all_detections": [{"detection_index": 2}],
            "user_visible_detections": [{"detection_index": 2}],
        },
    )

    assert result["parallel_analysis"]["volume_status"] == "timeout"
    assert result["user_visible_detections"][0]["volume"]["status"] == "timeout"
    assert result["user_visible_detections"][0]["volume_error_code"] == "volume_estimation_timeout"


def test_parallel_analysis_stage_keeps_classification_when_volume_fails(tmp_path: Path):
    image_path = tmp_path / "food.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    stage = ParallelAnalysisStage(
        volume_pipeline=BrokenVolumePipeline(),
        settings=volume_settings(timeout_seconds=1),
    )

    result = stage.run(
        image_path=image_path,
        job_id="job-failed-volume",
        image_width=4,
        image_height=4,
        crop_result={"crops": [{"crop_index": 0}]},
        plate_input=PlateSizeInput(size_option="medium"),
        classification_branch=lambda: {
            "classification_result": {"classifications": []},
            "review_result": None,
            "all_detections": [{"detection_index": 0, "classification": {"food_name": "rice"}}],
            "user_visible_detections": [{"detection_index": 0, "classification": {"food_name": "rice"}}],
        },
    )

    assert result["user_visible_detections"][0]["classification"]["food_name"] == "rice"
    assert result["user_visible_detections"][0]["volume"]["status"] == "failed"
    assert result["user_visible_detections"][0]["volume_error_code"] == "unexpected_volume_error"
