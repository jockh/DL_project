from __future__ import annotations

from pathlib import Path
from time import sleep

from PIL import Image

from app.config import VolumeSettings
from app.pipeline.stages.parallel_analysis_stage import ParallelAnalysisStage
from app.schemas.plate import PlateSizeInput


def settings(timeout_seconds: float = 1.0) -> VolumeSettings:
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


class MutatingVolumePipeline:
    def run(self, **kwargs):
        crops = kwargs["crops"]
        crops[0]["crop_path"] = "mutated-by-volume"
        return {
            "status": "succeeded",
            "plate_estimation": {"status": "succeeded"},
            "summary": {"status": "succeeded"},
            "updates": [
                {
                    "detection_index": crops[0]["crop_index"],
                    "volume": {
                        "status": "succeeded",
                        "estimated_volume_cm3": 10,
                        "confidence": 0.5,
                        "error": None,
                    },
                },
            ],
        }


class SlowVolumePipeline:
    def run(self, **kwargs):
        sleep(1.0)
        return {
            "status": "succeeded",
            "updates": [
                {
                    "detection_index": kwargs["crops"][0]["crop_index"],
                    "volume": {
                        "status": "succeeded",
                        "estimated_volume_cm3": 999,
                        "confidence": 1,
                    },
                },
            ],
        }


def classification_result(index: int = 0):
    return {
        "classification_result": {"classifications": []},
        "review_result": None,
        "all_detections": [{"detection_index": index, "crop_path_seen": "original"}],
        "user_visible_detections": [{"detection_index": index, "crop_path_seen": "original"}],
    }


def test_parallel_stage_passes_branch_local_copies(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    crop_result = {"crops": [{"crop_index": 3, "crop_path": "original"}]}

    result = ParallelAnalysisStage(
        volume_pipeline=MutatingVolumePipeline(),
        settings=settings(),
    ).run(
        image_path=image_path,
        job_id="job-1",
        image_width=4,
        image_height=4,
        crop_result=crop_result,
        classification_branch=lambda: classification_result(3),
        plate_input=PlateSizeInput(size_option="medium"),
    )

    assert crop_result["crops"][0]["crop_path"] == "original"
    assert result["user_visible_detections"][0]["crop_path_seen"] == "original"
    assert result["user_visible_detections"][0]["estimated_volume_cm3"] == 10


def test_late_timeout_result_is_not_merged(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)

    result = ParallelAnalysisStage(
        volume_pipeline=SlowVolumePipeline(),
        settings=settings(timeout_seconds=0.01),
    ).run(
        image_path=image_path,
        job_id="job-timeout",
        image_width=4,
        image_height=4,
        crop_result={"crops": [{"crop_index": 0}]},
        classification_branch=lambda: classification_result(0),
        plate_input=PlateSizeInput(size_option="medium"),
    )

    detection = result["user_visible_detections"][0]
    assert result["parallel_analysis"]["volume_status"] == "timeout"
    assert detection["volume"]["status"] == "timeout"
    assert detection["estimated_volume_cm3"] is None
