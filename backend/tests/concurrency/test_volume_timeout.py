from __future__ import annotations

from pathlib import Path
from time import perf_counter, sleep

from PIL import Image

from app.config import VolumeSettings
from app.pipeline.stages.parallel_analysis_stage import ParallelAnalysisStage
from app.schemas.plate import PlateSizeInput


class VerySlowVolumePipeline:
    def run(self, **kwargs):
        sleep(1.0)
        return {"status": "succeeded", "updates": []}


def test_timeout_does_not_wait_for_threadpool_context_manager_shutdown(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (4, 4), "white").save(image_path)
    settings = VolumeSettings(
        volume_estimation_enabled=True,
        volume_timeout_seconds=0.02,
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

    started = perf_counter()
    result = ParallelAnalysisStage(
        volume_pipeline=VerySlowVolumePipeline(),
        settings=settings,
    ).run(
        image_path=image_path,
        job_id="job-timeout",
        image_width=4,
        image_height=4,
        crop_result={"crops": [{"crop_index": 0}]},
        classification_branch=lambda: {
            "classification_result": {"classifications": []},
            "review_result": None,
            "all_detections": [{"detection_index": 0}],
            "user_visible_detections": [{"detection_index": 0}],
        },
        plate_input=PlateSizeInput(size_option="medium"),
    )
    elapsed = perf_counter() - started

    assert elapsed < 0.5
    assert result["parallel_analysis"]["volume_status"] == "timeout"
