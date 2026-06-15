from pathlib import Path

from PIL import Image

from app.pipeline.stages.crop_stage import CropStage


def test_crop_stage_sanitizes_job_id_and_keeps_output_inside_base_dir(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (20, 20), "white").save(image_path)
    base_dir = tmp_path / "crops"

    result = CropStage(
        base_crop_dir=str(base_dir),
        min_crop_size=1,
        min_crop_area_ratio=0,
    ).run(
        image_path=str(image_path),
        detections=[{"bbox": [1, 1, 10, 10], "label": "food", "class_id": 0, "confidence": 0.9}],
        job_id="../outside/secret",
    )

    crop_path = Path(result["crops"][0]["crop_path"]).resolve()
    assert base_dir.resolve() in crop_path.parents
    assert ".." not in crop_path.relative_to(base_dir.resolve()).parts
