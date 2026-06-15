from pathlib import Path

import pytest
from PIL import Image

from app.models.adapters.plate_segmentation import UltralyticsPlateSegmentationAdapter
from app.utils.paths import resolve_project_path


pytestmark = pytest.mark.real_model


def test_real_plate_model_loads_and_predicts_plate_mask():
    model_path = Path(resolve_project_path("models/segmentation/plate_seg.pt"))
    image_path = Path(resolve_project_path("data/uploads/2026-05-23/07287f39-65f9-43aa-8b82-e80720aff558.jpg"))
    if not model_path.exists():
        pytest.skip(f"real plate model not provided: {model_path}")
    if not image_path.exists():
        pytest.skip(f"real smoke test image not available: {image_path}")

    with Image.open(image_path) as image:
        width, height = image.size

    adapter = UltralyticsPlateSegmentationAdapter(
        model_path,
        "ultralytics",
        "cpu",
        class_id=1,
        confidence=0.50,
        iou=0.50,
    )
    prediction = adapter.predict(image_path)

    assert prediction.mask_width == width
    assert prediction.mask_height == height
    assert prediction.class_id == 1
    assert prediction.class_name == "plate"
    assert prediction.candidate_count > 0
    assert prediction.plate_pixel_count > 0
    assert prediction.plate_pixel_count <= width * height
    assert prediction.confidence > 0
