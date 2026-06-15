from pathlib import Path

import pytest

from app.models.adapters.depth import DepthAnythingV2MetricHypersimAdapter
from app.utils.paths import resolve_project_path


pytestmark = pytest.mark.real_model


def test_real_depth_model_loads_and_predicts_metric_depth():
    model_path = Path(resolve_project_path("models/depth/depth_anything_v2_metric_hypersim_vits.pth"))
    image_path = Path(resolve_project_path("data/uploads/2026-05-23/07287f39-65f9-43aa-8b82-e80720aff558.jpg"))
    if not model_path.exists():
        pytest.skip(f"real depth model not provided: {model_path}")
    if not image_path.exists():
        pytest.skip(f"real smoke test image not available: {image_path}")

    adapter = DepthAnythingV2MetricHypersimAdapter(
        model_path,
        "depth_anything_v2_metric_hypersim",
        "cpu",
        encoder="vits",
        input_size=518,
        max_depth_m=20.0,
    )
    prediction = adapter.predict(image_path)
    values = [value for row in prediction.depth_map for value in row]

    assert prediction.is_metric_depth is True
    assert prediction.unit == "meter"
    assert prediction.depth_width > 0
    assert prediction.depth_height > 0
    assert min(values) != max(values)
    assert prediction.inference_ms > 0
