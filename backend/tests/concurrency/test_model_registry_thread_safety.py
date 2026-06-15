from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import app.models.model_registry as registry_module
from app.config import VolumeSettings
from app.models.model_registry import ModelRegistry


def test_model_registry_constructs_one_food_model_under_concurrency(monkeypatch):
    created = []

    class FakeAdapter:
        def __init__(self, model_path, model_type, device):
            created.append((model_path, model_type, device))

    monkeypatch.setattr(
        registry_module,
        "UltralyticsFoodSegmentationAdapter",
        FakeAdapter,
    )
    registry = ModelRegistry(
        settings=VolumeSettings(
            volume_estimation_enabled=True,
            volume_timeout_seconds=30,
            food_seg_model_path="models/food.pt",
            plate_seg_model_path="models/plate.pt",
            depth_model_path="models/depth.pt",
            food_seg_model_type="ultralytics",
            plate_seg_model_type="ultralytics",
            depth_model_type="depth_anything",
            volume_device="cpu",
            volume_model_lazy_load=True,
            volume_max_workers=1,
            volume_gpu_serialize=True,
        ),
    )

    with ThreadPoolExecutor(max_workers=20) as executor:
        models = list(executor.map(lambda _: registry.get_food_segmentation_model(), range(20)))

    assert len(created) == 1
    assert len({id(model) for model in models}) == 1
