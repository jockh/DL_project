from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from app.config import VolumeSettings, get_volume_settings
from app.exceptions.volume import UnsupportedVolumeModelType
from app.models.adapters.depth import DepthAnythingV2MetricHypersimAdapter
from app.models.adapters.food_segmentation import UltralyticsFoodSegmentationAdapter
from app.models.adapters.plate_segmentation import UltralyticsPlateSegmentationAdapter
from app.utils.paths import resolve_project_path


@dataclass
class ModelRegistry:
    """Thread-safe registry for lazily constructed volume model adapters."""

    settings: VolumeSettings | None = None
    food_model: Any | None = None
    plate_model: Any | None = None
    depth_model: Any | None = None

    def __post_init__(self) -> None:
        self.settings = self.settings or get_volume_settings()
        self._lock = Lock()

    def get_food_segmentation_model(self) -> Any:
        with self._lock:
            if self.food_model is None:
                if self.settings.food_seg_model_type != "ultralytics":
                    raise UnsupportedVolumeModelType(self.settings.food_seg_model_type)
                self.food_model = UltralyticsFoodSegmentationAdapter(
                    Path(resolve_project_path(self.settings.food_seg_model_path)),
                    self.settings.food_seg_model_type,
                    self.settings.volume_device,
                )
            return self.food_model

    def get_plate_segmentation_model(self) -> Any:
        with self._lock:
            if self.plate_model is None:
                if self.settings.plate_seg_model_type != "ultralytics":
                    raise UnsupportedVolumeModelType(self.settings.plate_seg_model_type)
                self.plate_model = UltralyticsPlateSegmentationAdapter(
                    Path(resolve_project_path(self.settings.plate_seg_model_path)),
                    self.settings.plate_seg_model_type,
                    self.settings.volume_device,
                    class_id=self.settings.plate_seg_class_id,
                    confidence=self.settings.plate_seg_confidence,
                    iou=self.settings.plate_seg_iou,
                )
            return self.plate_model

    def get_depth_model(self) -> Any:
        with self._lock:
            if self.depth_model is None:
                if self.settings.depth_model_type not in {
                    "depth_anything_v2_metric_hypersim",
                    "depth_anything_v2_metric_indoor",
                    "depth_anything",
                }:
                    raise UnsupportedVolumeModelType(self.settings.depth_model_type)
                self.depth_model = DepthAnythingV2MetricHypersimAdapter(
                    Path(resolve_project_path(self.settings.depth_model_path)),
                    self.settings.depth_model_type,
                    self.settings.depth_device,
                    encoder=self.settings.depth_encoder,
                    input_size=self.settings.depth_input_size,
                    max_depth_m=self.settings.depth_max_depth_m,
                )
            return self.depth_model
