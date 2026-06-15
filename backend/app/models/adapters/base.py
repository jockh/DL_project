from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


Mask2D = list[list[int]]
DepthMap2D = list[list[float]]


@dataclass(frozen=True)
class FoodSegmentationPrediction:
    mask: Mask2D
    mask_width: int
    mask_height: int
    food_pixel_count: int
    confidence: float
    inference_ms: float


@dataclass(frozen=True)
class PlateSegmentationPrediction:
    mask: Mask2D
    mask_width: int
    mask_height: int
    plate_pixel_count: int
    confidence: float
    inference_ms: float
    candidate_count: int = 0
    selected_candidate_index: int | None = None
    class_id: int = 1
    class_name: str = "plate"
    selection_rule: str = "largest_mask_area"


@dataclass(frozen=True)
class DepthPrediction:
    depth_map: DepthMap2D
    depth_width: int
    depth_height: int
    is_metric_depth: bool
    unit: str
    confidence: float
    inference_ms: float
    depth_direction: str = "farther_is_larger"


class FoodSegmentationModel(Protocol):
    def predict(self, image_path: Path) -> FoodSegmentationPrediction:
        ...


class PlateSegmentationModel(Protocol):
    def predict(self, image_path: Path) -> PlateSegmentationPrediction:
        ...


class MonocularDepthModel(Protocol):
    def predict(self, image_path: Path) -> DepthPrediction:
        ...


class LazyPathModel:
    """Placeholder adapter that validates the configured file lazily."""

    def __init__(self, model_path: Path, model_type: str, device: str = "auto"):
        self.model_path = Path(model_path)
        self.model_type = model_type
        self.device = device
        self._loaded: Any = None

    def load(self) -> Any:
        if not self.model_path.exists():
            from app.exceptions.volume import VolumeModelUnavailable

            raise VolumeModelUnavailable(f"Model file not found: {self.model_path}")
        return self._loaded
