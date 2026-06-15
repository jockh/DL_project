from dataclasses import dataclass
from typing import Any
import os

_load_dotenv: Any = None

try:
    from dotenv import load_dotenv as _dotenv_load_dotenv

    _load_dotenv = _dotenv_load_dotenv
except Exception:  # pragma: no cover - python-dotenv may be absent in lean envs
    pass

if _load_dotenv is not None:
    _load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bool_any(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        if os.getenv(name) is not None:
            return _env_bool(name, default)
    return default


def _env_int_any(names: tuple[str, ...], default: int) -> int:
    for name in names:
        if os.getenv(name) is not None:
            return _env_int(name, default)
    return default


@dataclass(frozen=True)
class VolumeSettings:
    """Runtime settings for food area and volume estimation."""

    volume_estimation_enabled: bool = True
    volume_timeout_seconds: int = 30
    food_seg_model_path: str = "models/segmentation/food_seg.pt"
    plate_seg_model_path: str = "models/segmentation/plate_seg.pt"
    depth_model_path: str = "models/depth/depth_anything_v2_metric_hypersim_vits.pth"
    food_seg_model_type: str = "ultralytics"
    plate_seg_model_type: str = "ultralytics"
    plate_segmentation_enabled: bool = True
    plate_seg_class_id: int = 1
    plate_seg_confidence: float = 0.50
    plate_seg_iou: float = 0.50
    depth_estimation_enabled: bool = True
    depth_model_type: str = "depth_anything_v2_metric_hypersim"
    depth_encoder: str = "vits"
    depth_input_size: int = 518
    depth_max_depth_m: float = 20.0
    depth_device: str = "auto"
    depth_model_lazy_load: bool = True
    food_height_min_m: float = 0.005
    food_height_max_m: float = 0.20
    food_height_overflow_fallback_m: float = 0.05
    volume_device: str = "auto"
    volume_model_lazy_load: bool = True
    volume_max_workers: int = 1
    volume_gpu_serialize: bool = True

    def __post_init__(self) -> None:
        if self.depth_input_size <= 0:
            raise ValueError("DEPTH_INPUT_SIZE must be > 0")
        if self.depth_max_depth_m <= 0:
            raise ValueError("DEPTH_MAX_DEPTH_M must be > 0")
        if self.food_height_min_m <= 0:
            raise ValueError("FOOD_HEIGHT_MIN_M must be > 0")
        if self.food_height_max_m <= self.food_height_min_m:
            raise ValueError("FOOD_HEIGHT_MAX_M must be > FOOD_HEIGHT_MIN_M")
        if self.food_height_max_m <= 0:
            raise ValueError("FOOD_HEIGHT_MAX_M must be > 0")
        if self.food_height_overflow_fallback_m <= 0:
            raise ValueError("FOOD_HEIGHT_OVERFLOW_FALLBACK_M must be > 0")
        if self.food_height_overflow_fallback_m > self.food_height_max_m:
            raise ValueError("FOOD_HEIGHT_OVERFLOW_FALLBACK_M must be <= FOOD_HEIGHT_MAX_M")


@dataclass(frozen=True)
class NutritionSettings:
    """Runtime settings for nutrition estimation."""

    openai_api_key: str | None
    openai_nutrition_model: str
    nutrition_enabled: bool
    nutrition_include_uncertain: bool
    nutrition_min_confidence: float
    nutrition_timeout_seconds: int
    nutrition_max_retries: int = 2
    nutrition_temperature: float = 0.2
    openai_ca_bundle: str | None = None

    @property
    def has_api_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip())

    @property
    def has_model(self) -> bool:
        return bool(self.openai_nutrition_model and self.openai_nutrition_model.strip())

    @property
    def effectively_enabled(self) -> bool:
        return self.nutrition_enabled and self.has_api_key and self.has_model


def get_nutrition_settings() -> NutritionSettings:
    """Read nutrition settings from environment variables."""

    return NutritionSettings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_nutrition_model=os.getenv(
            "OPENAI_NUTRITION_MODEL",
            "",
        ),
        nutrition_enabled=_env_bool_any(("OPENAI_NUTRITION_ENABLED", "NUTRITION_ENABLED"), False),
        nutrition_include_uncertain=_env_bool(
            "NUTRITION_INCLUDE_UNCERTAIN",
            True,
        ),
        nutrition_min_confidence=_env_float("NUTRITION_MIN_CONFIDENCE", 0.0),
        nutrition_timeout_seconds=_env_int_any(("OPENAI_NUTRITION_TIMEOUT_SECONDS", "NUTRITION_TIMEOUT_SECONDS"), 30),
        nutrition_max_retries=max(0, _env_int("OPENAI_NUTRITION_MAX_RETRIES", 2)),
        nutrition_temperature=max(0.0, _env_float("OPENAI_NUTRITION_TEMPERATURE", 0.2)),
        openai_ca_bundle=os.getenv("OPENAI_CA_BUNDLE"),
    )


def get_volume_settings() -> VolumeSettings:
    """Read area/volume estimation settings from environment variables."""

    return VolumeSettings(
        volume_estimation_enabled=_env_bool("VOLUME_ESTIMATION_ENABLED", True),
        volume_timeout_seconds=_env_int("VOLUME_TIMEOUT_SECONDS", 30),
        food_seg_model_path=os.getenv(
            "FOOD_SEG_MODEL_PATH",
            "models/segmentation/food_seg.pt",
        ),
        plate_seg_model_path=os.getenv(
            "PLATE_SEG_MODEL_PATH",
            "models/segmentation/plate_seg.pt",
        ),
        depth_model_path=os.getenv(
            "DEPTH_MODEL_PATH",
            "models/depth/depth_anything_v2_metric_hypersim_vits.pth",
        ),
        food_seg_model_type=os.getenv("FOOD_SEG_MODEL_TYPE", "ultralytics"),
        plate_seg_model_type=os.getenv("PLATE_SEG_MODEL_TYPE", "ultralytics"),
        plate_segmentation_enabled=_env_bool("PLATE_SEGMENTATION_ENABLED", True),
        plate_seg_class_id=_env_int("PLATE_SEG_CLASS_ID", 1),
        plate_seg_confidence=_env_float("PLATE_SEG_CONFIDENCE", 0.50),
        plate_seg_iou=_env_float("PLATE_SEG_IOU", 0.50),
        depth_estimation_enabled=_env_bool("DEPTH_ESTIMATION_ENABLED", True),
        depth_model_type=os.getenv("DEPTH_MODEL_TYPE", "depth_anything_v2_metric_hypersim"),
        depth_encoder=os.getenv("DEPTH_ENCODER", "vits"),
        depth_input_size=_env_int("DEPTH_INPUT_SIZE", 518),
        depth_max_depth_m=_env_float("DEPTH_MAX_DEPTH_M", 20.0),
        depth_device=os.getenv("DEPTH_DEVICE", os.getenv("VOLUME_DEVICE", "auto")),
        depth_model_lazy_load=_env_bool("DEPTH_MODEL_LAZY_LOAD", True),
        food_height_min_m=_env_float("FOOD_HEIGHT_MIN_M", 0.005),
        food_height_max_m=_env_float("FOOD_HEIGHT_MAX_M", 0.20),
        food_height_overflow_fallback_m=_env_float("FOOD_HEIGHT_OVERFLOW_FALLBACK_M", 0.05),
        volume_device=os.getenv("VOLUME_DEVICE", "auto"),
        volume_model_lazy_load=_env_bool("VOLUME_MODEL_LAZY_LOAD", True),
        volume_max_workers=max(1, _env_int("VOLUME_MAX_WORKERS", 1)),
        volume_gpu_serialize=_env_bool("VOLUME_GPU_SERIALIZE", True),
    )
