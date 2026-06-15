from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image
from ultralytics import YOLO

from app.utils.exceptions import (
    ModelFileNotFoundError,
    ModelLoadError,
    ModelPredictError,
    ModelOutputError,
    ImageFileNotFoundError,
    ImageReadError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class DetectStage:
    def __init__(
        self,
        model_path: str = "models/food_detect.pt",
        model_name: str = "yolov8_food_detector",
        model_version: str = "v1.0.0",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 20,
        min_box_area_ratio: float = 0.001,
        allowed_class_names: set[str] | None = None,
        device: str | None = None,
        fallback_to_full_image: bool = False,
    ):
        self.project_root = PROJECT_ROOT
        self.model_path = self._resolve_project_path(model_path)

        self.model_name = model_name
        self.model_version = model_version
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.min_box_area_ratio = min_box_area_ratio
        self.allowed_class_names = allowed_class_names
        self.device = device
        self.fallback_to_full_image = fallback_to_full_image

        if not self.model_path.exists():
            raise ModelFileNotFoundError(
                "YOLO model file not found. "
                f"Expected path: {self.model_path}"
            )

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as e:
            raise ModelLoadError(
                "Failed to load YOLO model. "
                f"model_path={self.model_path}, "
                f"error={str(e)}"
            )

    def run(self, image_path: str) -> dict[str, Any]:
        start_time = perf_counter()

        path = self._resolve_project_path(image_path)

        if not path.exists():
            raise ImageFileNotFoundError(
                "Image file not found. "
                f"Expected path: {path}"
            )

        width, height = self._get_image_size(path)

        if width <= 0 or height <= 0:
            raise ImageReadError(
                f"Invalid image size. width={width}, height={height}, image_path={path}"
            )

        image_area = width * height
        min_box_area = image_area * self.min_box_area_ratio

        try:
            results = self.model.predict(
                source=str(path),
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                max_det=self.max_detections,
                device=self.device,
                verbose=False,
            )
        except Exception as e:
            raise ModelPredictError(
                "YOLO prediction failed. "
                f"model_path={self.model_path}, "
                f"image_path={path}, "
                f"device={self.device}, "
                f"confidence_threshold={self.confidence_threshold}, "
                f"iou_threshold={self.iou_threshold}, "
                f"error={str(e)}"
            )

        if results is None:
            raise ModelOutputError(
                "YOLO prediction returned None. "
                f"model_path={self.model_path}, image_path={path}"
            )

        detections: list[dict[str, Any]] = []

        try:
            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    label = self._get_label(class_id)

                    if self.allowed_class_names is not None:
                        if label not in self.allowed_class_names:
                            continue

                    bbox = self._clamp_bbox(
                        bbox=[x1, y1, x2, y2],
                        image_width=width,
                        image_height=height,
                    )

                    box_width = bbox[2] - bbox[0]
                    box_height = bbox[3] - bbox[1]

                    if box_width <= 0 or box_height <= 0:
                        continue

                    area = box_width * box_height

                    if area < min_box_area:
                        continue

                    detections.append({
                        "bbox": [
                            round(bbox[0], 2),
                            round(bbox[1], 2),
                            round(bbox[2], 2),
                            round(bbox[3], 2),
                        ],
                        "label": label,
                        "class_id": class_id,
                        "confidence": round(confidence, 4),
                        "area": round(area, 2),
                        "area_ratio": round(area / image_area, 6),
                        "is_valid": True,
                    })

        except Exception as e:
            raise ModelOutputError(
                "Failed to parse YOLO output. "
                f"model_path={self.model_path}, "
                f"image_path={path}, "
                f"error={str(e)}"
            )

        if not detections and self.fallback_to_full_image:
            detections.append(self._build_full_image_fallback(width, height))

        latency_ms = round((perf_counter() - start_time) * 1000, 2)

        return {
            "stage": "detect",
            "status": "success",
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_path": str(self.model_path),
            "image_path": str(path),
            "image_width": width,
            "image_height": height,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
            "latency_ms": latency_ms,
            "num_detections": len(detections),
            "detections": detections,
        }

    def _resolve_project_path(self, path: str | Path) -> Path:
        path = Path(path)

        if path.is_absolute():
            return path

        return self.project_root / path

    def _get_image_size(self, image_path: Path) -> tuple[int, int]:
        try:
            with Image.open(image_path) as img:
                return img.size
        except Exception as e:
            raise ImageReadError(
                f"Failed to read image size. image_path={image_path}, error={str(e)}"
            )

    def _get_label(self, class_id: int) -> str:
        try:
            if isinstance(self.model.names, dict):
                return self.model.names.get(class_id, str(class_id))

            return self.model.names[class_id]

        except Exception:
            return str(class_id)

    def _clamp_bbox(
        self,
        bbox: list[float],
        image_width: int,
        image_height: int,
    ) -> list[float]:
        x1, y1, x2, y2 = bbox

        x1 = max(0.0, min(float(x1), float(image_width)))
        y1 = max(0.0, min(float(y1), float(image_height)))
        x2 = max(0.0, min(float(x2), float(image_width)))
        y2 = max(0.0, min(float(y2), float(image_height)))

        if x2 < x1:
            x1, x2 = x2, x1

        if y2 < y1:
            y1, y2 = y2, y1

        return [x1, y1, x2, y2]

    def _build_full_image_fallback(
        self,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        image_area = width * height

        return {
            "bbox": [0, 0, width, height],
            "label": "full_image_fallback",
            "class_id": -1,
            "confidence": 1.0,
            "area": image_area,
            "area_ratio": 1.0,
            "is_valid": True,
        }