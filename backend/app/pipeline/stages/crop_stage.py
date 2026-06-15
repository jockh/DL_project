from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image
from app.utils.path_safety import safe_child_dir


class CropStage:
    """
    CropStage

    Responsibility:
    - Receive original image and food detections from DetectStage
    - Crop each detected food region
    - Add padding around bbox
    - Skip invalid or too-small crops
    - Save valid crops to disk
    - Return crop metadata

    This stage does NOT classify food category.
    """

    def __init__(
        self,
        base_crop_dir: str = "data/crops",
        padding_ratio: float = 0.08,
        output_format: str = "JPEG",
        output_quality: int = 90,
        min_crop_size: int = 32,
        min_crop_area_ratio: float = 0.002,
    ):
        self.base_crop_dir = Path(base_crop_dir)
        self.padding_ratio = padding_ratio
        self.output_format = output_format
        self.output_quality = output_quality
        self.min_crop_size = min_crop_size
        self.min_crop_area_ratio = min_crop_area_ratio

        self.base_crop_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        image_path: str,
        detections: list[dict[str, Any]],
        job_id: str = "manual_test",
    ) -> dict[str, Any]:
        start_time = perf_counter()

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        crop_dir = safe_child_dir(self.base_crop_dir, job_id)
        crop_dir.mkdir(parents=True, exist_ok=True)

        crops: list[dict[str, Any]] = []
        skipped_crops: list[dict[str, Any]] = []

        with Image.open(path) as image:
            image = image.convert("RGB")
            image_width, image_height = image.size
            image_area = image_width * image_height

            for index, detection in enumerate(detections):
                bbox = detection.get("bbox")

                if not self._is_valid_bbox_format(bbox):
                    skipped_crops.append({
                        "crop_index": index,
                        "reason": "invalid_bbox_format",
                        "source_detection": detection,
                    })
                    continue

                padded_bbox = self._add_padding_and_clamp(
                    bbox=bbox,
                    image_width=image_width,
                    image_height=image_height,
                )

                x1, y1, x2, y2 = padded_bbox

                crop_width = x2 - x1
                crop_height = y2 - y1
                crop_area = crop_width * crop_height
                crop_area_ratio = crop_area / image_area if image_area > 0 else 0
                crop_area_percent = max(0.0, min(crop_area_ratio * 100, 100.0))

                skip_reason = self._get_skip_reason(
                    crop_width=crop_width,
                    crop_height=crop_height,
                    crop_area_ratio=crop_area_ratio,
                )

                if skip_reason is not None:
                    skipped_crops.append({
                        "crop_index": index,
                        "reason": skip_reason,
                        "original_bbox": self._round_bbox(bbox),
                        "padded_bbox": [x1, y1, x2, y2],
                        "crop_width": crop_width,
                        "crop_height": crop_height,
                        "crop_area": crop_area,
                        "crop_area_pixels": crop_area,
                        "original_image_width": image_width,
                        "original_image_height": image_height,
                        "original_image_area_pixels": image_area,
                        "crop_area_ratio": round(crop_area_ratio, 6),
                        "crop_area_percent": round(crop_area_percent, 4),
                        "source_x1": x1,
                        "source_y1": y1,
                        "source_x2": x2,
                        "source_y2": y2,
                        "padding_ratio": self.padding_ratio,
                        "source_detection": detection,
                    })
                    continue

                crop_image = image.crop((x1, y1, x2, y2))

                crop_id = f"crop_{index:03d}"
                crop_filename = f"{crop_id}.jpg"
                crop_path = crop_dir / crop_filename

                crop_image.save(
                    crop_path,
                    format=self.output_format,
                    quality=self.output_quality,
                    optimize=True,
                )

                crops.append({
                    "crop_id": crop_id,
                    "crop_index": index,
                    "crop_path": str(crop_path),
                    "original_bbox": self._round_bbox(bbox),
                    "padded_bbox": [x1, y1, x2, y2],
                    "crop_width": crop_width,
                    "crop_height": crop_height,
                    "crop_area": crop_area,
                    "crop_area_pixels": crop_area,
                    "original_image_width": image_width,
                    "original_image_height": image_height,
                    "original_image_area_pixels": image_area,
                    "crop_area_ratio": round(crop_area_ratio, 6),
                    "crop_area_percent": round(crop_area_percent, 4),
                    "source_x1": x1,
                    "source_y1": y1,
                    "source_x2": x2,
                    "source_y2": y2,
                    "padding_ratio": self.padding_ratio,
                    "source_detection": detection,
                })

        latency_ms = round((perf_counter() - start_time) * 1000, 2)

        return {
            "stage": "crop",
            "status": "success",
            "image_path": str(path),
            "crop_dir": str(crop_dir),
            "padding_ratio": self.padding_ratio,
            "min_crop_size": self.min_crop_size,
            "min_crop_area_ratio": self.min_crop_area_ratio,
            "latency_ms": latency_ms,
            "num_crops": len(crops),
            "num_skipped_crops": len(skipped_crops),
            "crops": crops,
            "skipped_crops": skipped_crops,
        }

    def _is_valid_bbox_format(self, bbox: Any) -> bool:
        if not isinstance(bbox, list):
            return False

        if len(bbox) != 4:
            return False

        try:
            [float(v) for v in bbox]
            return True
        except Exception:
            return False

    def _add_padding_and_clamp(
        self,
        bbox: list[float],
        image_width: int,
        image_height: int,
    ) -> list[int]:
        x1, y1, x2, y2 = [float(v) for v in bbox]

        if x2 < x1:
            x1, x2 = x2, x1

        if y2 < y1:
            y1, y2 = y2, y1

        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = box_width * self.padding_ratio
        pad_y = box_height * self.padding_ratio

        x1 = int(max(0, round(x1 - pad_x)))
        y1 = int(max(0, round(y1 - pad_y)))
        x2 = int(min(image_width, round(x2 + pad_x)))
        y2 = int(min(image_height, round(y2 + pad_y)))

        return [x1, y1, x2, y2]

    def _get_skip_reason(
        self,
        crop_width: int,
        crop_height: int,
        crop_area_ratio: float,
    ) -> str | None:
        if crop_width <= 0 or crop_height <= 0:
            return "invalid_crop_size"

        if crop_width < self.min_crop_size:
            return "crop_width_too_small"

        if crop_height < self.min_crop_size:
            return "crop_height_too_small"

        if crop_area_ratio < self.min_crop_area_ratio:
            return "crop_area_too_small"

        return None

    def _round_bbox(self, bbox: list[float]) -> list[float]:
        return [
            round(float(bbox[0]), 2),
            round(float(bbox[1]), 2),
            round(float(bbox[2]), 2),
            round(float(bbox[3]), 2),
        ]
