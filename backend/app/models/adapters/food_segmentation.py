from pathlib import Path
from time import perf_counter

from app.models.adapters.base import FoodSegmentationPrediction, LazyPathModel
from app.exceptions.volume import VolumeModelUnavailable


class UltralyticsFoodSegmentationAdapter(LazyPathModel):
    """Ultralytics YOLO segmentation adapter for food crop masks."""

    def load(self):
        if self._loaded is not None:
            return self._loaded
        if not self.model_path.exists():
            raise VolumeModelUnavailable(f"Model file not found: {self.model_path}")
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise VolumeModelUnavailable("ultralytics package is not installed") from exc

        self._loaded = YOLO(str(self.model_path))
        return self._loaded

    def predict(self, image_path: Path) -> FoodSegmentationPrediction:
        from PIL import Image

        model = self.load()
        with Image.open(image_path) as image:
            crop_width, crop_height = image.size

        start = perf_counter()
        predict_kwargs = {
            "source": str(image_path),
            "verbose": False,
            "retina_masks": True,
        }
        if self.device and self.device != "auto":
            predict_kwargs["device"] = self.device

        results = model.predict(**predict_kwargs)
        inference_ms = round((perf_counter() - start) * 1000, 3)
        if not results:
            return self._empty_prediction(crop_width, crop_height, inference_ms)

        result = results[0]
        masks = getattr(result, "masks", None)
        if masks is None or getattr(masks, "data", None) is None:
            return self._empty_prediction(crop_width, crop_height, inference_ms)

        mask_tensor = masks.data
        if getattr(mask_tensor, "numel", lambda: 0)() == 0:
            return self._empty_prediction(crop_width, crop_height, inference_ms)

        combined = mask_tensor.any(dim=0)
        combined_cpu = combined.to("cpu")
        mask_height, mask_width = [int(value) for value in combined_cpu.shape[-2:]]
        flat_values = combined_cpu.reshape(-1).tolist()
        mask = [
            [
                1 if flat_values[row_index * mask_width + col_index] else 0
                for col_index in range(mask_width)
            ]
            for row_index in range(mask_height)
        ]
        food_pixel_count = int(sum(1 for value in flat_values if value))

        boxes = getattr(result, "boxes", None)
        confidence = 0.0
        conf_tensor = getattr(boxes, "conf", None) if boxes is not None else None
        if conf_tensor is not None and getattr(conf_tensor, "numel", lambda: 0)() > 0:
            confidence = float(conf_tensor.max().to("cpu").item())

        return FoodSegmentationPrediction(
            mask=mask,
            mask_width=mask_width,
            mask_height=mask_height,
            food_pixel_count=food_pixel_count,
            confidence=max(0.0, min(confidence, 1.0)),
            inference_ms=inference_ms,
        )

    def _empty_prediction(
        self,
        crop_width: int,
        crop_height: int,
        inference_ms: float,
    ) -> FoodSegmentationPrediction:
        return FoodSegmentationPrediction(
            mask=[[0 for _ in range(crop_width)] for _ in range(crop_height)],
            mask_width=crop_width,
            mask_height=crop_height,
            food_pixel_count=0,
            confidence=0.0,
            inference_ms=inference_ms,
        )
