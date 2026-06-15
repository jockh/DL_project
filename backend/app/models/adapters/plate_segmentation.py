from pathlib import Path
from time import perf_counter

from app.models.adapters.base import LazyPathModel, PlateSegmentationPrediction
from app.exceptions.volume import VolumeModelUnavailable


class UltralyticsPlateSegmentationAdapter(LazyPathModel):
    """Ultralytics YOLO segmentation adapter that selects the plate class mask."""

    def __init__(
        self,
        model_path: Path,
        model_type: str,
        device: str = "auto",
        *,
        class_id: int = 1,
        confidence: float = 0.50,
        iou: float = 0.50,
    ):
        super().__init__(model_path, model_type, device)
        self.class_id = int(class_id)
        self.confidence = float(confidence)
        self.iou = float(iou)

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

    def predict(self, image_path: Path) -> PlateSegmentationPrediction:
        from PIL import Image

        model = self.load()
        with Image.open(image_path) as image:
            image_width, image_height = image.size

        start = perf_counter()
        predict_kwargs = {
            "source": str(image_path),
            "verbose": False,
            "retina_masks": True,
            "conf": self.confidence,
            "iou": self.iou,
        }
        if self.device and self.device != "auto":
            predict_kwargs["device"] = self.device

        results = model.predict(**predict_kwargs)
        inference_ms = round((perf_counter() - start) * 1000, 3)
        if not results:
            return self._empty_prediction(image_width, image_height, inference_ms)

        result = results[0]
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None or boxes is None or getattr(masks, "data", None) is None:
            return self._empty_prediction(image_width, image_height, inference_ms)

        mask_tensor = masks.data
        class_tensor = getattr(boxes, "cls", None)
        conf_tensor = getattr(boxes, "conf", None)
        if class_tensor is None or getattr(mask_tensor, "numel", lambda: 0)() == 0:
            return self._empty_prediction(image_width, image_height, inference_ms)

        class_values = [int(value) for value in class_tensor.to("cpu").tolist()]
        plate_indices = [
            index
            for index, class_value in enumerate(class_values)
            if class_value == self.class_id
        ]
        if not plate_indices:
            return self._empty_prediction(image_width, image_height, inference_ms)

        mask_areas: list[tuple[int, int]] = []
        for index in plate_indices:
            area = int(mask_tensor[index].to("cpu").sum().item())
            mask_areas.append((area, index))
        mask_areas.sort(reverse=True)
        plate_pixel_count, selected_index = mask_areas[0]
        if plate_pixel_count <= 0:
            return self._empty_prediction(
                image_width,
                image_height,
                inference_ms,
                candidate_count=len(plate_indices),
            )

        selected = mask_tensor[selected_index].to("cpu").bool()
        mask_height, mask_width = [int(value) for value in selected.shape[-2:]]
        flat_values = selected.reshape(-1).tolist()
        mask = [
            [
                1 if flat_values[row_index * mask_width + col_index] else 0
                for col_index in range(mask_width)
            ]
            for row_index in range(mask_height)
        ]
        confidence = 0.0
        if conf_tensor is not None and len(conf_tensor) > selected_index:
            confidence = float(conf_tensor[selected_index].to("cpu").item())

        return PlateSegmentationPrediction(
            mask=mask,
            mask_width=mask_width,
            mask_height=mask_height,
            plate_pixel_count=int(plate_pixel_count),
            confidence=max(0.0, min(confidence, 1.0)),
            inference_ms=inference_ms,
            candidate_count=len(plate_indices),
            selected_candidate_index=selected_index,
            class_id=self.class_id,
            class_name="plate",
            selection_rule="largest_mask_area",
        )

    def _empty_prediction(
        self,
        image_width: int,
        image_height: int,
        inference_ms: float,
        *,
        candidate_count: int = 0,
    ) -> PlateSegmentationPrediction:
        return PlateSegmentationPrediction(
            mask=[[0 for _ in range(image_width)] for _ in range(image_height)],
            mask_width=image_width,
            mask_height=image_height,
            plate_pixel_count=0,
            confidence=0.0,
            inference_ms=inference_ms,
            candidate_count=candidate_count,
            selected_candidate_index=None,
            class_id=self.class_id,
            class_name="plate",
            selection_rule="largest_mask_area",
        )
