from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import math
import sys

from app.models.adapters.base import DepthPrediction, LazyPathModel
from app.exceptions.volume import VolumeModelUnavailable


class DepthAnythingV2MetricHypersimAdapter(LazyPathModel):
    """Lazy adapter for Depth Anything V2 metric checkpoints.

    The project does not vendor Depth Anything V2 source code. When the package
    or configured checkpoint is missing, this adapter raises a structured
    unavailable error instead of producing fake depth values.
    """

    def __init__(
        self,
        model_path: Path,
        model_type: str,
        device: str = "auto",
        *,
        encoder: str = "vits",
        input_size: int = 518,
        max_depth_m: float = 20.0,
    ):
        super().__init__(model_path, model_type, device)
        self.encoder = encoder
        self.input_size = int(input_size)
        self.max_depth_m = float(max_depth_m)
        self._load_lock = Lock()
        self._inference_lock = Lock()

    def load(self) -> Any:
        if self._loaded is not None:
            return self._loaded
        with self._load_lock:
            if self._loaded is not None:
                return self._loaded
            if not self.model_path.exists():
                raise VolumeModelUnavailable(
                    f"Depth model file not found: {self.model_path}",
                    code="depth_model_not_found",
                )
            if self.model_path.stat().st_size < 50 * 1024 * 1024:
                raise VolumeModelUnavailable(
                    f"Depth model file is too small and may be a Git LFS pointer: {self.model_path}",
                    code="depth_model_incompatible",
                )

            try:
                import torch
            except Exception as exc:
                raise VolumeModelUnavailable("torch package is not installed", code="depth_model_load_failed") from exc

            try:
                from depth_anything_v2.dpt import DepthAnythingV2
            except Exception as exc:
                self._add_local_depth_anything_paths()
                try:
                    from depth_anything_v2.dpt import DepthAnythingV2
                except Exception:
                    raise VolumeModelUnavailable(
                        "depth_anything_v2 package is not installed; install the real model code to enable metric depth",
                        code="depth_model_load_failed",
                    ) from exc

            model_configs = {
                "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384], "max_depth": self.max_depth_m},
                "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768], "max_depth": self.max_depth_m},
                "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024], "max_depth": self.max_depth_m},
            }
            if self.encoder not in model_configs:
                raise VolumeModelUnavailable(
                    f"Unsupported Depth Anything encoder: {self.encoder}",
                    code="depth_model_incompatible",
                )

            try:
                device = self._resolve_device(torch)
                model = DepthAnythingV2(**model_configs[self.encoder])
                state = torch.load(self.model_path, map_location=device, weights_only=True)
                model.load_state_dict(state)
                model.to(device).eval()
            except RuntimeError as exc:
                message = str(exc).lower()
                code = "cuda_out_of_memory" if "out of memory" in message else "depth_model_incompatible"
                raise VolumeModelUnavailable("Depth model failed to load.", code=code) from exc
            except Exception as exc:
                raise VolumeModelUnavailable("Depth model failed to load.", code="depth_model_load_failed") from exc

            self._loaded = (model, device, torch)
            return self._loaded

    def predict(self, image_path: Path) -> DepthPrediction:
        try:
            import cv2
            import numpy as np
            import torch.nn.functional as F
        except Exception as exc:
            raise VolumeModelUnavailable("opencv-python package is not installed", code="depth_model_load_failed") from exc

        model, device, torch = self.load()
        image_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
        if image is None:
            raise VolumeModelUnavailable(
                f"Unable to read image for depth estimation: {image_path}",
                code="depth_inference_failed",
            )

        started = perf_counter()
        try:
            with self._inference_lock:
                with torch.inference_mode():
                    depth = self._infer_image_on_device(
                        model=model,
                        image=image,
                        input_size=self.input_size,
                        device=device,
                        torch=torch,
                        cv2=cv2,
                        interpolate=F.interpolate,
                    )
        except RuntimeError as exc:
            message = str(exc).lower()
            code = "cuda_out_of_memory" if "out of memory" in message else "depth_inference_failed"
            raise VolumeModelUnavailable("Depth inference failed.", code=code) from exc
        except Exception as exc:
            raise VolumeModelUnavailable("Depth inference failed.", code="depth_inference_failed") from exc
        inference_ms = round((perf_counter() - started) * 1000, 3)

        try:
            depth_cpu = depth.detach().cpu().numpy()
        except AttributeError:
            depth_cpu = depth

        height = int(depth_cpu.shape[0])
        width = int(depth_cpu.shape[1])
        finite_values = [
            float(depth_cpu[y][x])
            for y in range(height)
            for x in range(width)
            if math.isfinite(float(depth_cpu[y][x]))
        ]
        if not finite_values:
            raise VolumeModelUnavailable("Depth map has no finite values.", code="depth_map_invalid")
        if min(finite_values) == max(finite_values):
            raise VolumeModelUnavailable("Depth map is constant.", code="depth_map_constant")
        depth_map = [
            [float(depth_cpu[y][x]) for x in range(width)]
            for y in range(height)
        ]
        return DepthPrediction(
            depth_map=depth_map,
            depth_width=width,
            depth_height=height,
            is_metric_depth=True,
            unit="meter",
            confidence=0.8,
            inference_ms=inference_ms,
            depth_direction="farther_is_larger",
        )

    def _resolve_device(self, torch: Any) -> str:
        if self.device and self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _add_local_depth_anything_paths(self) -> None:
        project_root = Path(__file__).resolve().parents[3]
        candidates = [
            project_root / "third_party" / "Depth-Anything-V2",
            project_root / "third_party" / "Depth-Anything-V2" / "metric_depth",
            project_root.parent / "third_party" / "Depth-Anything-V2",
            project_root.parent / "third_party" / "Depth-Anything-V2" / "metric_depth",
        ]
        for candidate in candidates:
            if candidate.exists():
                text = str(candidate)
                if text not in sys.path:
                    sys.path.insert(0, text)

    def _infer_image_on_device(
        self,
        *,
        model: Any,
        image: Any,
        input_size: int,
        device: str,
        torch: Any,
        cv2: Any,
        interpolate: Any,
    ) -> Any:
        from torchvision.transforms import Compose
        from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

        transform = Compose([
            Resize(
                width=input_size,
                height=input_size,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method="lower_bound",
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
        tensor = transform({"image": rgb})["image"]
        tensor = torch.from_numpy(tensor).unsqueeze(0).to(device)
        depth = model.forward(tensor)
        depth = interpolate(depth[:, None], (height, width), mode="bilinear", align_corners=True)[0, 0]
        return depth.cpu().numpy()


DepthAnythingV2MetricAdapter = DepthAnythingV2MetricHypersimAdapter
