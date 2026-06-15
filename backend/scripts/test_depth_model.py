from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models.adapters.depth import DepthAnythingV2MetricHypersimAdapter
from app.utils.paths import resolve_project_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test the real Depth Anything V2 metric model.")
    parser.add_argument("--image", required=True, help="Image path for smoke testing.")
    parser.add_argument("--model", default="models/depth/depth_anything_v2_metric_hypersim_vits.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encoder", default="vits")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--max-depth-m", type=float, default=20.0)
    args = parser.parse_args()

    model_path = Path(resolve_project_path(args.model))
    image_path = Path(resolve_project_path(args.image))
    print(f"model_path={model_path}")
    print(f"image_path={image_path}")
    print(f"model_exists={model_path.exists()}")
    print(f"image_exists={image_path.exists()}")
    if not model_path.exists():
        raise SystemExit("depth model is missing; run scripts/download_depth_model.py first")
    if not image_path.exists():
        raise SystemExit("image is missing")

    adapter = DepthAnythingV2MetricHypersimAdapter(
        model_path,
        "depth_anything_v2_metric_hypersim",
        args.device,
        encoder=args.encoder,
        input_size=args.input_size,
        max_depth_m=args.max_depth_m,
    )
    prediction = adapter.predict(image_path)
    values = [
        value
        for row in prediction.depth_map
        for value in row
        if isinstance(value, (int, float)) and math.isfinite(float(value))
    ]
    nan_count = sum(
        1
        for row in prediction.depth_map
        for value in row
        if not (isinstance(value, (int, float)) and math.isfinite(float(value)))
    )
    print(f"unit={prediction.unit}")
    print(f"is_metric_depth={prediction.is_metric_depth}")
    print(f"depth_direction={prediction.depth_direction}")
    print(f"depth_shape={prediction.depth_height}x{prediction.depth_width}")
    print(f"min_depth={min(values):.6f}")
    print(f"max_depth={max(values):.6f}")
    print(f"median_depth={median(values):.6f}")
    print(f"nan_or_inf_count={nan_count}")
    print(f"inference_ms={prediction.inference_ms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
