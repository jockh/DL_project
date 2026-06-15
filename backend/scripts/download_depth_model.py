from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "depth-anything/Depth-Anything-V2-Metric-Hypersim-Small"
FILENAME = "depth_anything_v2_metric_hypersim_vits.pth"
DEFAULT_DEST = Path("models/depth") / FILENAME
MIN_SIZE_BYTES = 50 * 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Depth Anything V2 Metric Hypersim Small checkpoint.")
    parser.add_argument("--output", default=str(DEFAULT_DEST), help="Destination checkpoint path.")
    parser.add_argument("--force", action="store_true", help="Redownload even if the destination already exists.")
    args = parser.parse_args()

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not args.force:
        size = destination.stat().st_size
        print(f"model_exists path={destination} size={size}")
        if size < MIN_SIZE_BYTES:
            raise SystemExit("existing file is smaller than 50 MB; rerun with --force")
        return 0

    print(f"repo_id={REPO_ID}")
    print(f"filename={FILENAME}")
    print(f"destination={destination}")
    try:
        downloaded = Path(hf_hub_download(repo_id=REPO_ID, filename=FILENAME, force_download=args.force))
    except Exception as exc:
        print("download_ok=false")
        print("error_code=depth_model_download_failed")
        print(f"error_type={type(exc).__name__}")
        print(f"error_message={exc}")
        return 2
    shutil.copy2(downloaded, destination)

    size = destination.stat().st_size
    print(f"downloaded_size={size}")
    if size < MIN_SIZE_BYTES:
        raise SystemExit("downloaded file is smaller than 50 MB; it may be incomplete or a Git LFS pointer")

    print("download_ok=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
