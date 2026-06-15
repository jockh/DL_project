from __future__ import annotations

from copy import deepcopy
from typing import Any


class MergeInferenceStage:
    """Merge branch-B estimation blocks into branch-A detections by detection_index."""

    def run(
        self,
        *,
        detections: list[dict[str, Any]],
        volume_updates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        update_by_index = {
            int(update["detection_index"]): update
            for update in volume_updates
            if update.get("detection_index") is not None
        }
        merged = deepcopy(detections)
        for detection in merged:
            index = detection.get("detection_index")
            if index is None or int(index) not in update_by_index:
                continue
            update = update_by_index[int(index)]
            for key in ("segmentation", "area", "depth", "volume"):
                if key in update:
                    detection[key] = update[key]
            volume = detection.get("volume") or {}
            area = detection.get("area") or {}
            detection["estimated_area_cm2"] = area.get("estimated_area_cm2")
            detection["estimated_volume_cm3"] = volume.get("estimated_volume_cm3")
            detection["volume_status"] = volume.get("status")
            detection["volume_confidence"] = volume.get("confidence")
            error = volume.get("error") if isinstance(volume, dict) else None
            detection["volume_error_code"] = error.get("code") if isinstance(error, dict) else None
        return merged
