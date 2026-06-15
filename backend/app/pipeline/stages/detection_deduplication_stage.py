from __future__ import annotations

from time import perf_counter
from typing import Any


class DetectionDeduplicationStage:
    """Remove duplicate detection boxes before crop and downstream analysis."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.70,
        containment_threshold: float = 0.85,
    ):
        self.iou_threshold = iou_threshold
        self.containment_threshold = containment_threshold

    def run(self, detections: list[dict[str, Any]]) -> dict[str, Any]:
        started = perf_counter()
        indexed = [
            {**detection, "original_detection_index": index}
            for index, detection in enumerate(detections or [])
        ]
        kept: list[dict[str, Any]] = []
        removed: list[dict[str, Any]] = []

        for candidate in sorted(
            indexed,
            key=lambda item: (
                float(item.get("confidence") or 0),
                float(item.get("area") or 0),
                -int(item.get("original_detection_index") or 0),
            ),
            reverse=True,
        ):
            duplicate_of: int | None = None
            duplicate_reason: str | None = None
            for existing in kept:
                iou = self._iou(candidate.get("bbox"), existing.get("bbox"))
                smaller_overlap = self._intersection_over_smaller(
                    candidate.get("bbox"),
                    existing.get("bbox"),
                )
                same_class = candidate.get("class_id") == existing.get("class_id")
                if same_class and iou >= self.iou_threshold:
                    duplicate_of = int(existing["original_detection_index"])
                    duplicate_reason = "iou"
                    break
                if same_class and smaller_overlap >= self.containment_threshold:
                    duplicate_of = int(existing["original_detection_index"])
                    duplicate_reason = "intersection_over_smaller"
                    break

            if duplicate_of is None:
                kept.append(candidate)
            else:
                removed.append({
                    **candidate,
                    "is_duplicate": True,
                    "duplicate_of": duplicate_of,
                    "duplicate_reason": duplicate_reason,
                    "include_in_total": False,
                    "exclusion_reason": "duplicate_detection",
                })

        kept_sorted = sorted(kept, key=lambda item: int(item["original_detection_index"]))
        deduplicated = [
            {
                **item,
                "deduplicated_detection_index": new_index,
                "is_duplicate": False,
            }
            for new_index, item in enumerate(kept_sorted)
        ]
        return {
            "stage": "detection_deduplication",
            "status": "succeeded",
            "latency_ms": round((perf_counter() - started) * 1000, 2),
            "input_count": len(indexed),
            "kept_count": len(deduplicated),
            "removed_count": len(removed),
            "detections": deduplicated,
            "removed_detections": sorted(
                removed,
                key=lambda item: int(item["original_detection_index"]),
            ),
        }

    def _iou(self, a: Any, b: Any) -> float:
        inter = self._intersection_area(a, b)
        area_a = self._area(a)
        area_b = self._area(b)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _intersection_over_smaller(self, a: Any, b: Any) -> float:
        inter = self._intersection_area(a, b)
        smaller = min(self._area(a), self._area(b))
        return inter / smaller if smaller > 0 else 0.0

    def _intersection_area(self, a: Any, b: Any) -> float:
        if not self._valid_bbox(a) or not self._valid_bbox(b):
            return 0.0
        ax1, ay1, ax2, ay2 = [float(value) for value in a]
        bx1, by1, bx2, by2 = [float(value) for value in b]
        return max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
            0.0,
            min(ay2, by2) - max(ay1, by1),
        )

    def _area(self, bbox: Any) -> float:
        if not self._valid_bbox(bbox):
            return 0.0
        x1, y1, x2, y2 = [float(value) for value in bbox]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def _valid_bbox(self, bbox: Any) -> bool:
        return isinstance(bbox, list) and len(bbox) == 4
