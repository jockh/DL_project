from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from app.config import VolumeSettings, get_volume_settings
from app.pipeline.stages.merge_inference_stage import MergeInferenceStage
from app.pipeline.stages.volume_pipeline import VolumePipeline
from app.schemas.plate import PlateSizeInput
from app.schemas.volume import stage_error


class ParallelAnalysisStage:
    """Run classification/review and volume estimation as independent branches."""

    def __init__(
        self,
        *,
        volume_pipeline: VolumePipeline | None = None,
        settings: VolumeSettings | None = None,
    ):
        self.settings = settings or get_volume_settings()
        self.volume_pipeline = volume_pipeline or VolumePipeline(settings=self.settings)
        self.merge_stage = MergeInferenceStage()

    def run(
        self,
        *,
        image_path: Path,
        job_id: str,
        image_width: int,
        image_height: int,
        crop_result: dict[str, Any],
        classification_branch: Callable[[], dict[str, Any]],
        plate_input: PlateSizeInput,
    ) -> dict[str, Any]:
        start = perf_counter()
        executor = ThreadPoolExecutor(max_workers=2)
        try:
            classification_future = executor.submit(classification_branch)
            volume_future = executor.submit(
                self.volume_pipeline.run,
                image_path=image_path,
                job_id=job_id,
                crops=deepcopy(crop_result.get("crops") or []),
                image_width=image_width,
                image_height=image_height,
                plate_input=plate_input,
            )

            classification_started = perf_counter()
            classification_result = classification_future.result()
            classification_elapsed_ms = round((perf_counter() - classification_started) * 1000, 2)

            try:
                volume_started = perf_counter()
                volume_result = volume_future.result(timeout=self.settings.volume_timeout_seconds)
                volume_elapsed_ms = round((perf_counter() - volume_started) * 1000, 2)
            except TimeoutError:
                volume_future.cancel()
                volume_elapsed_ms = round(self.settings.volume_timeout_seconds * 1000, 2)
                volume_result = self._timeout_result(crop_result.get("crops") or [])
            except Exception as exc:
                volume_elapsed_ms = round((perf_counter() - start) * 1000, 2)
                volume_result = self._exception_result(crop_result.get("crops") or [], exc)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        merged_user = self.merge_stage.run(
            detections=classification_result["user_visible_detections"],
            volume_updates=volume_result.get("updates") or [],
        )
        merged_all = self.merge_stage.run(
            detections=classification_result["all_detections"],
            volume_updates=volume_result.get("updates") or [],
        )
        status = "succeeded"
        if volume_result.get("status") in {"timeout", "failed", "unavailable", "partial"}:
            status = "completed_with_warnings"
        return {
            **classification_result,
            "user_visible_detections": merged_user,
            "all_detections": merged_all,
            "plate_segmentation": volume_result.get("plate_segmentation"),
            "plate_estimation": volume_result.get("plate_estimation"),
            "volume_estimation": volume_result.get("summary"),
            "volume_raw": volume_result.get("raw"),
            "parallel_analysis": {
                "status": status,
                "classification_status": "succeeded",
                "volume_status": volume_result.get("status"),
                "classification_elapsed_ms": classification_elapsed_ms,
                "volume_elapsed_ms": volume_elapsed_ms,
                "total_elapsed_ms": round((perf_counter() - start) * 1000, 2),
            },
        }

    def _timeout_result(self, crops: list[dict[str, Any]]) -> dict[str, Any]:
        error = stage_error(
            code="volume_estimation_timeout",
            message=f"Volume estimation exceeded {self.settings.volume_timeout_seconds} seconds.",
            detail="Timeout while waiting for VolumePipeline",
            stage="volume_estimation",
        )
        updates = []
        for index, crop in enumerate(crops):
            detection_index = int(crop.get("crop_index", index))
            item_error = {**error, "detection_index": detection_index}
            updates.append({
                "detection_index": detection_index,
                "volume": {
                    "status": "timeout",
                    "estimated_volume_cm3": None,
                    "volume_min_cm3": None,
                    "volume_max_cm3": None,
                    "confidence": 0.0,
                    "method": None,
                    "error": item_error,
                },
            })
        return {
            "status": "timeout",
            "plate_segmentation": None,
            "plate_estimation": None,
            "updates": updates,
            "summary": {
                "status": "timeout",
                "timeout_seconds": self.settings.volume_timeout_seconds,
                "started_at": datetime.now().isoformat(),
                "timed_out_at": datetime.now().isoformat(),
                "elapsed_ms": round(self.settings.volume_timeout_seconds * 1000, 2),
                "completed_detection_count": 0,
                "pending_detection_count": len(crops),
                "successful_count": 0,
                "failed_count": 0,
                "timeout_count": len(crops),
                "errors": [error],
            },
        }

    def _exception_result(
        self,
        crops: list[dict[str, Any]],
        exc: Exception,
    ) -> dict[str, Any]:
        error = stage_error(
            code="unexpected_volume_error",
            message="Volume estimation failed without stopping classification.",
            detail=str(exc) or type(exc).__name__,
            stage="volume_estimation",
        )
        updates = []
        for index, crop in enumerate(crops):
            detection_index = int(crop.get("crop_index", index))
            item_error = {**error, "detection_index": detection_index}
            updates.append({
                "detection_index": detection_index,
                "volume": {
                    "status": "failed",
                    "estimated_volume_cm3": None,
                    "volume_min_cm3": None,
                    "volume_max_cm3": None,
                    "confidence": 0.0,
                    "method": None,
                    "error": item_error,
                },
            })
        return {
            "status": "failed",
            "plate_segmentation": None,
            "plate_estimation": None,
            "updates": updates,
            "summary": {
                "status": "failed",
                "successful_count": 0,
                "failed_count": len(crops),
                "timeout_count": 0,
                "errors": [error],
            },
        }
