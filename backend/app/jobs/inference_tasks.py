from datetime import datetime
import logging
import time
import traceback
import uuid

from app.database.db import (
    create_job_event,
    get_image_by_id,
    get_inference_job,
    update_job_duration,
    update_job_status,
    upsert_food_result,
    upsert_inference_result,
)
from app.pipeline.food_pipeline import FoodRecognitionPipeline
from app.pipeline.stages.save_meal_history_stage import SaveMealHistoryStage
from app.services.food_result_builder import build_user_food_result
from app.services.model_metadata import get_current_pipeline_metadata
from app.services.temp_cleanup_service import TempCleanupService


logger = logging.getLogger(__name__)


def _write_job_event(
    *,
    job_id: str,
    user_id: str | None,
    event_type: str,
    message: str | None = None,
    metadata: dict | None = None,
):
    create_job_event({
        "id": str(uuid.uuid4()),
        "job_id": job_id,
        "user_id": user_id,
        "event_type": event_type,
        "message": message,
        "metadata": metadata,
        "created_at": datetime.now().isoformat(),
    })


def run_inference_job(
    *,
    job_id: str,
    image_id: str,
    user_id: str,
    plate: dict | None = None,
):
    """
    Background model execution for one inference job.

    Exceptions are persisted to inference_jobs.error_message and swallowed so
    a single failed model run does not crash the API server.
    """

    try:
        job = get_inference_job(job_id)

        if job is None:
            logger.error("Inference job not found: %s", job_id)
            return

        if job.get("status") == "cancelled":
            logger.info("Inference job was cancelled before processing: %s", job_id)
            return

        if job.get("cancel_requested"):
            update_job_status(
                job_id=job_id,
                status="cancelled",
                finished_at=datetime.now().isoformat(),
            )
            _write_job_event(
                job_id=job_id,
                user_id=user_id,
                event_type="job_cancelled",
                message="Inference job cancelled before processing",
            )
            return

        image_record = get_image_by_id(image_id)

        if image_record is None:
            update_job_status(
                job_id=job_id,
                status="failed",
                error_message="Image record not found",
                finished_at=datetime.now().isoformat(),
            )
            _write_job_event(
                job_id=job_id,
                user_id=user_id,
                event_type="job_failed",
                message="Image record not found",
            )
            return

        update_job_status(
            job_id=job_id,
            status="processing",
            started_at=datetime.now().isoformat(),
        )
        _write_job_event(
            job_id=job_id,
            user_id=user_id,
            event_type="job_processing_started",
            message="Inference processing started",
        )

        pipeline = FoodRecognitionPipeline()
        started_perf = time.perf_counter()
        inference_result = pipeline.run(
            image_path=image_record["storage_path"],
            job_id=job_id,
            plate_input=plate,
        )
        meal_history_context = {
            "job_id": job_id,
            "user_id": user_id,
            "image_id": image_id,
            "detections": inference_result.get("detections") or [],
            "nutrition": inference_result.get("nutrition") or {},
            "summary": inference_result.get("summary") or {},
            "stages": inference_result.get("stages") or {},
        }
        meal_history_context = SaveMealHistoryStage().run(meal_history_context)
        inference_result["meal_history"] = meal_history_context.get("meal_history")
        inference_result["nutrition_storage"] = meal_history_context.get("nutrition_storage")
        inference_result["summary"] = meal_history_context.get("summary") or inference_result.get("summary")
        inference_result["stages"] = meal_history_context.get("stages") or inference_result.get("stages")
        inference_duration_ms = round((time.perf_counter() - started_perf) * 1000, 3)
        model_versions = get_current_pipeline_metadata()

        current_job = get_inference_job(job_id) or {}
        if current_job.get("cancel_requested"):
            update_job_status(
                job_id=job_id,
                status="cancelled",
                finished_at=datetime.now().isoformat(),
            )
            update_job_duration(job_id, inference_duration_ms)
            _write_job_event(
                job_id=job_id,
                user_id=user_id,
                event_type="job_cancelled",
                message="Inference job cancelled after model execution",
                metadata={"inference_duration_ms": inference_duration_ms},
            )
            return

        raw_payload = inference_result.get("raw") or {}
        raw_payload["stages"] = inference_result.get("stages") or {}
        raw_payload["all_detections"] = inference_result.get(
            "all_detections",
            [],
        )
        raw_payload["hidden_detections"] = inference_result.get(
            "hidden_detections",
            [],
        )
        raw_payload["pipeline_version"] = model_versions.get("pipeline_version")
        raw_payload["model_versions"] = model_versions
        raw_payload["inference_duration_ms"] = inference_duration_ms

        upsert_inference_result({
            "id": str(uuid.uuid4()),
            "job_id": job_id,
            "user_id": user_id,
            "image_id": image_id,
            "summary": inference_result.get("summary"),
            "detections": inference_result.get("detections"),
            "crops": inference_result.get("crops"),
            "skipped_crops": inference_result.get("skipped_crops"),
            "classifications": inference_result.get("classifications"),
            "raw": raw_payload,
            "created_at": datetime.now().isoformat(),
        })

        user_food_result = build_user_food_result(
            job_id=job_id,
            user_id=user_id,
            image_id=image_id,
            inference_result=inference_result,
        )

        upsert_food_result(user_food_result)

        update_job_status(
            job_id=job_id,
            status="done",
            finished_at=datetime.now().isoformat(),
        )
        update_job_duration(job_id, inference_duration_ms)
        _write_job_event(
            job_id=job_id,
            user_id=user_id,
            event_type="job_done",
            message="Inference job completed",
            metadata={"inference_duration_ms": inference_duration_ms},
        )

    except Exception as exc:
        logger.exception("Inference job failed: %s", job_id)
        error_message = str(exc) or type(exc).__name__
        traceback_text = traceback.format_exc()
        logger.debug("Inference job traceback for %s:\n%s", job_id, traceback_text)

        update_job_status(
            job_id=job_id,
            status="failed",
            error_message=error_message,
            finished_at=datetime.now().isoformat(),
        )
        _write_job_event(
            job_id=job_id,
            user_id=user_id,
            event_type="job_failed",
            message=error_message,
            metadata={"exception_type": type(exc).__name__},
        )

    finally:
        try:
            cleanup_service = TempCleanupService()
            cleanup_result = cleanup_service.cleanup_job_temp_files(job_id)
            if get_inference_job(job_id) is not None:
                _write_job_event(
                    job_id=job_id,
                    user_id=user_id,
                    event_type="job_temp_cleanup_done",
                    message="Inference job temp cleanup completed",
                    metadata=cleanup_result,
                )
        except Exception as cleanup_error:
            logger.exception("Temp cleanup failed for inference job: %s", job_id)
            try:
                if get_inference_job(job_id) is not None:
                    _write_job_event(
                        job_id=job_id,
                        user_id=user_id,
                        event_type="job_temp_cleanup_failed",
                        message=str(cleanup_error) or type(cleanup_error).__name__,
                    )
            except Exception:
                logger.exception("Failed to write temp cleanup failure event: %s", job_id)
