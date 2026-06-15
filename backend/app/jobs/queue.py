import logging

from app.jobs.exceptions import QueueEnqueueError, QueueUnavailableError
from app.jobs.queue_config import (
    INFERENCE_QUEUE_NAME,
    QUEUE_BACKEND,
    REDIS_URL,
    RQ_FAILURE_TTL_SECONDS,
    RQ_JOB_TIMEOUT_SECONDS,
    RQ_RESULT_TTL_SECONDS,
    is_redis_queue_enabled,
)


logger = logging.getLogger(__name__)


def get_redis_connection():
    if not is_redis_queue_enabled():
        return None

    try:
        import redis
    except Exception as exc:
        raise QueueUnavailableError("redis package is not installed") from exc

    try:
        conn = redis.Redis.from_url(REDIS_URL)
        conn.ping()
        return conn
    except Exception as exc:
        raise QueueUnavailableError("Redis is unavailable") from exc


def is_queue_available() -> bool:
    if not is_redis_queue_enabled():
        return True

    try:
        get_redis_connection()
        return True
    except QueueUnavailableError:
        return False


def enqueue_inference_job(
    job_id: str,
    image_id: str,
    user_id: str,
    plate: dict | None = None,
) -> dict:
    if not is_redis_queue_enabled():
        return {
            "backend": "background",
            "queue_name": None,
            "rq_job_id": None,
            "enqueued": False,
        }

    try:
        from rq import Queue
    except Exception as exc:
        raise QueueUnavailableError("rq package is not installed") from exc

    try:
        conn = get_redis_connection()
        from app.jobs.inference_tasks import run_inference_job

        queue = Queue(INFERENCE_QUEUE_NAME, connection=conn)
        rq_job = queue.enqueue(
            run_inference_job,
            kwargs={
                "job_id": job_id,
                "image_id": image_id,
                "user_id": user_id,
                "plate": plate,
            },
            job_timeout=RQ_JOB_TIMEOUT_SECONDS,
            result_ttl=RQ_RESULT_TTL_SECONDS,
            failure_ttl=RQ_FAILURE_TTL_SECONDS,
        )
        return {
            "backend": "redis",
            "queue_name": INFERENCE_QUEUE_NAME,
            "rq_job_id": rq_job.id,
            "enqueued": True,
        }
    except QueueUnavailableError:
        raise
    except Exception as exc:
        logger.exception("Failed to enqueue inference job")
        raise QueueEnqueueError("Failed to enqueue inference job") from exc


def get_queue_status() -> dict:
    if not is_redis_queue_enabled():
        return {
            "backend": "background",
            "redis_connected": False,
            "queue_name": None,
            "queued_jobs": 0,
            "failed_jobs": 0,
        }

    try:
        from rq import Queue
        from rq.registry import FailedJobRegistry

        conn = get_redis_connection()
        queue = Queue(INFERENCE_QUEUE_NAME, connection=conn)
        failed = FailedJobRegistry(queue=queue)
        return {
            "backend": "redis",
            "redis_connected": True,
            "queue_name": INFERENCE_QUEUE_NAME,
            "queued_jobs": len(queue),
            "failed_jobs": len(failed),
        }
    except Exception as exc:
        return {
            "backend": "redis",
            "redis_connected": False,
            "queue_name": INFERENCE_QUEUE_NAME,
            "queued_jobs": 0,
            "failed_jobs": 0,
            "error": str(exc),
        }
