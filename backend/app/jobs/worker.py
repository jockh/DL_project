import logging

from app.jobs.queue import get_redis_connection
from app.jobs.queue_config import INFERENCE_QUEUE_NAME, REDIS_URL


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    try:
        from rq import Worker
    except Exception as exc:
        raise RuntimeError("rq package is required to run the worker") from exc

    conn = get_redis_connection()
    logger.info(
        "Starting RQ worker. queue=%s redis=%s",
        INFERENCE_QUEUE_NAME,
        REDIS_URL,
    )
    worker = Worker([INFERENCE_QUEUE_NAME], connection=conn)
    worker.work()


if __name__ == "__main__":
    main()
