import os

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

QUEUE_BACKEND = os.getenv("QUEUE_BACKEND", "background").strip().lower()
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
INFERENCE_QUEUE_NAME = os.getenv("INFERENCE_QUEUE_NAME", "food_inference")
RQ_JOB_TIMEOUT_SECONDS = int(os.getenv("RQ_JOB_TIMEOUT_SECONDS", "1800"))
RQ_RESULT_TTL_SECONDS = int(os.getenv("RQ_RESULT_TTL_SECONDS", "86400"))
RQ_FAILURE_TTL_SECONDS = int(os.getenv("RQ_FAILURE_TTL_SECONDS", "604800"))


def is_redis_queue_enabled() -> bool:
    return QUEUE_BACKEND == "redis"
