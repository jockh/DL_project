from datetime import datetime
import logging
import time
import uuid

from fastapi import Request

from app.auth.security import get_token_subject
from app.database.request_log_db import create_request_log
from app.utils.request_info import get_client_ip, get_user_agent


logger = logging.getLogger(__name__)


SKIP_PATHS = {
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
    "/favicon.ico",
}


def _should_skip_request_log(path: str) -> bool:
    if path in SKIP_PATHS:
        return True

    return path.startswith("/static/")


def _get_user_id_from_request(request: Request) -> str | None:
    """
    Best-effort JWT subject extraction for logging.

    Invalid or expired tokens must never break the original API request, so all
    token parsing errors collapse to None.
    """

    authorization = request.headers.get("authorization")

    if not authorization:
        return None

    scheme, _, token = authorization.partition(" ")

    if scheme.lower() != "bearer" or not token:
        return None

    return get_token_subject(token)


def setup_request_logging_middleware(app):
    """
    Attach request logging middleware.

    This records request metadata only. It intentionally never reads or stores
    request bodies, passwords, access tokens, refresh tokens, or sensitive
    payloads.
    """

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = str(uuid.uuid4())
        start_time = time.perf_counter()
        response = None

        try:
            response = await call_next(request)
            return response

        finally:
            process_time_ms = (time.perf_counter() - start_time) * 1000

            if response is not None:
                response.headers["X-Request-ID"] = request_id

            if _should_skip_request_log(request.url.path):
                continue_response = None
            else:
                continue_response = True

            if continue_response:
                try:
                    create_request_log({
                        "id": str(uuid.uuid4()),
                        "user_id": _get_user_id_from_request(request),
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": (
                            response.status_code
                            if response is not None
                            else 500
                        ),
                        "ip_address": get_client_ip(request),
                        "user_agent": get_user_agent(request),
                        "request_id": request_id,
                        "process_time_ms": round(process_time_ms, 3),
                        "created_at": datetime.now().isoformat(),
                    })

                except Exception:
                    logger.exception("Failed to write request log")
