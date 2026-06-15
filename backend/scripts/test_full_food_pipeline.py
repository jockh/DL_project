from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_nutrition_settings, get_volume_settings  # noqa: E402
from app.database.db import get_food_result_by_job_id, get_inference_result_by_job_id  # noqa: E402
from app.repositories.meal_repository import MealRepository  # noqa: E402
from app.services.openai_network_diagnostics import (  # noqa: E402
    connection_diagnostic_payload,
    probe_dns,
    probe_tcp,
    probe_tls,
)


DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_FRONTEND_URL = "http://127.0.0.1:5500/frontdend/"
DEFAULT_FRONTEND_ORIGIN = "http://127.0.0.1:5500"
DEFAULT_IMAGE = ROOT / "data" / "uploads" / "test_job_001" / "upload.jpg"
REQUIRED_STAGES = (
    "detect",
    "detection_deduplication",
    "crop",
    "classification",
    "review",
    "parallel_analysis",
    "volume",
    "nutrition_input",
    "nutrition",
    "meal_history",
)


class E2EError(RuntimeError):
    """Expected E2E validation failure."""


@dataclass
class HttpResponse:
    status: int
    body: Any
    headers: dict[str, str]


class ApiClient:
    def __init__(self, base_url: str, timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.access_token: str | None = None

    def get(self, path: str) -> HttpResponse:
        return self._request("GET", path)

    def post_json(self, path: str, payload: dict[str, Any]) -> HttpResponse:
        body = json.dumps(payload).encode("utf-8")
        return self._request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
        )

    def post_file(self, path: str, field_name: str, file_path: Path) -> HttpResponse:
        boundary = f"----codex-e2e-{uuid.uuid4().hex}"
        content_type = mimetypes.guess_type(file_path.name)[0] or "image/jpeg"
        payload = b"".join(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                (
                    f'Content-Disposition: form-data; name="{field_name}"; '
                    f'filename="{file_path.name}"\r\n'
                ).encode("utf-8"),
                f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
                file_path.read_bytes(),
                f"\r\n--{boundary}--\r\n".encode("utf-8"),
            ],
        )
        return self._request(
            "POST",
            path,
            body=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> HttpResponse:
        all_headers = dict(headers or {})
        if self.access_token:
            all_headers["Authorization"] = f"Bearer {self.access_token}"
        req = request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers=all_headers,
            method=method,
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                response_body = _read_json_response(response.read())
                return HttpResponse(
                    status=response.status,
                    body=response_body,
                    headers=dict(response.headers.items()),
                )
        except error.HTTPError as exc:
            response_body = _read_json_response(exc.read())
            return HttpResponse(
                status=exc.code,
                body=response_body,
                headers=dict(exc.headers.items()),
            )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run a real end-to-end food pipeline smoke test through FastAPI.",
    )
    parser.add_argument("--image", default=str(DEFAULT_IMAGE), help="Image path to upload.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--frontend-url", default=DEFAULT_FRONTEND_URL)
    parser.add_argument("--plate-diameter-cm", type=float, default=24.0)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--poll-interval-seconds", type=float, default=2.0)
    parser.add_argument("--start-server", action="store_true", help="Start uvicorn before testing.")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=8000)
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    report = build_initial_report(args=args, image_path=image_path)
    server_process: subprocess.Popen[str] | None = None

    try:
        if args.start_server:
            server_process = start_server(args.server_host, args.server_port)
            wait_for_health(args.base_url, args.timeout_seconds)

        result = run_e2e(
            base_url=args.base_url,
            image_path=image_path,
            plate_diameter_cm=args.plate_diameter_cm,
            timeout_seconds=args.timeout_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            frontend_url=args.frontend_url,
        )
        report.update(result)
    except Exception as exc:
        report["verified"] = False
        report["errors"].append(safe_error(exc))
    finally:
        if server_process is not None:
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_process.kill()

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("verified") is True else 1


def build_initial_report(*, args: argparse.Namespace, image_path: Path) -> dict[str, Any]:
    nutrition = get_nutrition_settings()
    volume = get_volume_settings()
    frontend_origin = _origin_from_url(args.frontend_url)
    return {
        "verified": False,
        "base_url": args.base_url,
        "frontend_url": args.frontend_url,
        "checks": {
            "python_executable": sys.executable,
            "cwd": str(ROOT),
            "env_file_exists": (ROOT / ".env").exists(),
            "image_exists": image_path.exists(),
            "frontend_origin": frontend_origin,
            "cors_expected_origin": DEFAULT_FRONTEND_ORIGIN,
            "openai": {
                "configured_enabled": nutrition.nutrition_enabled,
                "effective_enabled": nutrition.effectively_enabled,
                "api_key_configured": nutrition.has_api_key,
                "model_configured": nutrition.has_model,
                "model": nutrition.openai_nutrition_model or None,
            },
            "models": {
                "food_detector_exists": (ROOT / "models" / "food_detect.pt").exists(),
                "food_segmentation_exists": (ROOT / volume.food_seg_model_path).exists(),
                "plate_segmentation_exists": (ROOT / volume.plate_seg_model_path).exists(),
                "depth_exists": (ROOT / volume.depth_model_path).exists(),
            },
            "database_exists": (ROOT / "data" / "db" / "food_app.db").exists(),
        },
        "errors": [],
        "warnings": [],
    }


def run_e2e(
    *,
    base_url: str,
    image_path: Path,
    plate_diameter_cm: float,
    timeout_seconds: int,
    poll_interval_seconds: float,
    frontend_url: str,
) -> dict[str, Any]:
    if not image_path.exists():
        raise E2EError(f"Image not found: {image_path}")

    client = ApiClient(base_url=base_url, timeout=max(30, timeout_seconds))
    output: dict[str, Any] = {
        "verified": False,
        "health": {},
        "auth": {},
        "upload": {},
        "job": {},
        "stage_report": {},
        "nutrition": {},
        "nutrition_storage": {},
        "history": {},
        "database": {},
        "frontend": {
            "url": frontend_url,
            "api_base_url_expected": base_url,
        },
        "errors": [],
        "warnings": [],
    }

    health = client.get("/health")
    output["health"] = {
        "status_code": health.status,
        "status": _dig(health.body, "status"),
        "openai_nutrition": _dig(health.body, "features", "openai_nutrition"),
    }
    _require(health.status == 200, output, "health endpoint did not return 200")
    _require(_dig(health.body, "features", "openai_nutrition", "effective_enabled") is True, output, "OpenAI nutrition is not effectively enabled")

    openai_network = build_openai_network_report()
    output["openai_network"] = {
        "verified": openai_network.get("verified"),
        "dns": _dig(openai_network, "diagnostics", "dns"),
        "tcp": _dig(openai_network, "diagnostics", "tcp_443"),
        "tls": _dig(openai_network, "diagnostics", "tls_handshake"),
        "ca_bundle": openai_network.get("ca_bundle"),
    }
    _require(openai_network.get("verified") is True, output, "OpenAI network diagnostics not verified")

    email = f"codex-e2e-{uuid.uuid4().hex[:12]}@example.com"
    password = f"Codex{uuid.uuid4().hex[:12]}9"
    register = client.post_json(
        "/api/auth/register",
        {
            "email": email,
            "password": password,
            "username": f"codex_e2e_{uuid.uuid4().hex[:8]}",
            "full_name": "Codex E2E",
        },
    )
    _must(register.status in {200, 201}, output, f"register failed: HTTP {register.status}; body={_safe_compact_json(register.body)}")

    login = client.post_json("/api/auth/login", {"email": email, "password": password})
    _must(login.status == 200, output, f"login failed: HTTP {login.status}; body={_safe_compact_json(login.body)}")
    token = _dig(login.body, "data", "access_token")
    user_id = _dig(login.body, "data", "user", "id")
    _must(bool(token), output, "login did not return access token")
    _must(bool(user_id), output, "login did not return user id")
    client.access_token = str(token)
    output["auth"] = {"registered": True, "logged_in": True, "user_id": user_id}

    upload = client.post_file("/api/uploads/image", "file", image_path)
    _must(upload.status == 200, output, f"upload failed: HTTP {upload.status}; body={_safe_compact_json(upload.body)}")
    image_id = _dig(upload.body, "data", "image_id") or _dig(upload.body, "data", "id")
    _must(bool(image_id), output, "upload did not return image_id")
    output["upload"] = {"status_code": upload.status, "image_id": image_id}

    create_job = client.post_json(
        "/api/inference/jobs",
        {
            "image_id": image_id,
            "plate": {"size_option": "custom", "diameter_cm": plate_diameter_cm},
        },
    )
    _must(create_job.status == 200, output, f"create job failed: HTTP {create_job.status}; body={_safe_compact_json(create_job.body)}")
    job_id = _dig(create_job.body, "data", "job", "id")
    _must(bool(job_id), output, "create job did not return job id")
    output["job"] = {"job_id": job_id, "created": True}

    job_payload = poll_job(
        client=client,
        job_id=str(job_id),
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
    )
    job = _dig(job_payload, "data", "job") or {}
    result = _dig(job_payload, "data", "result") or {}
    food_result = _dig(job_payload, "data", "food_result") or {}
    output["job"].update(
        {
            "status": job.get("status"),
            "inference_duration_ms": job.get("inference_duration_ms"),
            "error_message": job.get("error_message"),
        },
    )
    _require(job.get("status") == "done", output, f"inference job status is {job.get('status')}")

    food_result_response = client.get(f"/api/inference/jobs/{job_id}/food-result")
    _require(food_result_response.status == 200, output, f"food-result failed: HTTP {food_result_response.status}")
    food_result = _dig(food_result_response.body, "data", "food_result") or food_result
    summary = food_result.get("summary") or result.get("summary") or {}
    detections = result.get("detections") or food_result.get("items") or []
    raw = result.get("raw") or {}
    stages = (result.get("raw") or {}).get("stages") or result.get("stages") or {}
    nutrition_input = raw.get("nutrition_input") or {}

    output["stage_report"] = build_stage_report(stages)
    validate_stage_report(output["stage_report"], output)

    nutrition = (
        raw.get("nutrition")
        or result.get("nutrition")
        or food_result.get("nutrition")
        or summary.get("nutrition")
        or {}
    )
    nutrition_storage = food_result.get("nutrition_storage") or summary.get("nutrition_storage") or {}
    output["nutrition"] = summarize_nutrition(nutrition, detections)
    output["nutrition_storage"] = nutrition_storage
    output["uncertain_items"] = summarize_uncertain_items(
        nutrition_input=nutrition_input,
        nutrition=nutrition,
    )
    validate_nutrition(output["nutrition"], nutrition_storage, output)

    database_report = validate_database(job_id=str(job_id), user_id=str(user_id))
    output["database"] = database_report
    _require(database_report["food_result_found"], output, "food_results row was not found")
    _require(database_report["inference_result_found"], output, "inference_results row was not found")

    meal_id = nutrition_storage.get("meal_id") or database_report.get("meal_id")
    _require(bool(meal_id), output, "nutrition storage did not return meal_id")
    history_list = client.get("/api/nutrition/history")
    _require(history_list.status == 200, output, f"history list failed: HTTP {history_list.status}")
    history_detail = client.get(f"/api/nutrition/history/{meal_id}")
    _require(history_detail.status == 200, output, f"history detail failed: HTTP {history_detail.status}")
    output["history"] = {
        "list_status_code": history_list.status,
        "detail_status_code": history_detail.status,
        "meal_id": meal_id,
        "list_contains_meal": meal_id in [item.get("meal_id") for item in (history_list.body.get("items") or [])],
        "detail_item_count": len(history_detail.body.get("items") or []),
        "detail_controversial_count": _count_status(history_detail.body.get("items") or [], "controversial"),
        "detail_unknown_count": _count_status(history_detail.body.get("items") or [], "unknown"),
        "detail_has_advice": bool(history_detail.body.get("meal_advice")),
        "totals": history_detail.body.get("totals"),
    }
    _require(output["history"]["list_contains_meal"], output, "history list does not contain created meal")
    _require(output["history"]["detail_item_count"] > 0, output, "history detail has no meal_items")
    validate_uncertain_round_trip(output, output["uncertain_items"], output["history"], database_report)

    output["verified"] = not output["errors"]
    output["pipeline_status"] = "succeeded" if output["verified"] else "failed"
    output["nutrition_status"] = output["nutrition"].get("status")
    output["nutrition_storage_status"] = nutrition_storage.get("status")
    output["history_round_trip"] = output["history"].get("list_contains_meal") is True
    return output


def build_stage_report(stages: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {"present": {}, "missing": [], "failed": []}
    for stage_name in REQUIRED_STAGES:
        stage = stages.get(stage_name)
        report["present"][stage_name] = stage is not None
        if stage is None:
            report["missing"].append(stage_name)
            continue
        status = stage.get("status")
        error = stage.get("error") or stage.get("error_code")
        report[stage_name] = {
            "started": stage.get("started", True),
            "finished": stage.get("finished", status in {"succeeded", "success", "completed"}),
            "status": status,
            "duration_ms": stage.get("duration_ms") or stage.get("latency_ms"),
            "error_code": _extract_error_code(error),
        }
        if status in {"failed", "error"} or error:
            report["failed"].append(stage_name)
    dedup = stages.get("detection_deduplication") or {}
    report["detection_deduplication"] = {
        **(report.get("detection_deduplication") or {}),
        "input_count": dedup.get("input_count"),
        "output_count": dedup.get("kept_count") or dedup.get("output_count"),
        "removed_count": dedup.get("removed_count"),
    }
    return report


def validate_stage_report(stage_report: dict[str, Any], output: dict[str, Any]) -> None:
    for stage_name in stage_report.get("missing", []):
        _require(False, output, f"missing stage: {stage_name}")
    for stage_name in stage_report.get("failed", []):
        _require(False, output, f"failed stage: {stage_name}")


def summarize_nutrition(nutrition: dict[str, Any], detections: list[dict[str, Any]]) -> dict[str, Any]:
    items = nutrition.get("items") or []
    totals = nutrition.get("totals") or {}
    item_indices = [item.get("detection_index") for item in items]
    detection_indices = [det.get("detection_index") for det in detections if det.get("detection_index") is not None]
    return {
        "status": nutrition.get("status"),
        "provider": nutrition.get("provider"),
        "request_count": nutrition.get("request_count"),
        "item_count": len(items),
        "detection_indices": detection_indices,
        "nutrition_detection_indices": item_indices,
        "has_items": len(items) > 0,
        "has_totals": bool(totals),
        "has_meal_advice": bool(nutrition.get("meal_advice")),
        "totals": totals,
        "sample_item": items[0] if items else None,
        "error": nutrition.get("error"),
    }


def validate_nutrition(
    nutrition: dict[str, Any],
    nutrition_storage: dict[str, Any],
    output: dict[str, Any],
) -> None:
    _require(nutrition.get("status") == "succeeded", output, f"nutrition status is {nutrition.get('status')}")
    _require(nutrition.get("provider") == "openai", output, "nutrition provider is not openai")
    _require(nutrition.get("request_count") == 1, output, "OpenAI request_count is not 1")
    _require(nutrition.get("has_items") is True, output, "nutrition has no items")
    _require(nutrition.get("has_totals") is True, output, "nutrition totals missing")
    _require(nutrition.get("has_meal_advice") is True, output, "meal advice missing")
    _require(nutrition_storage.get("status") == "succeeded", output, "nutrition_storage did not succeed")


def summarize_uncertain_items(
    *,
    nutrition_input: dict[str, Any],
    nutrition: dict[str, Any],
) -> dict[str, Any]:
    input_foods = nutrition_input.get("foods") or []
    output_items = nutrition.get("items") or []
    return {
        "controversial_input_count": _count_status(input_foods, "controversial"),
        "unknown_input_count": _count_status(input_foods, "unknown"),
        "controversial_nutrition_output_count": _count_status(output_items, "controversial"),
        "unknown_nutrition_output_count": _count_status(output_items, "unknown"),
    }


def validate_uncertain_round_trip(
    output: dict[str, Any],
    uncertain: dict[str, Any],
    history: dict[str, Any],
    database: dict[str, Any],
) -> None:
    if uncertain["controversial_input_count"] > 0:
        _require(
            uncertain["controversial_nutrition_output_count"] > 0,
            output,
            "controversial input did not produce controversial nutrition output",
        )
        _require(
            history.get("detail_controversial_count", 0) > 0,
            output,
            "controversial nutrition item did not round-trip through history detail",
        )
        _require(
            database.get("controversial_meal_item_count", 0) > 0,
            output,
            "controversial nutrition item was not persisted to meal_items",
        )
    if uncertain["unknown_input_count"] > 0:
        _require(
            uncertain["unknown_nutrition_output_count"] > 0,
            output,
            "unknown input did not produce unknown nutrition output",
        )
        _require(
            history.get("detail_unknown_count", 0) > 0,
            output,
            "unknown nutrition item did not round-trip through history detail",
        )
        _require(
            database.get("unknown_meal_item_count", 0) > 0,
            output,
            "unknown nutrition item was not persisted to meal_items",
        )


def validate_database(*, job_id: str, user_id: str) -> dict[str, Any]:
    inference_result = get_inference_result_by_job_id(job_id)
    food_result = get_food_result_by_job_id(job_id)
    repository = MealRepository()
    meals, _total = repository.list_user_meals(
        user_id=user_id,
        page=1,
        page_size=20,
        sort_order="desc",
    )
    matched_meal = next((meal for meal in meals if meal.get("job_id") == job_id), None)
    meal_items = repository.get_meal_items(matched_meal["id"]) if matched_meal else []
    return {
        "inference_result_found": inference_result is not None,
        "food_result_found": food_result is not None,
        "meal_found": matched_meal is not None,
        "meal_id": matched_meal.get("id") if matched_meal else None,
        "meal_item_count": len(meal_items),
        "controversial_meal_item_count": _count_status(meal_items, "controversial"),
        "unknown_meal_item_count": _count_status(meal_items, "unknown"),
        "nutrition_status": matched_meal.get("nutrition_status") if matched_meal else None,
        "total_calories_kcal": matched_meal.get("total_calories_kcal") if matched_meal else None,
    }


def _count_status(items: list[dict[str, Any]], status: str) -> int:
    return sum(1 for item in items if item.get("decision_status") == status)


def build_openai_network_report() -> dict[str, Any]:
    dns = probe_dns()
    tcp = probe_tcp()
    tls = probe_tls()
    base = connection_diagnostic_payload()
    verified = all(
        item.get("status") == "succeeded"
        for item in (dns, tcp, tls)
    )
    return {
        "verified": verified,
        "diagnostics": {
            "dns": dns,
            "tcp_443": tcp,
            "tls_handshake": tls,
        },
        "ca_bundle": base.get("ca_bundle"),
    }


def poll_job(
    *,
    client: ApiClient,
    job_id: str,
    timeout_seconds: int,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    last_payload: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/inference/jobs/{job_id}")
        if response.status != 200:
            raise E2EError(
                "job polling failed: "
                f"HTTP {response.status}; body={_safe_compact_json(response.body)}"
            )
        last_payload = response.body
        status = _dig(last_payload, "data", "job", "status")
        if status in {"done", "failed", "cancelled"}:
            return last_payload
        time.sleep(poll_interval_seconds)
    raise E2EError(f"Timed out waiting for job {job_id}; last={last_payload}")


def start_server(host: str, port: int) -> subprocess.Popen[str]:
    if _port_open(host, port):
        raise E2EError(f"Port already in use: {host}:{port}")
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            host,
            "--port",
            str(port),
        ],
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_for_health(base_url: str, timeout_seconds: int) -> None:
    client = ApiClient(base_url=base_url, timeout=5)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            response = client.get("/health")
            if response.status == 200:
                return
        except Exception:
            pass
        time.sleep(1)
    raise E2EError(f"Server did not become healthy: {base_url}")


def _read_json_response(payload: bytes) -> Any:
    if not payload:
        return None
    text = payload.decode("utf-8", errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw_text": text}


def _require(condition: bool, output: dict[str, Any], message: str) -> None:
    if not condition:
        output.setdefault("errors", []).append(message)


def _must(condition: bool, output: dict[str, Any], message: str) -> None:
    if not condition:
        _require(False, output, message)
        raise E2EError(message)


def _dig(value: Any, *keys: str) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _extract_error_code(error: Any) -> str | None:
    if isinstance(error, dict):
        return error.get("code") or error.get("error_code") or error.get("type")
    if isinstance(error, str):
        return error
    return None


def _origin_from_url(url: str) -> str:
    if url.startswith("http://127.0.0.1:5500"):
        return DEFAULT_FRONTEND_ORIGIN
    return url.rstrip("/").removesuffix("/frontdend")


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def safe_error(exc: Exception) -> dict[str, str]:
    message = str(exc) or type(exc).__name__
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        message = message.replace(openai_key, "[redacted]")
    return {"type": type(exc).__name__, "message": message}


def _safe_compact_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))[:1000]
    except Exception:
        return repr(value)[:1000]


if __name__ == "__main__":
    raise SystemExit(main())
