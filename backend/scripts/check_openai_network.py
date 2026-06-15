from __future__ import annotations

import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.openai_network_diagnostics import (  # noqa: E402
    OPENAI_API_HOST,
    OPENAI_API_PORT,
    ca_bundle_status,
    probe_dns,
    probe_tcp,
    probe_tls,
    proxy_configured,
)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> int:
    dns = probe_dns()
    tcp = probe_tcp()
    tls = probe_tls()
    success = dns["status"] == "succeeded" and tcp["status"] == "succeeded" and tls["status"] == "succeeded"

    payload = {
        "target_host": OPENAI_API_HOST,
        "target_port": OPENAI_API_PORT,
        "verified": success,
        "diagnostics": {
            "dns": dns,
            "tcp_443": tcp,
            "tls_handshake": tls,
            "api_host_reachability": {
                "status": "succeeded" if success else "failed",
            },
        },
        "environment": {
            "proxy_configured": any(proxy_configured().values()),
            "proxies": proxy_configured(),
            "ca_bundle": ca_bundle_status(),
        },
        "versions": {
            "openai": _package_version("openai"),
            "httpx": _package_version("httpx"),
            "certifi": _package_version("certifi"),
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
