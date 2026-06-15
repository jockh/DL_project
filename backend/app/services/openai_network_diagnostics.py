from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import socket
import ssl


OPENAI_API_HOST = "api.openai.com"
OPENAI_API_PORT = 443


def proxy_configured() -> dict[str, bool]:
    return {
        "HTTP_PROXY": bool(os.getenv("HTTP_PROXY") or os.getenv("http_proxy")),
        "HTTPS_PROXY": bool(os.getenv("HTTPS_PROXY") or os.getenv("https_proxy")),
    }


def ca_bundle_status() -> dict[str, Any]:
    openai_ca_bundle = os.getenv("OPENAI_CA_BUNDLE")
    ssl_cert_file = os.getenv("SSL_CERT_FILE")
    requests_ca_bundle = os.getenv("REQUESTS_CA_BUNDLE")
    certifi_path = None
    truststore_available = False
    try:
        import certifi

        certifi_path = certifi.where()
    except Exception:
        certifi_path = None
    try:
        import truststore  # noqa: F401

        truststore_available = True
    except Exception:
        truststore_available = False

    if openai_ca_bundle:
        verify_source = "OPENAI_CA_BUNDLE"
    elif ssl_cert_file:
        verify_source = "SSL_CERT_FILE"
    elif requests_ca_bundle:
        verify_source = "REQUESTS_CA_BUNDLE"
    elif truststore_available:
        verify_source = "windows_truststore"
    elif certifi_path:
        verify_source = "certifi"
    else:
        verify_source = "openssl_default"

    return {
        "OPENAI_CA_BUNDLE_configured": bool(openai_ca_bundle),
        "OPENAI_CA_BUNDLE_exists": Path(openai_ca_bundle).exists() if openai_ca_bundle else False,
        "SSL_CERT_FILE_configured": bool(ssl_cert_file),
        "SSL_CERT_FILE_exists": Path(ssl_cert_file).exists() if ssl_cert_file else False,
        "REQUESTS_CA_BUNDLE_configured": bool(requests_ca_bundle),
        "REQUESTS_CA_BUNDLE_exists": Path(requests_ca_bundle).exists() if requests_ca_bundle else False,
        "certifi_available": bool(certifi_path),
        "certifi_path": certifi_path,
        "truststore_available": truststore_available,
        "verify_source": verify_source,
    }


def resolve_verify_path() -> Any:
    """Return an httpx/OpenAI verify value without disabling verification."""

    for name in ("OPENAI_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        value = os.getenv(name)
        if value and Path(value).exists():
            return value
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        pass
    try:
        import certifi

        return certifi.where()
    except Exception:
        return True


def safe_exception_summary(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    redacted = []
    for token in text.split():
        if token.lower().startswith("sk-") or "authorization" in token.lower():
            redacted.append("[redacted]")
        else:
            redacted.append(token)
    return " ".join(redacted)[:500]


def classify_connection_error(exc: BaseException) -> str:
    text = safe_exception_summary(exc).lower()
    chain = _exception_chain_text(exc)

    if "certificate_verify_failed" in chain or "ssl: certificate_verify_failed" in chain:
        return "openai_ssl_certificate_error"
    if "name or service not known" in chain or "getaddrinfo failed" in chain or "nodename nor servname" in chain:
        return "openai_dns_resolution_error"
    if "proxy" in chain:
        return "openai_proxy_error"
    if "connect timeout" in chain or "timed out while connecting" in chain:
        return "openai_connect_timeout"
    if "read timeout" in chain or "timed out while reading" in chain:
        return "openai_read_timeout"
    if "network is unreachable" in chain or "no route to host" in chain:
        return "openai_network_unreachable"
    if "connection reset" in chain or "forcibly closed" in chain:
        return "openai_connection_reset"
    if "timeout" in text:
        return "openai_connect_timeout"
    return "openai_unknown_connection_error"


def connection_diagnostic_payload(exc: BaseException | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "target_host": OPENAI_API_HOST,
        "target_port": OPENAI_API_PORT,
        "proxy_configured": any(proxy_configured().values()),
        "proxies": proxy_configured(),
        "ca_bundle": ca_bundle_status(),
    }
    if exc is not None:
        payload["exception_class"] = type(exc).__name__
        payload["safe_exception_summary"] = safe_exception_summary(exc)
        payload["classified_error_code"] = classify_connection_error(exc)
    return payload


def probe_dns(host: str = OPENAI_API_HOST) -> dict[str, Any]:
    try:
        addresses = sorted({item[-1][0] for item in socket.getaddrinfo(host, None)})
        return {"status": "succeeded", "addresses": addresses[:5], "error": None}
    except Exception as exc:
        return {
            "status": "failed",
            "addresses": [],
            "error": {
                "code": classify_connection_error(exc),
                "exception_class": type(exc).__name__,
                "message": safe_exception_summary(exc),
            },
        }


def probe_tcp(host: str = OPENAI_API_HOST, port: int = OPENAI_API_PORT, timeout: float = 10.0) -> dict[str, Any]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return {"status": "succeeded", "error": None}
    except Exception as exc:
        return {
            "status": "failed",
            "error": {
                "code": classify_connection_error(exc),
                "exception_class": type(exc).__name__,
                "message": safe_exception_summary(exc),
            },
        }


def probe_tls(host: str = OPENAI_API_HOST, port: int = OPENAI_API_PORT, timeout: float = 10.0) -> dict[str, Any]:
    verify_path = resolve_verify_path()
    try:
        if isinstance(verify_path, ssl.SSLContext):
            context = verify_path
        else:
            context = ssl.create_default_context(cafile=verify_path if isinstance(verify_path, str) else None)
        with socket.create_connection((host, port), timeout=timeout) as sock:
            with context.wrap_socket(sock, server_hostname=host) as tls:
                cert = tls.getpeercert()
                return {
                    "status": "succeeded",
                    "tls_version": tls.version(),
                    "subject": cert.get("subject", []),
                    "issuer": cert.get("issuer", []),
                    "error": None,
                }
    except Exception as exc:
        return {
            "status": "failed",
            "error": {
                "code": classify_connection_error(exc),
                "exception_class": type(exc).__name__,
                "message": safe_exception_summary(exc),
            },
        }


def _exception_chain_text(exc: BaseException) -> str:
    parts = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return " | ".join(parts).lower()
