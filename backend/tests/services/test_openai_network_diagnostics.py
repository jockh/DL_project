import ssl

from app.services.openai_network_diagnostics import (
    ca_bundle_status,
    classify_connection_error,
    connection_diagnostic_payload,
    proxy_configured,
    safe_exception_summary,
)


def test_classifies_ssl_certificate_error():
    exc = ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED")

    assert classify_connection_error(exc) == "openai_ssl_certificate_error"


def test_classifies_dns_error():
    exc = OSError("getaddrinfo failed")

    assert classify_connection_error(exc) == "openai_dns_resolution_error"


def test_safe_exception_summary_redacts_key_like_tokens():
    summary = safe_exception_summary(RuntimeError("failed with sk-secret Authorization header"))

    assert "sk-secret" not in summary
    assert "Authorization" not in summary


def test_connection_diagnostic_payload_has_safe_environment_shape():
    payload = connection_diagnostic_payload(RuntimeError("connection reset by peer"))

    assert payload["target_host"] == "api.openai.com"
    assert payload["classified_error_code"] == "openai_connection_reset"
    assert "ca_bundle" in payload
    assert isinstance(proxy_configured()["HTTP_PROXY"], bool)
    assert isinstance(ca_bundle_status()["certifi_available"], bool)
