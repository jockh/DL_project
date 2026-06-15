from fastapi import Request


def get_client_ip(request: Request) -> str | None:
    """
    Get client IP.

    Development:
    - request.client.host is usually enough.

    Production:
    - X-Forwarded-For is only safe when your reverse proxy is trusted.
    """

    forwarded_for = request.headers.get("x-forwarded-for")

    if forwarded_for:
        return forwarded_for.split(",")[0].strip()

    if request.client:
        return request.client.host

    return None


def get_user_agent(request: Request) -> str | None:
    """
    Get User-Agent header.
    """

    return request.headers.get("user-agent")