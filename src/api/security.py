"""HTTP-level protections for an API that has no authentication yet.

* **Host allowlist.** Requests whose ``Host`` header is not in
  ``ApiSettings.allowed_hosts`` get HTTP 400. Without it, a web page could use DNS
  rebinding (its own domain resolving to 127.0.0.1) to read financial data from, or start
  paid AI investigations on, an API running on the reviewer's machine. Browsers cannot
  forge the ``Host`` header, so the check holds even though the request is "same-origin".
* **Response headers.** ``nosniff`` (JSON and Markdown that quote model output are never
  interpreted as HTML), ``no-store`` (financial data is not kept in browser caches) and
  ``frame-ancestors 'none'``.

Cross-site form posts are already refused: JSON bodies must be sent as
``application/json``, which a foreign page cannot do without a CORS preflight, and no
CORS origins are allowed.
"""

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
}


def install_security(application: FastAPI, allowed_hosts: tuple[str, ...]) -> None:
    @application.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    # Added last so it runs first: a rejected host never reaches the application.
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
