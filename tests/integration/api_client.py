"""FastAPI TestClient import for the API tests.

Starlette 1.10 warns that driving ``TestClient`` with ``httpx`` is deprecated in favour
of a separate ``httpx2`` package. Until that dependency is reviewed and adopted, the
warning is silenced here - for this import only, and only this warning - so the rest
of the suite keeps treating warnings as errors.
"""

import warnings

from starlette.exceptions import StarletteDeprecationWarning

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Using `httpx` with `starlette.testclient` is deprecated",
        category=StarletteDeprecationWarning,
    )
    from fastapi.testclient import TestClient as _TestClient


class TestClient(_TestClient):
    """``TestClient`` addressing the API as ``http://localhost``, an allowed host."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        kwargs.setdefault("base_url", "http://localhost")
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]


__all__ = ["TestClient"]
