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
    from fastapi.testclient import TestClient

__all__ = ["TestClient"]
