"""Security-sensitive HTTP behaviour of the API (no authentication exists yet)."""

from pathlib import Path

import pytest

from src.api.app import create_app
from src.api.security import SECURITY_HEADERS
from src.api.settings import ALLOWED_HOSTS_ENV, DEFAULT_ALLOWED_HOSTS, ApiSettings
from src.storage.application_db import ApplicationDatabase
from tests.integration.api_client import TestClient

CASE = {"title": "t", "dataset_id": "d", "created_by": "a"}


@pytest.fixture
def app_db(tmp_path: Path) -> Path:
    return tmp_path / "application.sqlite"


@pytest.fixture
def client(app_db: Path) -> TestClient:
    return TestClient(create_app(ApiSettings(application_database=app_db)))


def case_count(path: Path) -> int:
    with ApplicationDatabase.open(path) as database:
        return len(database.list_cases())


# --- Host allowlist (DNS rebinding) ---------------------------------------------------


@pytest.mark.parametrize("host", ["evil.example", "localhost.evil.example", "10.0.0.5", ""])
def test_foreign_hosts_are_refused_before_anything_runs(
    client: TestClient, app_db: Path, host: str
) -> None:
    read = client.get("/health", headers={"Host": host})
    write = client.post("/cases", json=CASE, headers={"Host": host})

    assert read.status_code == write.status_code == 400
    assert not app_db.exists() or case_count(app_db) == 0


@pytest.mark.parametrize("host", ["localhost", "localhost:8080", "127.0.0.1", "127.0.0.1:8000"])
def test_local_hosts_are_served(client: TestClient, host: str) -> None:
    assert client.get("/health", headers={"Host": host}).status_code == 200


def test_allowed_hosts_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ALLOWED_HOSTS_ENV, " auditgraph.internal , 192.168.1.20 ,, ")

    settings = ApiSettings.from_environment()
    client = TestClient(create_app(settings))

    assert settings.allowed_hosts == ("auditgraph.internal", "192.168.1.20")
    assert client.get("/health", headers={"Host": "auditgraph.internal"}).status_code == 200
    assert client.get("/health", headers={"Host": "localhost"}).status_code == 400


def test_empty_allowed_hosts_fall_back_to_local_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ALLOWED_HOSTS_ENV, " , ")

    assert ApiSettings.from_environment().allowed_hosts == DEFAULT_ALLOWED_HOSTS


# --- Cross-site requests --------------------------------------------------------------


@pytest.mark.parametrize(
    "content_type",
    ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x"],
)
def test_simple_cross_site_posts_cannot_change_data(
    client: TestClient, app_db: Path, content_type: str
) -> None:
    # Content types a foreign page may send without a CORS preflight.
    response = client.post(
        "/cases",
        content=b'{"title": "t", "dataset_id": "d", "created_by": "a"}',
        headers={"Content-Type": content_type, "Origin": "https://evil.example"},
    )

    assert response.status_code == 422
    assert case_count(app_db) == 0


def test_no_cross_origin_access_is_granted(client: TestClient) -> None:
    preflight = client.options(
        "/cases",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    read = client.get("/health", headers={"Origin": "https://evil.example"})

    assert preflight.status_code == 405
    for response in (preflight, read):
        assert "access-control-allow-origin" not in response.headers


# --- Response headers -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "body", "status_code"),
    [
        ("get", "/health", None, 200),
        ("get", "/cases", None, 200),
        ("get", "/cases/CASE-000000000000", None, 404),
        ("post", "/cases", {"title": ""}, 422),
    ],
)
def test_responses_carry_security_headers(
    client: TestClient, method: str, path: str, body: object, status_code: int
) -> None:
    response = client.request(method, path, json=body)

    assert response.status_code == status_code
    for name, value in SECURITY_HEADERS.items():
        assert response.headers[name] == value


def test_server_errors_do_not_reveal_internals(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.duckdb"
    corrupt.write_bytes(b"not a database" * 50)
    client = TestClient(
        create_app(ApiSettings(financial_database=corrupt)), raise_server_exceptions=False
    )

    response = client.post("/audit/runs", json={"source": "database"})

    assert response.status_code == 503
    assert str(tmp_path) not in response.text
    assert "Traceback" not in response.text
