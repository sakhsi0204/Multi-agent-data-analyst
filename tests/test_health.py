import time

import pytest
from fastapi.testclient import TestClient

from analyst.config import Settings
from analyst.main import create_app

HEALTHY = {"status": "ok", "database": "up"}
UNAVAILABLE = {"status": "unavailable", "database": "down"}


@pytest.fixture
def client_without_database():
    # Port 1 is never a PostgreSQL server
    url = "postgresql://analyst:top-secret@127.0.0.1:1/app"
    with TestClient(create_app(Settings(_env_file=None, app_database_url=url))) as client:
        yield client


@pytest.mark.docker
def test_healthy_when_the_database_answers(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert (response.status_code, response.json()) == (200, HEALTHY)


def test_app_starts_without_a_database_and_reports_it(client_without_database, caplog) -> None:
    response = client_without_database.get("/api/v1/health")
    assert (response.status_code, response.json()) == (503, UNAVAILABLE)
    assert "top-secret" not in response.text + caplog.text


@pytest.mark.docker
def test_notices_a_frozen_database_and_recovers(client: TestClient, postgres) -> None:
    assert client.get("/api/v1/health").status_code == 200
    container = postgres.container.get_wrapped_container()
    container.pause()
    try:
        started = time.monotonic()
        response = client.get("/api/v1/health")
        assert (response.status_code, response.json()) == (503, UNAVAILABLE)
        assert time.monotonic() - started < 4
    finally:
        container.unpause()

    deadline = time.monotonic() + 20
    while client.get("/api/v1/health").status_code != 200:
        assert time.monotonic() < deadline, "the app did not recover"
        time.sleep(0.2)


def test_docs_list_the_health_endpoint(client_without_database) -> None:
    assert client_without_database.get("/docs").status_code == 200
    paths = client_without_database.get("/openapi.json").json()["paths"]
    assert "/api/v1/health" in paths
