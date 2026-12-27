import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from testcontainers.community.postgres import PostgresContainer

from analyst.config import Settings
from analyst.main import create_app

INIT_SQL = Path(__file__).parent.parent / "docker" / "postgres" / "init.sql"


@dataclass
class Postgres:
    """A real PostgreSQL, prepared by the same init.sql as in Docker Compose."""

    container: PostgresContainer

    def url(self, database: str, user: str = "analyst", password: str = "app-password") -> str:
        host = self.container.get_container_host_ip()
        port = self.container.get_exposed_port(5432)
        return f"postgresql://{user}:{password}@{host}:{port}/{database}"

    def reader_url(self, database: str = "demo") -> str:
        return self.url(database, "demo_reader", "reader-password")


@pytest.fixture(scope="session")
def postgres() -> Iterator[Postgres]:
    container = (
        PostgresContainer(
            "postgres:18-alpine",
            username="analyst",
            password="app-password",
            dbname="app",
            driver=None,
        )
        .with_env("DEMO_READER_PASSWORD", "reader-password")
        .with_volume_mapping(str(INIT_SQL), "/docker-entrypoint-initdb.d/init.sql", "ro")
    )
    with container:
        yield Postgres(container)


@pytest.fixture
def client(postgres: Postgres) -> Iterator[TestClient]:
    settings = Settings(_env_file=None, app_database_url=postgres.url("app"))
    with TestClient(create_app(settings)) as client:
        yield client


@pytest.fixture(autouse=True)
def no_settings_from_this_computer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests must not depend on a developer's own environment."""
    example = (Path(__file__).parent.parent / ".env.example").read_text()
    for name in re.findall(r"^([A-Z_]+)=", example, re.MULTILINE):
        monkeypatch.delenv(name, raising=False)
    # The app cleans up its upload folder, so it must never see the real one
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))


@pytest.fixture
def empty_database(postgres: Postgres) -> Iterator[str]:
    """The address of a new, empty database."""
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(postgres.url("app"), autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        yield postgres.url(name)
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    """Async tests are marked with pytest.mark.anyio and run on asyncio."""
    return "asyncio"
