import pytest
from pydantic import ValidationError

from analyst.config import Settings


def test_database_url_is_required() -> None:
    with pytest.raises(ValidationError, match="app_database_url"):
        Settings(_env_file=None)


def test_empty_database_url_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    with pytest.raises(ValidationError, match="app_database_url"):
        Settings(_env_file=None)


def test_password_is_hidden_when_settings_are_printed() -> None:
    settings = Settings(_env_file=None, app_database_url="postgresql://u:top-secret@h/app")
    assert "top-secret" not in f"{settings!r} {settings}"


def test_env_example_starts_the_app() -> None:
    assert Settings(_env_file=".env.example").app_database_url.get_secret_value().endswith("/app")


def test_api_key_is_hidden_when_settings_are_printed() -> None:
    settings = Settings(
        _env_file=None, app_database_url="postgresql://h/app", gemini_api_key="top-secret"
    )
    assert "top-secret" not in f"{settings!r} {settings}"


@pytest.mark.parametrize(
    "name",
    [
        "model_rpm",
        "model_rpd",
        "max_active_runs",
        "questions_per_minute",
        "questions_per_day",
        "uploads_per_hour",
    ],
)
def test_a_limit_of_zero_calls_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match=name):
        Settings(_env_file=None, app_database_url="postgresql://h/app", **{name: 0})
