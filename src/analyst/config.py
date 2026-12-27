"""Settings, read from environment variables or a local .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # hide_input_in_errors: a bad value must not print a password in the error message
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True, env_ignore_empty=True
    )

    app_database_url: SecretStr

    # The sample databases, opened by the read-only user
    demo_database_url: SecretStr | None = None

    # Empty until a key is set: the app then starts, but can't answer questions
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-helium"
    gemini_thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] = "low"
    model_rpm: int = Field(default=10, ge=1)
    model_rpd: int = Field(default=250, ge=1)

    max_active_runs: int = Field(default=3, ge=1)

    upload_dir: Path = Path("data/uploads")

    # Per IP address
    questions_per_minute: int = Field(default=5, ge=1)
    questions_per_day: int = Field(default=40, ge=1)
    uploads_per_hour: int = Field(default=5, ge=1)
    # How many proxies stand in front of the app. With 0, X-Forwarded-For is ignored: a visitor
    # who reaches the app directly could write any address there
    trusted_proxies: int = Field(default=0, ge=0)

    # True where the site uses HTTPS: the session cookie is then never sent without it
    cookie_secure: bool = False
