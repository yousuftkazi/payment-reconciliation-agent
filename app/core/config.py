from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.currency import validate_currency_code


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://recon:recon@localhost:5432/recon_db"
    test_database_url: str | None = None
    db_connect_timeout_seconds: int = Field(default=3, gt=0)
    approval_threshold_minor: int = Field(default=50_000, gt=0)
    approval_threshold_currency: str = "EUR"
    idempotency_ttl_hours: int = Field(default=24, gt=0)
    default_tenant_id: str = "tenant_synth_b2b_001"

    @field_validator("approval_threshold_currency")
    @classmethod
    def _validate_threshold_currency(cls, value: str) -> str:
        return validate_currency_code(value)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
