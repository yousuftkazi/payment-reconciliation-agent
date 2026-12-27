from functools import lru_cache
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.core.currency import validate_currency_code

_ALLOWED_JWT_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})
_MIN_JWT_SECRET_LENGTH = 32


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

    llm_provider: str = "gemini"
    llm_model: str = "gemini-helium"
    gemini_api_key: SecretStr | None = None
    llm_timeout_ms: int = Field(default=30_000, gt=0)
    llm_max_retries: int = Field(default=3, ge=1, le=10)
    llm_explanation_enabled: bool = True

    mcp_allowed_hosts: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    )

    jwt_secret_key: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    jwt_issuer: str = "payment-reconciliation-agent"
    jwt_audience: str = "payment-reconciliation-api"
    max_invoice_text_chars: int = Field(default=32_000, gt=0)

    @field_validator("jwt_secret_key")
    @classmethod
    def _validate_jwt_secret_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if len(raw) < _MIN_JWT_SECRET_LENGTH:
            raise ValueError(
                f"JWT_SECRET_KEY must be at least {_MIN_JWT_SECRET_LENGTH} characters."
            )
        return SecretStr(raw)

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in _ALLOWED_JWT_ALGORITHMS:
            raise ValueError(
                f"JWT_ALGORITHM must be one of {sorted(_ALLOWED_JWT_ALGORITHMS)}."
            )
        return normalized

    @field_validator("jwt_issuer", "jwt_audience")
    @classmethod
    def _validate_jwt_claims(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("JWT issuer and audience must not be blank.")
        return stripped

    @field_validator("mcp_allowed_hosts", mode="before")
    @classmethod
    def _parse_mcp_allowed_hosts(cls, value: object) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                import json

                parsed = json.loads(stripped)
                if not isinstance(parsed, list):
                    raise ValueError("mcp_allowed_hosts JSON value must be a list of strings.")
                hosts = [str(item).strip() for item in parsed if str(item).strip()]
            else:
                hosts = [item.strip() for item in stripped.split(",") if item.strip()]
        elif isinstance(value, list):
            hosts = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError(
                "mcp_allowed_hosts must be a list of strings or comma-separated string."
            )
        if not hosts:
            raise ValueError("mcp_allowed_hosts must contain at least one host pattern.")
        return hosts

    @field_validator("approval_threshold_currency")
    @classmethod
    def _validate_threshold_currency(cls, value: str) -> str:
        return validate_currency_code(value)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
