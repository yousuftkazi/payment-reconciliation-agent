from decimal import Decimal

import pytest

from app.core.config import Settings
from app.core.currency import (
    CURRENCY_EXPONENTS,
    format_minor_units,
    get_currency_exponent,
    major_to_minor,
    validate_currency_code,
)


def test_currency_exponents_map() -> None:
    assert CURRENCY_EXPONENTS["EUR"] == 2
    assert CURRENCY_EXPONENTS["USD"] == 2
    assert CURRENCY_EXPONENTS["JPY"] == 0
    assert CURRENCY_EXPONENTS["BHD"] == 3
    assert get_currency_exponent("EUR") == 2
    assert get_currency_exponent("JPY") == 0
    assert get_currency_exponent("BHD") == 3

    with pytest.raises(TypeError):
        CURRENCY_EXPONENTS["ZZZ"] = 2  # type: ignore[index]


@pytest.mark.parametrize("bad_code", ["", "eu", "eur", "EURO", "ZZZ", "123"])
def test_validate_currency_code_rejects_invalid(bad_code: str) -> None:
    with pytest.raises(ValueError):
        validate_currency_code(bad_code)


def test_major_to_minor_exact_conversions() -> None:
    assert major_to_minor(Decimal("500.00"), "EUR") == 50_000
    assert major_to_minor("123.45", "USD") == 12_345
    assert major_to_minor(1500, "JPY") == 1_500
    assert major_to_minor("1.250", "BHD") == 1_250
    assert major_to_minor(Decimal("-25.10"), "EUR") == -2_510


@pytest.mark.parametrize("bad_amount", [12.34, 0.1, True, False])
def test_major_to_minor_rejects_float_and_bool(bad_amount: object) -> None:
    with pytest.raises(TypeError):
        major_to_minor(bad_amount, "EUR")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("amount", "currency"),
    [
        ("10.001", "EUR"),
        ("100.5", "JPY"),
        (Decimal("1.2345"), "BHD"),
    ],
)
def test_major_to_minor_rejects_sub_minor_precision(amount: Decimal | str, currency: str) -> None:
    with pytest.raises(ValueError):
        major_to_minor(amount, currency)


def test_format_minor_units() -> None:
    assert format_minor_units(50_000, "EUR") == "500.00 EUR"
    assert format_minor_units(5, "EUR") == "0.05 EUR"
    assert format_minor_units(-2_505, "USD") == "-25.05 USD"
    assert format_minor_units(1_500, "JPY") == "1500 JPY"
    assert format_minor_units(1_250, "BHD") == "1.250 BHD"
    assert format_minor_units(7, "BHD") == "0.007 BHD"

    with pytest.raises(TypeError):
        format_minor_units(True, "EUR")  # type: ignore[arg-type]


def test_default_settings_independent_of_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "APPROVAL_THRESHOLD_MINOR",
        "APPROVAL_THRESHOLD_CURRENCY",
        "DB_CONNECT_TIMEOUT_SECONDS",
        "DEFAULT_TENANT_ID",
        "TEST_DATABASE_URL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "GEMINI_API_KEY",
        "LLM_TIMEOUT_MS",
        "LLM_MAX_RETRIES",
        "LLM_EXPLANATION_ENABLED",
        "JWT_SECRET_KEY",
        "JWT_ALGORITHM",
        "JWT_ISSUER",
        "JWT_AUDIENCE",
        "MAX_INVOICE_TEXT_CHARS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)
    assert settings.approval_threshold_minor == 50_000
    assert settings.approval_threshold_currency == "EUR"
    assert settings.db_connect_timeout_seconds == 3
    assert settings.test_database_url is None
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-helium"
    assert settings.jwt_secret_key is None
    assert settings.jwt_algorithm == "HS256"
    assert settings.jwt_issuer == "payment-reconciliation-agent"
    assert settings.jwt_audience == "payment-reconciliation-api"
    assert settings.max_invoice_text_chars == 32_000
    assert settings.gemini_api_key is None
    assert settings.llm_timeout_ms == 30_000
    assert settings.llm_max_retries == 3
    assert settings.llm_explanation_enabled is True

    monkeypatch.setenv("APPROVAL_THRESHOLD_MINOR", "75000")
    monkeypatch.setenv("APPROVAL_THRESHOLD_CURRENCY", "USD")
    monkeypatch.setenv(
        "TEST_DATABASE_URL", "postgresql+psycopg://recon:recon@localhost:5432/custom_test"
    )
    overridden = Settings(_env_file=None)
    assert overridden.approval_threshold_minor == 75_000
    assert overridden.approval_threshold_currency == "USD"
    assert (
        overridden.test_database_url
        == "postgresql+psycopg://recon:recon@localhost:5432/custom_test"
    )
