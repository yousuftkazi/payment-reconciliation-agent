from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Final

CURRENCY_EXPONENTS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "AUD": 2,
        "BHD": 3,
        "CAD": 2,
        "CHF": 2,
        "DKK": 2,
        "EUR": 2,
        "GBP": 2,
        "JPY": 0,
        "KRW": 0,
        "KWD": 3,
        "NOK": 2,
        "OMR": 3,
        "PLN": 2,
        "SEK": 2,
        "SGD": 2,
        "USD": 2,
    }
)


def validate_currency_code(code: str) -> str:
    """Validate that a currency code is an uppercase ISO 4217 code in CURRENCY_EXPONENTS."""
    if not isinstance(code, str):
        raise TypeError("Currency code must be a string.")
    normalized = code.strip()
    if len(normalized) != 3 or not normalized.isascii() or not normalized.isupper():
        raise ValueError(f"Currency code must be a 3-letter uppercase ISO 4217 code: {code!r}")
    if normalized not in CURRENCY_EXPONENTS:
        raise ValueError(f"Unsupported ISO 4217 currency code: {normalized!r}")
    return normalized


def get_currency_exponent(code: str) -> int:
    """Return the ISO 4217 minor-unit exponent for a supported currency code."""
    return CURRENCY_EXPONENTS[validate_currency_code(code)]


def major_to_minor(amount: Decimal | str | int, currency: str) -> int:
    """Convert an exact major-unit amount to integer minor units without rounding."""
    if isinstance(amount, bool):
        raise TypeError("Boolean values are not valid monetary amounts.")
    if isinstance(amount, float):
        raise TypeError(
            "Float values are forbidden for monetary amounts; use Decimal, str, or int."
        )
    if not isinstance(amount, (Decimal, str, int)):
        raise TypeError(f"Unsupported monetary amount type: {type(amount).__name__}")

    exponent = get_currency_exponent(currency)
    try:
        dec_amount = amount if isinstance(amount, Decimal) else Decimal(str(amount).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Invalid monetary amount: {amount!r}") from exc

    if not dec_amount.is_finite():
        raise ValueError(f"Monetary amount must be finite: {amount!r}")

    scale = Decimal(10) ** exponent
    scaled = dec_amount * scale
    if scaled != scaled.to_integral_value():
        raise ValueError(
            f"Amount {amount!r} exceeds minor-unit precision ({exponent} decimals) for {currency}."
        )
    return int(scaled)


def format_minor_units(amount_minor: int, currency: str) -> str:
    """Format integer minor units as an exact decimal string with ISO 4217 currency code."""
    if isinstance(amount_minor, bool) or not isinstance(amount_minor, int):
        raise TypeError("amount_minor must be an integer (not bool).")
    code = validate_currency_code(currency)
    exponent = CURRENCY_EXPONENTS[code]

    sign = "-" if amount_minor < 0 else ""
    abs_minor = abs(amount_minor)
    if exponent == 0:
        return f"{sign}{abs_minor} {code}"

    factor = 10**exponent
    major, minor = divmod(abs_minor, factor)
    return f"{sign}{major}.{minor:0{exponent}d} {code}"
