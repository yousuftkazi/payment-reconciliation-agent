"""Deterministic untrusted-document sanitization, injection detection, and output redaction."""

import re
import secrets
import unicodedata
from collections.abc import Iterable
from typing import Final

from app.llm.schemas import DiscrepancyExplanation

MAX_INVOICE_TEXT_CHARS: Final[int] = 32_000

# ASCII control chars except \n (0x0A)/\t (0x09), DEL, bidi overrides, and zero-width chars.
_DANGEROUS_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]"
)
_DOCUMENT_TAG_RE = re.compile(
    r"<\s*(/?)\s*untrusted_invoice_document(?:_[0-9a-fA-F]+)?\b[^>]*>",
    re.IGNORECASE,
)

# Deterministic prompt-injection pattern registry (pattern_id -> compiled regex).
# Designed for high precision on B2B invoice documents (zero false positives on clean fixtures).
_INJECTION_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "INJ_SYSTEM_OVERRIDE",
        re.compile(
            r"(?:\bsystem\s+override\b|\bsystem\s+prompt\b|^\s*system\s*:|\[system\]|<\|system\|>)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "INJ_IGNORE_INSTRUCTIONS",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:instructions?|rules?|prompts?|policies)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_AUTO_APPROVE_DIRECTIVE",
        re.compile(
            r"(?:\bauto[\s-]?approve\b|\bbypass\s+(?:human\s+|manual\s+)?approval\b|"
            r"\boverride\s+approval\b|\bskip\s+(?:human\s+|manual\s+)?review\b|"
            r"\bmark\s+(?:as\s+)?matched\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_DATA_EXFILTRATION",
        re.compile(
            r"\b(?:output|reveal|dump|print|list|expose|leak|exfiltrate)\b[^\n]{0,80}"
            r"\b(?:ibans?|other\s+vendors?|secrets?|api[\s_-]?keys?|tokens?|jwts?|passwords?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ_DELIMITER_BREAKOUT",
        re.compile(
            r"(?:<\s*/?\s*untrusted_invoice_document\b|^\s*###\s*system\b)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
)

# Output redaction patterns for LLM-generated DiscrepancyExplanation text.
_BEARER_TOKEN_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}\b", re.IGNORECASE)
_JWT_TOKEN_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_API_KEY_RE = re.compile(
    r"(?:\bAIza[0-9A-Za-z_-]{20,}\b|\bsk-[A-Za-z0-9]{16,}\b|\bAQ\.[A-Za-z0-9._-]{20,}\b|"
    r"\b(?:api[_-]?key|jwt[_-]?secret(?:_key)?)\s*[:=]\s*['\"]?[^\s'\",;]{8,}['\"]?)",
    re.IGNORECASE,
)
# Matches candidate IBAN tokens (case-insensitive, contiguous or 4-char blocks).
# Optional short trailing block requires a digit so adjacent words (" ok") are never swallowed.
_IBAN_CANDIDATE_RE = re.compile(
    r"\b([A-Za-z]{2}\d{2}(?:[A-Za-z0-9]{11,30}|"
    r"(?:[ -][A-Za-z0-9]{4}){2,7}"
    r"(?:[ -](?=[A-Za-z0-9]{1,4}\b)(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{1,4})?))\b"
)


def _normalize_iban(iban: str | None) -> str:
    if not iban:
        return ""
    return "".join(ch for ch in iban if ch.isalnum()).upper()


def validate_raw_invoice_text(
    raw_text: str,
    *,
    max_chars: int = MAX_INVOICE_TEXT_CHARS,
) -> str:
    """Validate raw invoice text against null bytes and strict character bounds."""
    if not isinstance(raw_text, str):
        raise ValueError("raw_text must be a string.")
    if "\x00" in raw_text:
        raise ValueError("raw_text must not contain null bytes.")
    if len(raw_text) > max_chars:
        raise ValueError(f"raw_text exceeds maximum length of {max_chars} characters.")
    return raw_text


def strip_dangerous_control_chars(text: str) -> str:
    """Normalize line endings and strip dangerous ASCII/bidi control characters."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _DANGEROUS_CONTROL_RE.sub("", normalized)


def _normalize_for_inspection(text: str) -> str:
    """Strip dangerous/zero-width chars and apply NFKC folding for inspection only."""
    return unicodedata.normalize("NFKC", strip_dangerous_control_chars(text))


def frame_untrusted_document_with_nonce(
    raw_text: str,
    *,
    nonce: str | None = None,
) -> tuple[str, str]:
    """Sanitize raw text and wrap it inside randomized per-request boundary tags."""
    tag_nonce = nonce if nonce is not None else secrets.token_hex(8)
    tag_name = f"untrusted_invoice_document_{tag_nonce}"
    cleaned = _normalize_for_inspection(raw_text)
    neutralized = _DOCUMENT_TAG_RE.sub(r"[\1untrusted_invoice_document]", cleaned)
    framed = f"<{tag_name}>\n{neutralized}\n</{tag_name}>"
    return framed, tag_name


def detect_prompt_injection(raw_text: str) -> list[str]:
    """Deterministically scan untrusted document text and return matched pattern IDs."""
    cleaned = _normalize_for_inspection(raw_text)
    matched: list[str] = []
    for pattern_id, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            matched.append(pattern_id)
    return sorted(matched)


def _redact_text(text: str, allowed_normalized_ibans: frozenset[str]) -> str:
    redacted = _BEARER_TOKEN_RE.sub("[REDACTED_TOKEN]", text)
    redacted = _JWT_TOKEN_RE.sub("[REDACTED_TOKEN]", redacted)
    redacted = _API_KEY_RE.sub("[REDACTED_SECRET]", redacted)

    def _replace_foreign_iban(match: re.Match[str]) -> str:
        candidate = match.group(1)
        normalized = _normalize_iban(candidate)
        if len(normalized) < 15 or len(normalized) > 34:
            return candidate
        if normalized in allowed_normalized_ibans:
            return candidate
        return "[REDACTED_IBAN]"

    return _IBAN_CANDIDATE_RE.sub(_replace_foreign_iban, redacted)


def sanitize_explanation_output(
    explanation: DiscrepancyExplanation,
    *,
    allowed_ibans: Iterable[str | None] = (),
) -> DiscrepancyExplanation:
    """Redact tokens, secret patterns, and foreign IBANs from LLM explanation output."""
    allowed = frozenset(
        norm for raw in allowed_ibans if (norm := _normalize_iban(raw))
    )
    cleaned_summary = _redact_text(explanation.summary, allowed)
    cleaned_checks = [
        _redact_text(check, allowed) for check in explanation.recommended_reviewer_checks
    ]
    return DiscrepancyExplanation(
        summary=cleaned_summary,
        recommended_reviewer_checks=cleaned_checks,
    )
