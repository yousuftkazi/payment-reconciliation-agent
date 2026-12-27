import hashlib


def canonicalize_raw_text(raw_text: str) -> str:
    """Normalize line endings so SHA-256 document hashes are stable across platforms."""
    return raw_text.replace("\r\n", "\n").replace("\r", "\n")


def compute_document_hash(raw_text: str) -> str:
    """Compute SHA-256 hex digest of canonicalized invoice raw_text."""
    return hashlib.sha256(canonicalize_raw_text(raw_text).encode("utf-8")).hexdigest()
