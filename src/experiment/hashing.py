"""Content hashing utilities for pipeline artifact binding.

All canonical pipeline stages (data generation, training, evaluation) bind
their outputs to input hashes. Mismatched hashes indicate a version drift
and must hard-fail to prevent silent correctness issues.

Hashing policy:
    - Files: SHA256 over raw bytes (stream, chunked).
    - Python dicts/lists: SHA256 over canonical JSON (sorted keys, no
      whitespace). This keeps hashes stable across insertion order.
    - Short form: first 12 hex chars for display, never for validation.

Reference:
    NIST FIPS 180-4 (Secure Hash Standard). SHA256 chosen over MD5/SHA1
    which are considered broken for integrity purposes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 65536


def sha256_file(path: str | Path) -> str:
    """Compute SHA256 of a file's raw bytes (streaming).

    Args:
        path: Path to file.

    Returns:
        64-char lowercase hex digest.

    Raises:
        FileNotFoundError: If path does not exist.
    """
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(_CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def sha256_dict(obj: Any) -> str:
    """Compute SHA256 of a JSON-serializable object.

    Serialization is canonical: sorted keys, no whitespace, UTF-8, strict
    ASCII disabled (so Unicode content contributes to hash as-is).

    Args:
        obj: JSON-serializable object (dict, list, primitives).

    Returns:
        64-char lowercase hex digest.
    """
    encoded = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def short_hash(full_hash: str, length: int = 12) -> str:
    """Truncate a hash for display. NEVER use for validation.

    Args:
        full_hash: Full 64-char SHA256 hex digest.
        length: Number of leading hex chars to keep.

    Returns:
        Truncated hash.
    """
    if len(full_hash) < length:
        raise ValueError(
            f"hash shorter ({len(full_hash)}) than requested length ({length})",
        )
    return full_hash[:length]


def verify_file_hash(path: str | Path, expected: str) -> None:
    """Assert that a file's SHA256 matches expected. Raises on mismatch.

    Args:
        path: Path to file.
        expected: Expected 64-char hex digest.

    Raises:
        HashMismatchError: When computed hash != expected.
    """
    actual = sha256_file(path)
    if actual != expected:
        raise HashMismatchError(
            f"Hash mismatch for {path}:\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}",
        )


class HashMismatchError(RuntimeError):
    """Raised when a content hash does not match the expected value.

    In canonical pipelines this must be a hard failure — silent fallback
    would allow divergence between declared and actual artifact content.
    """
