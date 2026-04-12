"""Tests for content hashing utilities."""

from __future__ import annotations

import pytest

from src.experiment.hashing import (
    HashMismatchError,
    sha256_dict,
    sha256_file,
    short_hash,
    verify_file_hash,
)


def test_sha256_file_known_value(tmp_path) -> None:
    """Known SHA256 of 'hello\n' (6 bytes)."""
    p = tmp_path / "x.txt"
    p.write_bytes(b"hello\n")
    expected = (
        "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
    )
    assert sha256_file(p) == expected


def test_sha256_file_stream_chunks(tmp_path) -> None:
    """Large file (>1 chunk) hashes identically to whole-read."""
    import hashlib
    p = tmp_path / "big.bin"
    data = bytes(range(256)) * 1024  # 256 KiB
    p.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert sha256_file(p) == expected


def test_sha256_dict_key_order_invariant() -> None:
    """Key order must not affect hash (canonical JSON)."""
    a = {"x": 1, "y": 2, "nested": {"a": 1, "b": 2}}
    b = {"y": 2, "nested": {"b": 2, "a": 1}, "x": 1}
    assert sha256_dict(a) == sha256_dict(b)


def test_sha256_dict_value_change_changes_hash() -> None:
    """Different value -> different hash."""
    a = {"x": 1}
    b = {"x": 2}
    assert sha256_dict(a) != sha256_dict(b)


def test_sha256_dict_unicode_stable() -> None:
    """Unicode content hashes stably."""
    a = {"label": "한국어"}
    b = {"label": "한국어"}
    assert sha256_dict(a) == sha256_dict(b)


def test_short_hash_length() -> None:
    h = "a" * 64
    assert short_hash(h, 12) == "a" * 12
    assert short_hash(h, 8) == "a" * 8


def test_short_hash_rejects_too_short() -> None:
    with pytest.raises(ValueError):
        short_hash("abc", 12)


def test_verify_file_hash_success(tmp_path) -> None:
    p = tmp_path / "f.txt"
    p.write_bytes(b"content")
    h = sha256_file(p)
    verify_file_hash(p, h)  # should not raise


def test_verify_file_hash_mismatch(tmp_path) -> None:
    p = tmp_path / "f.txt"
    p.write_bytes(b"content")
    wrong = "0" * 64
    with pytest.raises(HashMismatchError):
        verify_file_hash(p, wrong)
