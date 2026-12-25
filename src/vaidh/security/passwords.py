"""Argon2id password policy and verification with concurrency bounding & timing safety."""

from __future__ import annotations

import os
import secrets
import threading

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

_HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)
_MAX_CONCURRENT_ARGON2 = max(1, int(os.environ.get("VAIDH_ARGON2_MAX_CONCURRENCY", "4")))
_ARGON2_SEMAPHORE = threading.BoundedSemaphore(value=_MAX_CONCURRENT_ARGON2)
_DUMMY_ARGON2_HASH = _HASHER.hash(secrets.token_urlsafe(32))

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


class PasswordPolicyError(ValueError):
    """Raised when a supplied password violates minimum complexity/length rules."""


def validate_password_strength(password: str) -> None:
    if not isinstance(password, str) or not password.strip():
        raise PasswordPolicyError("Password cannot be empty.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(f"Password must not exceed {MAX_PASSWORD_LENGTH} characters.")


def hash_password(password: str) -> str:
    """Validate and hash password using concurrency-bounded Argon2id."""
    validate_password_strength(password)
    with _ARGON2_SEMAPHORE:
        return _HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify plaintext password against an Argon2id hash inside semaphore bounds."""
    if not plain_password or not password_hash:
        return False
    try:
        with _ARGON2_SEMAPHORE:
            return bool(_HASHER.verify(password_hash, plain_password))
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


def verify_dummy_password(plain_password: str) -> None:
    """Run constant-cost Argon2id work when user lookup misses to prevent timing enumeration."""
    verify_password(plain_password or "dummy-check", _DUMMY_ARGON2_HASH)


def needs_rehash(password_hash: str) -> bool:
    try:
        return _HASHER.check_needs_rehash(password_hash)
    except Exception:
        return False
