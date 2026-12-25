"""Matter-scoped atomic disk cache that strictly separates Client A, Client B, and public_shared."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
from datetime import datetime, timezone
from typing import Any

from vaidh.security.isolation import AccessDecision, ClientIsolationError, ClientScopeGuard

VALID_SCOPE_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,127}$")
VALID_CACHE_SCOPES = frozenset({"matter-a", "matter-b", "public_shared"})  # legacy export


def validate_cache_scope(matter_id: str) -> str:
    """Validate dynamic matter_id or public_shared scope safely without path traversal."""
    if not matter_id or not VALID_SCOPE_PATTERN.fullmatch(matter_id):
        raise ValueError(f"Unsupported or unsafe cache matter scope: {matter_id!r}")
    return matter_id


def compute_stable_hash(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest over JSON-serializable key components."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MatterScopedCache:
    """Disk cache partitioned by active_matter_id with atomic writes and isolation checks."""

    def __init__(self, cache_root: pathlib.Path | str, guard: ClientScopeGuard | None = None) -> None:
        self.cache_root = pathlib.Path(cache_root)
        self.guard = guard

    def _scope_dir(self, matter_id: str) -> pathlib.Path:
        safe_scope = validate_cache_scope(matter_id)
        return self.cache_root / safe_scope

    @staticmethod
    def build_key(
        active_matter_id: str,
        operation: str,
        payload: dict[str, Any],
        active_versions: dict[str, str] | None = None,
    ) -> str:
        """Build a matter-, version-, and parameter-bound cache key."""
        return compute_stable_hash(
            {
                "active_matter_id": active_matter_id,
                "operation": operation,
                "active_versions": active_versions or {},
                "payload": payload,
            }
        )

    def _entry_path(self, active_matter_id: str, cache_key: str) -> pathlib.Path:
        return self._scope_dir(active_matter_id) / f"{cache_key}.json"

    def validate_access(self, active_matter_id: str, entry_matter_id: str, cache_key: str) -> None:
        """Block any attempt by active_matter_id to read another matter's cache namespace."""
        if entry_matter_id == active_matter_id:
            return
        decision = AccessDecision(
            allowed=False,
            active_matter_id=active_matter_id,
            resource_id=f"cache:{entry_matter_id}:{cache_key[:12]}",
            resource_matter_id=entry_matter_id,
            reason=(
                f"Cache isolation violation: '{active_matter_id}' cannot access "
                f"'{entry_matter_id}' cache entry."
            ),
        )
        if self.guard is not None:
            self.guard.record_security_audit(event_type="cross_matter_cache_blocked", decision=decision)
        raise ClientIsolationError(decision.reason)

    def set(
        self,
        active_matter_id: str,
        operation: str,
        payload: dict[str, Any],
        value: Any,
        active_versions: dict[str, str] | None = None,
    ) -> tuple[str, pathlib.Path]:
        """Atomically persist a matter-scoped cache entry via temporary file + os.replace."""
        cache_key = self.build_key(active_matter_id, operation, payload, active_versions=active_versions)
        scope_dir = self._scope_dir(active_matter_id)
        scope_dir.mkdir(parents=True, exist_ok=True)
        final_path = self._entry_path(active_matter_id, cache_key)
        tmp_path = scope_dir / f".{cache_key}.{os.getpid()}.tmp"

        envelope = {
            "cache_key": cache_key,
            "matter_id": active_matter_id,
            "operation": operation,
            "active_versions": active_versions or {},
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "value": value,
        }
        tmp_path.write_text(json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, final_path)
        return cache_key, final_path

    def get(
        self,
        active_matter_id: str,
        operation: str,
        payload: dict[str, Any],
        active_versions: dict[str, str] | None = None,
        owner_matter_id: str | None = None,
    ) -> Any | None:
        """Read a validated cache entry; raises ClientIsolationError on cross-matter read attempt."""
        cache_key = self.build_key(active_matter_id, operation, payload, active_versions=active_versions)
        target_scope = owner_matter_id or active_matter_id
        if target_scope != active_matter_id:
            self.validate_access(active_matter_id, target_scope, cache_key)

        path = self._entry_path(active_matter_id, cache_key)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        stored_matter = raw.get("matter_id")
        if stored_matter != active_matter_id:
            self.validate_access(active_matter_id, str(stored_matter), cache_key)
        if raw.get("cache_key") != cache_key:
            return None
        return raw.get("value")
