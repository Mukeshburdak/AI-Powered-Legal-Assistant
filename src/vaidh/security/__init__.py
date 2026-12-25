"""Client isolation boundaries and version-aware caching."""

from vaidh.security.cache import MatterScopedCache, compute_stable_hash
from vaidh.security.isolation import AccessDecision, ClientIsolationError, ClientScopeGuard

__all__ = [
    "AccessDecision",
    "ClientIsolationError",
    "ClientScopeGuard",
    "MatterScopedCache",
    "compute_stable_hash",
]
