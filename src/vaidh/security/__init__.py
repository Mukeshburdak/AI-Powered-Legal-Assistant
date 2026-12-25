"""Client isolation boundaries and version-aware caching."""

from vaidh.security.authz import record_db_audit, require_matter_access, require_org_membership
from vaidh.security.cache import MatterScopedCache, compute_stable_hash, validate_cache_scope
from vaidh.security.isolation import AccessDecision, ClientIsolationError, ClientScopeGuard
from vaidh.security.passwords import PasswordPolicyError, hash_password, verify_password
from vaidh.security.sessions import create_user_session, hash_session_token, revoke_session, validate_session_token

__all__ = [
    "AccessDecision",
    "ClientIsolationError",
    "ClientScopeGuard",
    "MatterScopedCache",
    "PasswordPolicyError",
    "compute_stable_hash",
    "create_user_session",
    "hash_password",
    "hash_session_token",
    "record_db_audit",
    "require_matter_access",
    "require_org_membership",
    "revoke_session",
    "validate_cache_scope",
    "validate_session_token",
    "verify_password",
]
