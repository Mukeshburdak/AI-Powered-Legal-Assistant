"""Multi-user FastAPI backend package for Vaidh Phase 1+ (lazy exports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vaidh.api.app import app, create_app

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "app": ("vaidh.api.app", "app"),
    "create_app": ("vaidh.api.app", "create_app"),
}

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
