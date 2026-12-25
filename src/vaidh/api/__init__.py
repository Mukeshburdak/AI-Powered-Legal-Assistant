"""Multi-user FastAPI backend package for Vaidh Phase 1+."""

from __future__ import annotations

from vaidh.api.app import create_app


def __getattr__(name: str):
    if name == "app":
        from vaidh.api import app as app_mod

        return getattr(app_mod, "app")
    raise AttributeError(name)


__all__ = ["app", "create_app"]
