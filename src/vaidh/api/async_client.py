"""Lightweight stdlib-only HTTP client and bounded polling helpers for async processing jobs."""

from __future__ import annotations

import json
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

TERMINAL_JOB_STATES = frozenset({"completed", "dead_letter", "canceled"})


def validate_backend_base_url(url: str) -> bool:
    """Return True if url uses http/https with a non-empty network location."""
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def call_backend_json(
    method: str,
    url: str,
    *,
    bearer_token: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    """Invoke a Vaidh FastAPI JSON endpoint safely using http/https and Bearer auth."""
    if not validate_backend_base_url(url):
        return 400, {"detail": "Backend API URL must use http or https."}
    token_clean = bearer_token.strip()
    if not token_clean:
        return 401, {"detail": "Bearer token is required."}

    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token_clean}",
    }
    if body_bytes is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url=url, data=body_bytes, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"detail": raw[:300] or f"HTTP {err.code}"}
        return int(err.code), parsed


def submit_async_processing_job(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    document_id: str,
    version_id: str,
    language: str = "en",
    force_ocr: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Dispatch an asynchronous processing job (expects HTTP 202 Accepted)."""
    base = api_base_url.rstrip("/")
    url = f"{base}/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/process"
    return call_backend_json(
        "POST",
        url,
        bearer_token=bearer_token,
        payload={"language": language, "force_ocr": bool(force_ocr)},
    )


def fetch_async_processing_job(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    job_id: str,
) -> tuple[int, dict[str, Any]]:
    """Fetch current status metadata for an existing processing job."""
    base = api_base_url.rstrip("/")
    url = f"{base}/api/v1/matters/{matter_id}/processing-jobs/{job_id}"
    return call_backend_json("GET", url, bearer_token=bearer_token)


def retry_async_processing_job(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    job_id: str,
) -> tuple[int, dict[str, Any]]:
    """Create a manual retry child job linked to a dead-lettered processing job."""
    base = api_base_url.rstrip("/")
    url = f"{base}/api/v1/matters/{matter_id}/processing-jobs/{job_id}/retry"
    return call_backend_json("POST", url, bearer_token=bearer_token, payload={})


def poll_job_status_bounded(
    api_base_url: str,
    bearer_token: str,
    *,
    matter_id: str,
    job_id: str,
    max_polls: int = 5,
    interval_seconds: float = 2.0,
) -> tuple[int, dict[str, Any], int]:
    """Poll job status up to a strict finite bound, stopping early on terminal or error states."""
    bounded_polls = max(1, min(10, int(max_polls)))
    delay = max(0.2, min(10.0, float(interval_seconds)))
    last_code = 0
    last_body: dict[str, Any] = {}
    polls_done = 0
    for idx in range(bounded_polls):
        polls_done += 1
        last_code, last_body = fetch_async_processing_job(
            api_base_url,
            bearer_token,
            matter_id=matter_id,
            job_id=job_id,
        )
        if last_code != 200 or last_body.get("status") in TERMINAL_JOB_STATES:
            break
        if idx + 1 < bounded_polls:
            time.sleep(delay)
    return last_code, last_body, polls_done
