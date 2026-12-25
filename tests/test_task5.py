"""Comprehensive Task 5 pytest suite: isolation, caching, versioning, failure recovery, benchmark, & Streamlit."""

from __future__ import annotations

import importlib
import json
import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from vaidh.config import get_settings
from vaidh.ingestion.version_manager import VersionManager
from vaidh.retrieval import DenseRetriever
from vaidh.security import ClientIsolationError, ClientScopeGuard, MatterScopedCache
from vaidh.verification import MatterScopedService, run_controlled_failure_simulations


@pytest.fixture(scope="module")
def settings():
    return get_settings(PROJECT_ROOT)


# ---------------------------------------------------------------------------
# 1. Matter Isolation, Scope A/B QA (A-CEDAR-741 exclusion), & Cross-Matter Blocking
# ---------------------------------------------------------------------------
def test_matter_isolation_and_cross_matter_blocking(settings):
    svc = MatterScopedService(settings)
    guard = svc.guard

    a_res = svc.answer_invoice_question(
        active_matter_id="matter-a",
        query="What amount and payment date do documents state for INV-2026-017?",
        use_cache=True,
    )
    assert a_res["active_matter_id"] == "matter-a"
    a_dump = json.dumps(a_res).lower()
    assert "a-cedar-741" in a_dump
    assert "30 march 2026" in a_dump
    for forbidden in ("matter-b", "malabar", "coastal", "b-lotus", "160,000"):
        assert forbidden not in a_dump

    b_res = svc.answer_invoice_question(
        active_matter_id="matter-b",
        query="What amount and payment date do documents state for INV-2026-017?",
        use_cache=True,
    )
    assert b_res["active_matter_id"] == "matter-b"
    b_dump = json.dumps(b_res).lower()
    assert "b-lotus-963" in b_dump
    for forbidden in (
        "a-cedar-741",
        "matter-a",
        "horizon assemblies",
        "aster components",
        "inr 80,000",
        "28 march 2026",
        "30 march 2026",
    ):
        assert forbidden not in b_dump

    # Cross-matter blocks at meeting minutes, comparison, and version manager entry points
    with pytest.raises(ClientIsolationError):
        svc.get_meeting_minutes("matter-b")
    with pytest.raises(ClientIsolationError):
        svc.get_client_comparison("matter-b")
    with pytest.raises(ClientIsolationError):
        svc.version_manager.list_versions("matter-a-response", active_matter_id="matter-b", guard=guard)
    with pytest.raises(ClientIsolationError):
        svc.version_manager.resolve_citation(
            "cit-matter-a-response-v1-payment", active_matter_id="matter-b", guard=guard
        )


# ---------------------------------------------------------------------------
# 2. Matter-Specific Cache Separation & Version Invalidation
# ---------------------------------------------------------------------------
def test_matter_specific_cache_separation(settings, tmp_path):
    guard = ClientScopeGuard(settings)
    cache = MatterScopedCache(tmp_path / "cache", guard=guard)

    k_a, p_a = cache.set(
        active_matter_id="matter-a",
        operation="qa",
        payload={"q": "INV-2026-017"},
        value={"ans": "A-CEDAR-741"},
        active_versions={"matter-a-response": "v1"},
    )
    k_b, p_b = cache.set(
        active_matter_id="matter-b",
        operation="qa",
        payload={"q": "INV-2026-017"},
        value={"ans": "B-LOTUS-963"},
        active_versions={"matter-b-response": "v1"},
    )
    assert k_a != k_b
    assert p_a.parent.name == "matter-a"
    assert p_b.parent.name == "matter-b"

    # Cross-matter cache read raises ClientIsolationError
    with pytest.raises(ClientIsolationError):
        cache.get(
            active_matter_id="matter-b",
            operation="qa",
            payload={"q": "INV-2026-017"},
            active_versions={"matter-a-response": "v1"},
            owner_matter_id="matter-a",
        )

    # Version change invalidates previous key automatically (no stale v1 answer served for v2)
    miss_after_v2 = cache.get(
        active_matter_id="matter-a",
        operation="qa",
        payload={"q": "INV-2026-017"},
        active_versions={"matter-a-response": "v2"},
    )
    assert miss_after_v2 is None


# ---------------------------------------------------------------------------
# 3. Active v2 Reply & Version-Pinned Citation Stability (v1 vs v2)
# ---------------------------------------------------------------------------
def test_active_v2_and_version_pinned_citation_stability(settings):
    vm = VersionManager(settings.paths.indexes_dir / "document_versions.sqlite")
    guard = ClientScopeGuard(settings)

    active = vm.get_active_version("matter-a-response", active_matter_id="matter-a", guard=guard)
    assert active is not None
    assert active.version_id == "v2"
    assert active.filename == "response_v2.pdf"
    assert "30 March 2026" in active.text

    cit_v1 = vm.resolve_citation("cit-matter-a-response-v1-payment", active_matter_id="matter-a", guard=guard)
    assert cit_v1.cited_version_id == "v1"
    assert cit_v1.active_version_id == "v2"
    assert cit_v1.is_superseded is True
    assert "28 March 2026" in cit_v1.cited_text
    assert cit_v1.superseded_notice is not None and "response_v2.pdf" in cit_v1.superseded_notice

    cit_v2 = vm.resolve_citation("cit-matter-a-response-v2-payment", active_matter_id="matter-a", guard=guard)
    assert cit_v2.cited_version_id == "v2"
    assert cit_v2.is_superseded is False
    assert "30 March 2026" in cit_v2.cited_text


# ---------------------------------------------------------------------------
# 4. Dense Cache Integrity, Corrupt/Missing Recovery & Public Scope Isolation
# ---------------------------------------------------------------------------
def test_dense_cache_corruption_recovery_and_public_isolation(settings, tmp_path):
    # Tiny 8-chunk subset in tmp_path so test stays fast & leaves production cache untouched
    sample_chunks = tmp_path / "tiny_chunks.jsonl"
    lines = []
    with (settings.paths.indexes_dir / "corpus_chunks.jsonl").open("r", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if i >= 8:
                break
            lines.append(line)
    sample_chunks.write_text("".join(lines), encoding="utf-8")

    cache_dir = tmp_path / "dense_cache"
    ret1, st1 = DenseRetriever.load_or_build_cached(
        index_dir=cache_dir,
        chunks_jsonl_path=sample_chunks,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    assert st1["status"] == "rebuilt"
    ret1.unload_model()

    # Valid cache hit
    ret2, st2 = DenseRetriever.load_or_build_cached(
        index_dir=cache_dir,
        chunks_jsonl_path=sample_chunks,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    assert st2["status"] == "cache_hit"
    ret2.unload_model()

    # Deliberately corrupt FAISS index bytes -> detected & atomically rebuilt cleanly
    (cache_dir / "dense_faiss.index").write_bytes(b"BROKEN_HEADER")
    with pytest.raises(ValueError):
        DenseRetriever.load(cache_dir, validate_integrity=True, chunks_source_path=sample_chunks)

    ret3, st3 = DenseRetriever.load_or_build_cached(
        index_dir=cache_dir,
        chunks_jsonl_path=sample_chunks,
        config=settings.retrieval,
        cache_dir=settings.paths.models_dir / "hf",
    )
    assert st3["status"] == "rebuilt"
    assert len(ret3.search("contract penalty", top_k=2)) > 0
    ret3.unload_model()

    # Private client chunks must be rejected from public dense index
    private_chunk = tmp_path / "priv.jsonl"
    row = json.loads(lines[0])
    row["document_id"] = "matter-a-petition"
    row["split"] = "matter-a"
    private_chunk.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ClientIsolationError):
        DenseRetriever.build_from_chunks_jsonl(
            private_chunk, config=settings.retrieval, cache_dir=settings.paths.models_dir / "hf"
        )


# ---------------------------------------------------------------------------
# 5. Controlled Failure Simulation & Recovery Evidence
# ---------------------------------------------------------------------------
def test_controlled_failure_simulations_recover_cleanly(settings):
    sim = run_controlled_failure_simulations(settings)
    assert sim["total_scenarios"] == 3
    assert sim["all_recovered"] is True
    assert pathlib.Path(sim["log_path"]).exists()


# ---------------------------------------------------------------------------
# 6. Streamlit Entry Point Import & Task 5 Reports Integrity
# ---------------------------------------------------------------------------
def test_streamlit_app_import_and_task5_reports(settings):
    app_mod = importlib.import_module("app.main")
    assert hasattr(app_mod, "main")

    for report_name in (
        "task5_isolation_report.md",
        "task5_performance_report.md",
        "task5_failure_recovery.md",
        "task5_final_report.md",
        "task5_benchmark_results.json",
    ):
        assert (settings.paths.workspace_eval_dir / report_name).exists(), f"Missing {report_name}"
