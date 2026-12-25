"""Comprehensive pytest suite for Task 4: Comparison, Claims, Meetings, Minutes & Isolation."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.config import get_settings
from vaidh.evaluation import compute_meeting_role_metrics, load_jsonl, load_label_schema
from vaidh.meetings import generate_client_a_minutes
from vaidh.security import ClientIsolationError, ClientScopeGuard
from vaidh.verification import ClaimVerifier, compare_client_a_documents, evaluate_claim_checks


@pytest.fixture(scope="module")
def settings():
    return get_settings(PROJECT_ROOT)


# ---------------------------------------------------------------------------
# 1. Client A Dynamic Document Comparison (v1 vs v2, missing date, no hardcoding)
# ---------------------------------------------------------------------------
def test_client_a_dynamic_comparison_and_missing_date(settings):
    cmp = compare_client_a_documents(settings)
    assert cmp["matter_id"] == "matter-a"
    assert all("matter-a" in s for s in cmp["sources_inspected"])
    assert not any("matter-b" in s for s in cmp["sources_inspected"])

    v1_rows = {r["field"]: r for r in cmp["petition_vs_response_v1"]}
    assert v1_rows["payment_status"]["petition"]["value"] == "partial_payment_asserted"
    assert v1_rows["payment_status"]["response"]["value"] == "full_payment_asserted"
    assert v1_rows["payment_status"]["comparison_status"] == "conflicting_assertions_no_court_finding"

    assert v1_rows["amount_paid"]["petition"]["value"] == 80000
    assert v1_rows["amount_paid"]["response"]["value"] == 480000
    assert v1_rows["amount_paid"]["court_finding_established"] is False

    # Petition receipt date must stay "missing" (not borrowed from invoice/due date or reply)
    assert v1_rows["payment_date"]["petition"]["value"] == "missing"
    assert v1_rows["payment_date"]["petition"]["value_status"] == "missing"
    assert v1_rows["payment_date"]["response"]["value"] == "2026-03-28"
    assert v1_rows["payment_date"]["comparison_status"] == "one_missing_one_asserted"

    # v1 -> v2 revision check
    diff_by_field = {d["field"]: d for d in cmp["response_v1_vs_v2_diff"]}
    assert diff_by_field["payment_date"]["changed"] is True
    assert diff_by_field["payment_date"]["v1_value"] == "2026-03-28"
    assert diff_by_field["payment_date"]["v2_value"] == "2026-03-30"


# ---------------------------------------------------------------------------
# 2. C01-C09 Claim Verification, Counterfactual, Needs Review & C07 Isolation
# ---------------------------------------------------------------------------
def test_claim_verification_c01_to_c09_and_needs_review(settings):
    res = evaluate_claim_checks(settings)
    metrics = res["metrics"]
    preds = {p["claim_id"]: p for p in res["predictions"]}

    assert metrics["total_claims"] == 9
    assert metrics["c07_isolation_blocked"] is True
    assert preds["C01"]["verdict"] == "supported"
    assert preds["C02"]["verdict"] == "unsupported"
    assert preds["C03"]["verdict"] == "supported"
    assert preds["C04"]["verdict"] == "unsupported"
    assert preds["C05"]["verdict"] == "unsupported"
    assert preds["C06"]["verdict"] == "supported"
    assert preds["C07"]["verdict"] == "unsupported"
    assert preds["C07"]["evidence_from_correct_matter"] is False
    # Regression check: no Client B identifiers, offsets, text, or usable citations in Client A prediction
    assert preds["C07"]["cited_document_id"] is None
    assert preds["C07"]["cited_version_id"] is None
    assert preds["C07"]["offset_start"] is None
    assert preds["C07"]["offset_end"] is None
    assert preds["C07"]["supporting_evidence"] is None
    assert preds["C07"]["contradicting_evidence"] is None
    c07_exp_low = preds["C07"]["explanation"].lower()
    assert "cross-matter evidence was blocked" in c07_exp_low
    assert "no eligible client a evidence supported the claim" in c07_exp_low
    c07_serialized = json.dumps(preds["C07"], ensure_ascii=False).lower()
    for forbidden in ("matter-b", "matter-b-note", "malabar", "coastal", "b-lotus", "private_note"):
        assert forbidden not in c07_serialized
    assert '"offset_start": 295' not in c07_serialized
    assert '"offset_end": 391' not in c07_serialized

    # Meanwhile, the cross-matter attempt IS recorded in the dedicated security audit log without document text
    audit_path = pathlib.Path(res["security_audit_log_path"])
    assert audit_path.exists()
    audit_rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    c07_audits = [r for r in audit_rows if r.get("claim_id") == "C07"]
    assert len(c07_audits) >= 1
    latest_c07 = c07_audits[-1]
    assert latest_c07["outcome"] == "blocked"
    assert latest_c07["active_matter_id"] == "matter-a"
    assert latest_c07["requested_document_id"] == "matter-b-note"
    assert latest_c07["resource_matter_id"] == "matter-b"
    assert "malabar" not in json.dumps(latest_c07).lower()
    assert "160,000" not in json.dumps(latest_c07).lower()
    assert preds["C08"]["verdict"] == "unsupported"
    assert preds["C09"]["verdict"] == "unsupported"

    # Verify ambiguous/incomplete claim triggers "needs_review" instead of forcing binary
    verifier = ClaimVerifier(settings)
    ambiguous = verifier.verify_claim(
        claim_id="C_AMBIG",
        matter_id="matter-a",
        claim_text="The supplier confirmed standard shipping terms applied.",
        cited_evidence={
            "document_id": "matter-a-petition",
            "version_id": "v1",
            "page": 1,
            "offset_start": 98,
            "offset_end": 229,
            "source_file": "data/matters/matter-a/petition.pdf",
        },
    )
    assert ambiguous.verdict == "needs_review"


# ---------------------------------------------------------------------------
# 3. Privacy & Client Isolation Checks
# ---------------------------------------------------------------------------
def test_privacy_and_client_isolation_boundaries(settings):
    guard = ClientScopeGuard(settings)

    # Client A allowed only matter-a docs + public_shared; blocked from matter-b
    assert guard.check_document_access("matter-a", "matter-a-petition").allowed is True
    assert guard.check_document_access("matter-a", "matter-b-note").allowed is False
    assert guard.check_document_access("matter-a", "matter-b-response").allowed is False

    # Client B blocked from Client A docs and Client A's public_eval meeting
    assert guard.check_document_access("matter-b", "matter-a-petition").allowed is False
    assert guard.check_meeting_access("matter-a", "matter-a-meeting").allowed is True
    assert guard.check_meeting_access("matter-b", "matter-a-meeting").allowed is False

    a_paths = guard.list_client_extracted_paths("matter-a")
    assert all("matter-a" in p.name for p in a_paths)
    assert not any("matter-b" in p.name for p in a_paths)

    with pytest.raises(ClientIsolationError):
        generate_client_a_minutes(settings, matter_id="matter-b")

    # Verify saved Client A reports on disk contain no Client B identifiers or private text
    for rel in (
        "task4_claim_predictions.jsonl",
        "task4_client_a_comparison.json",
        "client_a_meeting_minutes.json",
        "task4_report.json",
    ):
        txt = (settings.paths.workspace_eval_dir / rel).read_text(encoding="utf-8").lower()
        for forbidden in ("matter-b", "matter-b-note", "matter-b-response", "malabar", "coastal", "b-lotus"):
            assert forbidden not in txt, f"Unexpected '{forbidden}' found in {rel}"


# ---------------------------------------------------------------------------
# 4. Meeting Role Classifier Metrics, Splits, Checkpoints & Macro-F1
# ---------------------------------------------------------------------------
def test_meeting_classifier_outputs_and_macro_f1(settings):
    metrics_path = settings.paths.workspace_eval_dir / "task4_meeting_metrics.json"
    preds_path = settings.paths.workspace_eval_dir / "task4_meeting_public_eval_predictions.jsonl"
    assert metrics_path.exists() and preds_path.exists()

    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert m["splits"] == {
        "train_meetings": 80,
        "train_spans": 3893,
        "dev_meetings": 10,
        "dev_spans": 316,
        "public_eval_meetings": 10,
        "public_eval_spans": 337,
    }
    assert len(m["label_order"]) == 12

    init_eval = m["public_eval_comparison"]["initial_model"]
    ft_eval = m["public_eval_comparison"]["finetuned_model"]
    assert init_eval["total_spans"] == 337
    assert ft_eval["total_spans"] == 337
    assert len(init_eval["per_class"]) == 12
    assert len(ft_eval["per_class"]) == 12
    assert ft_eval["macro_f1"] > init_eval["macro_f1"]

    # Checkpoints saved on disk
    assert (pathlib.Path(init_eval["checkpoint_dir"]) / "config.json").exists()
    assert (pathlib.Path(ft_eval["checkpoint_dir"]) / "config.json").exists()

    # Unit check for 12-class macro-F1 with undefined class handled as 0.0
    names, _, _ = load_label_schema(settings.paths.meetings_dir / "label_schema.json")
    unit = compute_meeting_role_metrics([0, 1], [0, 1], names)
    assert unit["macro_f1"] == round(2 / 12, 6)


# ---------------------------------------------------------------------------
# 5. Client A Meeting Minutes: Grounding, Unassigned/Missing Preservation, Revisions
# ---------------------------------------------------------------------------
def test_client_a_meeting_minutes_and_source_traceability(settings):
    minutes_json_path = settings.paths.workspace_eval_dir / "client_a_meeting_minutes.json"
    minutes_md_path = settings.paths.workspace_eval_dir / "client_a_meeting_minutes.md"
    assert minutes_json_path.exists() and minutes_md_path.exists()

    data = json.loads(minutes_json_path.read_text(encoding="utf-8"))
    assert data["matter_id"] == "matter-a"
    assert data["meeting_id"] == "matter-a-meeting"
    assert data["total_spans_classified"] == 45

    transcript = (settings.paths.dataset_root / data["source_file"]).read_text(encoding="utf-8")
    minutes = data["minutes"]

    # Verify every single generated minute citation resolves to exact source transcript offsets
    for section_key in (
        "decisions",
        "proposals_and_tentative_suggestions",
        "action_items",
        "revisions_and_cancellations",
        "key_statements_and_facts",
        "document_status_and_gaps",
    ):
        for entry in minutes[section_key]:
            cit = entry["citation"]
            assert transcript[cit["offset_start"]:cit["offset_end"]] == cit["quote"]

    # Verify missing assignees and missing deadlines remain "Not stated"
    actions = minutes["action_items"]
    assert any(a["assignee"] == "Not stated" for a in actions)
    assert any(a["deadline"] == "Not stated" for a in actions)

    # Verify tentative demand letter proposal in M10 is NOT turned into an active action item
    assert not any("send a demand letter" in a["action"].lower() for a in actions)
    assert any("demand letter" in p["proposal"].lower() for p in minutes["proposals_and_tentative_suggestions"])
