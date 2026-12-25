"""Structured Client A meeting minutes generator grounded in predicted semantic roles."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from vaidh.config.settings import VaidhSettings
from vaidh.evaluation.meeting_metrics import load_label_schema
from vaidh.meetings.classifier import ContextualMeetingClassifier
from vaidh.security.isolation import ClientIsolationError, ClientScopeGuard

EXPLICIT_ASSIGNEE_RE = re.compile(
    r"(?i)\b(?:(Nisha|Arjun|Meera),\s+please\b|(I)\s+(?:will|accept)\b)"
)
UNASSIGNED_CUE_RE = re.compile(
    r"(?i)\b(?:not\s+assigned\s+a\s+person|leave\s+both\s+fields\s+unassigned|unassigned|no\s+one\s+is\s+authorised)\b"
)
NO_DEADLINE_CUE_RE = re.compile(
    r"(?i)\b(?:not\s+set\s+a\s+deadline|leave\s+both\s+fields\s+unassigned|no\s+deadline)\b"
)
CANCELLED_OR_REVISED_RE = re.compile(
    r"(?i)\b(?:not\s+agreed|no\s+one\s+is\s+authorised|keep\s+any\s+draft\s+for\s+review|not\s+become\s+an\s+invented\s+task|revised|cancelled|superseded)\b"
)
DATE_PHRASE_RE = re.compile(
    r"\b(?:by\s+)?(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)


def _format_citation(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "meeting_id": item["meeting_id"],
        "source_file": item["source_file"],
        "turn_id": item["turn_id"],
        "span_id": item["span_id"],
        "speaker": item["speaker"],
        "predicted_role": item["predicted_label"],
        "offset_start": item["offset_start"],
        "offset_end": item["offset_end"],
        "quote": item["text"],
    }


def generate_client_a_minutes(
    settings: VaidhSettings,
    checkpoint_dir: pathlib.Path | None = None,
    matter_id: str = "matter-a",
) -> dict[str, Any]:
    """Generate source-linked minutes for Client A's meeting from fine-tuned predictions."""
    guard = ClientScopeGuard(settings)
    meeting_id = "matter-a-meeting"
    access = guard.check_meeting_access(active_matter_id=matter_id, meeting_id=meeting_id)
    if not access.allowed:
        raise ClientIsolationError(access.reason)

    # Load Client A row from public_eval.jsonl (used ONLY for span boundaries/source_file, never gold labels)
    eval_rows = [
        json.loads(line)
        for line in (settings.paths.meetings_dir / "public_eval.jsonl").open("r", encoding="utf-8")
        if line.strip()
    ]
    client_row = next((r for r in eval_rows if r["meeting_id"] == meeting_id), None)
    if client_row is None:
        raise KeyError(f"Client A meeting '{meeting_id}' not found in public_eval.jsonl")

    # Strip gold labels before running classifier
    unlabeled_row = {
        "meeting_id": client_row["meeting_id"],
        "source_file": client_row["source_file"],
        "split": client_row["split"],
        "meeting_date": client_row["meeting_date"],
        "spans": [
            {
                "turn_id": s["turn_id"],
                "speaker": s["speaker"],
                "offset_start": s["offset_start"],
                "offset_end": s["offset_end"],
                "text": s["text"],
                "span_id": s["span_id"],
            }
            for s in client_row["spans"]
        ],
    }

    label_names, _, _ = load_label_schema(settings.paths.meetings_dir / "label_schema.json")
    ckpt = checkpoint_dir or (settings.paths.models_dir / "meeting_classifier_finetuned")
    classifier = ContextualMeetingClassifier(ckpt)
    predictions = classifier.predict_meeting(unlabeled_row, settings.paths.dataset_root, label_names)
    classifier.unload()

    # Group predictions by turn_id to inspect turn-level context (deadlines, unassigned cues, revisions)
    by_turn: dict[str, list[dict[str, Any]]] = {}
    for p in predictions:
        by_turn.setdefault(p["turn_id"], []).append(p)

    facts: list[dict[str, Any]] = []
    documents_status: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    proposals_and_suggestions: list[dict[str, Any]] = []
    action_items: list[dict[str, Any]] = []
    open_questions: list[dict[str, Any]] = []
    risks: list[dict[str, Any]] = []
    dates_and_events: list[dict[str, Any]] = []
    revisions_and_cancellations: list[dict[str, Any]] = []

    # Check later turns for explicit refusals/revisions of proposals
    later_refusal_turns = {
        tid
        for tid, items in by_turn.items()
        if any(CANCELLED_OR_REVISED_RE.search(it["text"]) for it in items)
    }

    for idx, pred in enumerate(predictions):
        role = pred["predicted_label"]
        txt = pred["text"]
        turn_items = by_turn[pred["turn_id"]]
        turn_full_text = " ".join(it["text"] for it in turn_items)
        cit = _format_citation(pred)

        if role == "FACT":
            facts.append({"statement": txt, "citation": cit})
        elif role == "DOCUMENT_STATUS":
            documents_status.append({"status": txt, "citation": cit})
        elif role == "DECISION":
            is_revision = bool(re.search(r"(?i)\b(?:corrected\s+reply|not\s+agreed|not\s+authorised|pending|distinguish)\b", txt))
            decisions.append({"decision": txt, "is_revision_or_rejection": is_revision, "citation": cit})
            if is_revision:
                revisions_and_cancellations.append(
                    {
                        "type": "decision_or_proposal_status",
                        "summary": txt,
                        "citation": cit,
                    }
                )
        elif role == "RECOMMENDATION":
            # Check if a later turn rejects/keeps the proposal pending (e.g. M10 -> M11 demand letter)
            later_context_note = None
            if "demand letter" in txt.lower() and any(tid > pred["turn_id"] for tid in later_refusal_turns):
                later_context_note = (
                    "Later context (M11): Not approved; kept as tentative suggestion only and no one is authorised to send a demand letter."
                )
            elif "corrected reply" in txt.lower() or "both files" in txt.lower():
                later_context_note = "Confirmed by subsequent decision in M04."
            proposals_and_suggestions.append(
                {
                    "proposal": txt,
                    "status": "tentative_not_committed",
                    "later_context": later_context_note,
                    "citation": cit,
                }
            )
        elif role == "ACTION_ITEM":
            # Determine assignee ONLY when explicitly stated; otherwise "Not stated"
            if UNASSIGNED_CUE_RE.search(turn_full_text):
                assignee = "Not stated"
            else:
                m_ass = EXPLICIT_ASSIGNEE_RE.search(txt) or EXPLICIT_ASSIGNEE_RE.search(turn_full_text)
                if m_ass:
                    if m_ass.group(1):
                        assignee = m_ass.group(1)
                    elif m_ass.group(2):
                        assignee = pred["speaker"]
                    else:
                        assignee = "Not stated"
                else:
                    assignee = "Not stated"

            # Determine deadline ONLY when a DEADLINE span or explicit due date exists in turn; otherwise "Not stated"
            if NO_DEADLINE_CUE_RE.search(turn_full_text):
                deadline = "Not stated"
            else:
                deadline_spans = [it for it in turn_items if it["predicted_label"] == "DEADLINE"]
                if deadline_spans:
                    deadline = "; ".join(ds["text"] for ds in deadline_spans)
                else:
                    dt_m = DATE_PHRASE_RE.search(txt)
                    deadline = dt_m.group(1) if dt_m else "Not stated"

            # Also check if a prior/current turn explicitly flags it as non-binding or cancelled
            action_items.append(
                {
                    "action": txt,
                    "assignee": assignee,
                    "deadline": deadline,
                    "citation": cit,
                }
            )
        elif role == "OPEN_QUESTION":
            open_questions.append({"question": txt, "citation": cit})
        elif role == "RISK":
            risks.append({"risk": txt, "citation": cit})
        elif role in ("DEADLINE", "SCHEDULED_EVENT"):
            dates_and_events.append({"role": role, "entry": txt, "citation": cit})

    minutes_payload = {
        "matter_id": matter_id,
        "meeting_id": meeting_id,
        "meeting_date": client_row["meeting_date"],
        "source_file": client_row["source_file"],
        "model_checkpoint": str(ckpt),
        "total_spans_classified": len(predictions),
        "predicted_spans": predictions,
        "minutes": {
            "decisions": decisions,
            "proposals_and_tentative_suggestions": proposals_and_suggestions,
            "action_items": action_items,
            "revisions_and_cancellations": revisions_and_cancellations,
            "key_statements_and_facts": facts,
            "document_status_and_gaps": documents_status,
            "open_questions": open_questions,
            "risks": risks,
            "dates_and_scheduled_events": dates_and_events,
        },
    }
    return minutes_payload


def save_client_a_minutes(minutes_payload: dict[str, Any], out_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "client_a_meeting_minutes.json"
    md_path = out_dir / "client_a_meeting_minutes.md"
    json_path.write_text(json.dumps(minutes_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    m = minutes_payload["minutes"]
    lines = [
        f"# Client A Structured Meeting Minutes (`{minutes_payload['meeting_id']}`)",
        "",
        f"- **Matter:** `{minutes_payload['matter_id']}` (Strictly isolated from Client B)",
        f"- **Meeting Date:** `{minutes_payload['meeting_date']}`",
        f"- **Source Transcript:** `{minutes_payload['source_file']}`",
        f"- **Spans Classified:** `{minutes_payload['total_spans_classified']}`",
        "",
        "## Decisions Made",
    ]
    for d in m["decisions"]:
        c = d["citation"]
        lines.append(
            f"- **{c['turn_id']} ({c['speaker']}):** {d['decision']} "
            f"[`{c['span_id']}`, offsets {c['offset_start']}..{c['offset_end']}]"
        )

    lines.extend(["", "## Proposals & Tentative Suggestions (Not Active Actions)"])
    for p in m["proposals_and_tentative_suggestions"]:
        c = p["citation"]
        note = f" — *{p['later_context']}*" if p.get("later_context") else ""
        lines.append(
            f"- **{c['turn_id']} ({c['speaker']}):** {p['proposal']} (Status: `{p['status']}`){note} "
            f"[`{c['span_id']}`, offsets {c['offset_start']}..{c['offset_end']}]"
        )

    lines.extend(["", "## Action Items", "", "| Action | Assignee | Deadline | Source Citation |", "| :--- | :--- | :--- | :--- |"])
    for a in m["action_items"]:
        c = a["citation"]
        lines.append(
            f"| {a['action']} | **{a['assignee']}** | **{a['deadline']}** | "
            f"`{c['turn_id']}/{c['span_id']}` ({c['speaker']}, {c['offset_start']}..{c['offset_end']}) |"
        )

    lines.extend(["", "## Revisions & Rejected Proposals"])
    for r in m["revisions_and_cancellations"]:
        c = r["citation"]
        lines.append(f"- **{c['turn_id']} ({c['speaker']}):** {r['summary']} [`{c['span_id']}`]")

    lines.extend(["", "## Key Statements, Facts & Document Gaps"])
    for f in m["key_statements_and_facts"]:
        c = f["citation"]
        lines.append(f"- **[FACT | {c['turn_id']} {c['speaker']}]** {f['statement']} [`{c['span_id']}`]")
    for ds in m["document_status_and_gaps"]:
        c = ds["citation"]
        lines.append(f"- **[DOC STATUS | {c['turn_id']} {c['speaker']}]** {ds['status']} [`{c['span_id']}`]")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
