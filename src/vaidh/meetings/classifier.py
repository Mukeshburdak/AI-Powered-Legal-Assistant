"""Contextual 12-role legal meeting span classifier (CPU-friendly pretrained transformer)."""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import pathlib
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import psutil
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from vaidh.config.settings import VaidhSettings
from vaidh.evaluation.meeting_metrics import compute_meeting_role_metrics, load_label_schema

logger = logging.getLogger("vaidh.meetings.classifier")

DEFAULT_MEETING_BACKBONE = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class MeetingTrainConfig:
    """Hyperparameters and determinism settings for 12-role span classification."""

    backbone_model: str = DEFAULT_MEETING_BACKBONE
    seed: int = 42
    epochs: int = 6
    batch_size: int = 32
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_length: int = 192
    context_window_before: int = 2
    context_window_after: int = 1
    use_class_weights: bool = True


@dataclass(frozen=True)
class SpanExample:
    """Contextualized span input built from meeting JSONL + full .txt transcript."""

    meeting_id: str
    split: str
    source_file: str
    span_id: str
    turn_id: str
    speaker: str
    offset_start: int
    offset_end: int
    text: str
    target_input: str
    context_input: str
    label_id: int
    label_name: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_meeting_examples(
    jsonl_path: pathlib.Path,
    dataset_root: pathlib.Path,
    name_to_id: dict[str, int],
    window_before: int = 2,
    window_after: int = 1,
) -> list[SpanExample]:
    """Load meeting rows, read full .txt transcript via source_file, and build identical context pairs."""
    examples: list[SpanExample] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            meeting = json.loads(line)
            src_path = dataset_root / meeting["source_file"]
            transcript = src_path.read_text(encoding="utf-8")
            spans = meeting["spans"]

            for idx, s in enumerate(spans):
                s0, s1 = int(s["offset_start"]), int(s["offset_end"])
                if transcript[s0:s1] != s["text"]:
                    raise ValueError(
                        f"Span offset mismatch in {meeting['meeting_id']} {s['span_id']} [{s0}:{s1}]"
                    )

                prev_items = spans[max(0, idx - window_before) : idx]
                next_items = spans[idx + 1 : min(len(spans), idx + 1 + window_after)]

                prev_str = " / ".join(f"[{p['turn_id']}] {p['speaker']}: {p['text']}" for p in prev_items) or "NONE"
                next_str = " / ".join(f"[{n['turn_id']}] {n['speaker']}: {n['text']}" for n in next_items) or "NONE"

                target_input = f"[{s['turn_id']}] {s['speaker']}: {s['text']}"
                context_input = f"Previous context: {prev_str} || Next context: {next_str}"
                label_name = s["label"]

                examples.append(
                    SpanExample(
                        meeting_id=meeting["meeting_id"],
                        split=meeting["split"],
                        source_file=meeting["source_file"],
                        span_id=s["span_id"],
                        turn_id=s["turn_id"],
                        speaker=s["speaker"],
                        offset_start=s0,
                        offset_end=s1,
                        text=s["text"],
                        target_input=target_input,
                        context_input=context_input,
                        label_id=name_to_id[label_name],
                        label_name=label_name,
                    )
                )
    return examples


def _resolve_model_source(model_name_or_dir: str | pathlib.Path, cache_dir: pathlib.Path | None) -> str:
    p = pathlib.Path(str(model_name_or_dir))
    if p.exists():
        return str(p)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(cache_dir)
        snap_root = cache_dir / f"models--{str(model_name_or_dir).replace('/', '--')}" / "snapshots"
        if snap_root.exists():
            snaps = [d for d in snap_root.iterdir() if d.is_dir()]
            if snaps:
                return str(snaps[0])
    return str(model_name_or_dir)


def build_classifier_model(
    backbone_or_dir: str | pathlib.Path,
    label_names: list[str],
    seed: int = 42,
    cache_dir: pathlib.Path | None = None,
) -> tuple[Any, Any]:
    """Load tokenizer and SequenceClassification model (initialised 12-label head if backbone)."""
    set_seed(seed)
    source = _resolve_model_source(backbone_or_dir, cache_dir=cache_dir)
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}

    tokenizer = AutoTokenizer.from_pretrained(source)
    config = AutoConfig.from_pretrained(
        source,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForSequenceClassification.from_pretrained(source, config=config)
    model.to("cpu")
    return tokenizer, model


@torch.no_grad()
def predict_examples(
    tokenizer: Any,
    model: Any,
    examples: list[SpanExample],
    max_length: int = 192,
    batch_size: int = 32,
) -> tuple[list[int], list[list[float]]]:
    """Run deterministic CPU inference over contextualized span examples."""
    model.eval()
    preds: list[int] = []
    probs_all: list[list[float]] = []

    for start_i in range(0, len(examples), batch_size):
        batch = examples[start_i : start_i + batch_size]
        enc = tokenizer(
            [ex.target_input for ex in batch],
            [ex.context_input for ex in batch],
            padding=True,
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)
        batch_preds = torch.argmax(probs, dim=-1).tolist()
        preds.extend(int(p) for p in batch_preds)
        probs_all.extend([[round(float(v), 5) for v in row] for row in probs.tolist()])

    return preds, probs_all


class ContextualMeetingClassifier:
    """Reusable inference wrapper loading a saved 12-role meeting classifier checkpoint."""

    def __init__(self, checkpoint_dir: pathlib.Path | str, max_length: int = 192) -> None:
        self.checkpoint_dir = pathlib.Path(checkpoint_dir)
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            if not self.checkpoint_dir.exists():
                raise FileNotFoundError(f"Meeting classifier checkpoint not found: {self.checkpoint_dir}")
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.checkpoint_dir))
            self._model = AutoModelForSequenceClassification.from_pretrained(str(self.checkpoint_dir))
            self._model.to("cpu")
            self._model.eval()

    def unload(self) -> None:
        self._tokenizer = None
        self._model = None
        gc.collect()

    def predict_meeting(
        self,
        meeting_row: dict[str, Any],
        dataset_root: pathlib.Path,
        label_names: list[str],
        window_before: int = 2,
        window_after: int = 1,
    ) -> list[dict[str, Any]]:
        """Predict 12 semantic roles for all supplied spans of one meeting."""
        self._ensure_loaded()
        name_to_id = {name: i for i, name in enumerate(label_names)}
        src_path = dataset_root / meeting_row["source_file"]
        transcript = src_path.read_text(encoding="utf-8")
        spans = meeting_row["spans"]

        examples: list[SpanExample] = []
        for idx, s in enumerate(spans):
            s0, s1 = int(s["offset_start"]), int(s["offset_end"])
            if transcript[s0:s1] != s["text"]:
                raise ValueError(f"Offset mismatch in {meeting_row['meeting_id']} {s['span_id']}")
            prev_items = spans[max(0, idx - window_before) : idx]
            next_items = spans[idx + 1 : min(len(spans), idx + 1 + window_after)]
            prev_str = " / ".join(f"[{p['turn_id']}] {p['speaker']}: {p['text']}" for p in prev_items) or "NONE"
            next_str = " / ".join(f"[{n['turn_id']}] {n['speaker']}: {n['text']}" for n in next_items) or "NONE"
            lbl = s.get("label", label_names[0])
            examples.append(
                SpanExample(
                    meeting_id=meeting_row["meeting_id"],
                    split=meeting_row.get("split", "unknown"),
                    source_file=meeting_row["source_file"],
                    span_id=s["span_id"],
                    turn_id=s["turn_id"],
                    speaker=s["speaker"],
                    offset_start=s0,
                    offset_end=s1,
                    text=s["text"],
                    target_input=f"[{s['turn_id']}] {s['speaker']}: {s['text']}",
                    context_input=f"Previous context: {prev_str} || Next context: {next_str}",
                    label_id=name_to_id.get(lbl, 0),
                    label_name=lbl,
                )
            )

        pred_ids, probs = predict_examples(
            self._tokenizer,
            self._model,
            examples,
            max_length=self.max_length,
        )
        outputs: list[dict[str, Any]] = []
        for ex, pid, prob_vec in zip(examples, pred_ids, probs):
            outputs.append(
                {
                    "meeting_id": ex.meeting_id,
                    "source_file": ex.source_file,
                    "span_id": ex.span_id,
                    "turn_id": ex.turn_id,
                    "speaker": ex.speaker,
                    "offset_start": ex.offset_start,
                    "offset_end": ex.offset_end,
                    "text": ex.text,
                    "predicted_label_id": pid,
                    "predicted_label": label_names[pid],
                    "confidence": prob_vec[pid],
                }
            )
        return outputs


def _compute_class_weights(train_examples: list[SpanExample], num_classes: int) -> torch.Tensor:
    counts = [0] * num_classes
    for ex in train_examples:
        counts[ex.label_id] += 1
    total = len(train_examples)
    raw_weights = [math.sqrt(total / max(1, c)) for c in counts]
    mean_w = sum(raw_weights) / num_classes
    norm_weights = [w / mean_w for w in raw_weights]
    return torch.tensor(norm_weights, dtype=torch.float32)


def train_and_evaluate_meeting_classifier(
    settings: VaidhSettings,
    config: MeetingTrainConfig | None = None,
) -> dict[str, Any]:
    """Train contextual 12-role classifier on 80 train meetings, tune on 10 dev, evaluate initial vs fine-tuned on 10 public_eval."""
    cfg = config or MeetingTrainConfig()
    settings.paths.ensure_workspace_dirs()
    hf_cache = settings.paths.models_dir / "hf"
    proc = psutil.Process()

    schema_path = settings.paths.meetings_dir / "label_schema.json"
    label_names, name_to_id, _ = load_label_schema(schema_path)

    # 1. Load train (80), dev (10), public_eval (10) using full .txt transcripts via source_file
    train_examples = load_meeting_examples(
        settings.paths.meetings_dir / "train.jsonl",
        settings.paths.dataset_root,
        name_to_id,
        window_before=cfg.context_window_before,
        window_after=cfg.context_window_after,
    )
    dev_examples = load_meeting_examples(
        settings.paths.meetings_dir / "dev.jsonl",
        settings.paths.dataset_root,
        name_to_id,
        window_before=cfg.context_window_before,
        window_after=cfg.context_window_after,
    )
    eval_examples = load_meeting_examples(
        settings.paths.meetings_dir / "public_eval.jsonl",
        settings.paths.dataset_root,
        name_to_id,
        window_before=cfg.context_window_before,
        window_after=cfg.context_window_after,
    )

    # Assert strict meeting-level split isolation
    train_mids = {e.meeting_id for e in train_examples}
    dev_mids = {e.meeting_id for e in dev_examples}
    eval_mids = {e.meeting_id for e in eval_examples}
    assert len(train_mids & dev_mids) == 0
    assert len(train_mids & eval_mids) == 0
    assert len(dev_mids & eval_mids) == 0

    # 2. Save & evaluate Initial Baseline (pretrained backbone + seeded initialised 12-label head)
    initial_dir = settings.paths.models_dir / "meeting_classifier_initial"
    initial_dir.mkdir(parents=True, exist_ok=True)
    tokenizer, init_model = build_classifier_model(cfg.backbone_model, label_names, seed=cfg.seed, cache_dir=hf_cache)
    init_model.save_pretrained(str(initial_dir))
    tokenizer.save_pretrained(str(initial_dir))

    t_inf0 = time.perf_counter()
    init_eval_preds, _ = predict_examples(tokenizer, init_model, eval_examples, max_length=cfg.max_length, batch_size=cfg.batch_size)
    init_inf_sec = round(time.perf_counter() - t_inf0, 3)

    eval_gold = [ex.label_id for ex in eval_examples]
    initial_metrics = compute_meeting_role_metrics(eval_gold, init_eval_preds, label_names)
    del init_model
    gc.collect()

    # 3. Fine-tune identical architecture/label mapping/context on train only, selecting best epoch on dev macro-F1
    t_train0 = time.perf_counter()
    tokenizer, ft_model = build_classifier_model(cfg.backbone_model, label_names, seed=cfg.seed, cache_dir=hf_cache)

    class_weights = _compute_class_weights(train_examples, len(label_names)) if cfg.use_class_weights else None
    loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(ft_model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    total_steps = math.ceil(len(train_examples) / cfg.batch_size) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    finetuned_dir = settings.paths.models_dir / "meeting_classifier_finetuned"
    finetuned_dir.mkdir(parents=True, exist_ok=True)

    dev_gold = [ex.label_id for ex in dev_examples]
    best_dev_macro_f1 = -1.0
    best_epoch = 0
    epoch_logs: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        ft_model.train()
        indices = list(range(len(train_examples)))
        random.Random(cfg.seed + epoch).shuffle(indices)

        total_loss = 0.0
        steps = 0
        for start_i in range(0, len(indices), cfg.batch_size):
            batch_idx = indices[start_i : start_i + cfg.batch_size]
            batch = [train_examples[i] for i in batch_idx]
            enc = tokenizer(
                [ex.target_input for ex in batch],
                [ex.context_input for ex in batch],
                padding=True,
                truncation="only_second",
                max_length=cfg.max_length,
                return_tensors="pt",
            )
            labels_t = torch.tensor([ex.label_id for ex in batch], dtype=torch.long)

            optimizer.zero_grad()
            logits = ft_model(**enc).logits
            loss = loss_fct(logits, labels_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            steps += 1

        avg_loss = round(total_loss / max(1, steps), 6)
        dev_preds, _ = predict_examples(tokenizer, ft_model, dev_examples, max_length=cfg.max_length, batch_size=cfg.batch_size)
        dev_metrics = compute_meeting_role_metrics(dev_gold, dev_preds, label_names)
        dev_macro = dev_metrics["macro_f1"]

        epoch_entry = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "dev_macro_f1": dev_macro,
            "dev_accuracy": dev_metrics["accuracy"],
        }
        epoch_logs.append(epoch_entry)
        logger.info("Meeting Epoch %d/%d | %s", epoch, cfg.epochs, epoch_entry)

        if dev_macro > best_dev_macro_f1:
            best_dev_macro_f1 = dev_macro
            best_epoch = epoch
            ft_model.save_pretrained(str(finetuned_dir))
            tokenizer.save_pretrained(str(finetuned_dir))

    train_duration_sec = round(time.perf_counter() - t_train0, 3)
    train_rss_mib = round(proc.memory_info().rss / (1024 ** 2), 2)
    del ft_model
    gc.collect()

    # 4. Reload best dev-selected fine-tuned checkpoint and evaluate on untouched public_eval
    best_tok = AutoTokenizer.from_pretrained(str(finetuned_dir))
    best_model = AutoModelForSequenceClassification.from_pretrained(str(finetuned_dir))
    best_model.to("cpu")

    t_inf1 = time.perf_counter()
    ft_eval_preds, ft_eval_probs = predict_examples(best_tok, best_model, eval_examples, max_length=cfg.max_length, batch_size=cfg.batch_size)
    ft_inf_sec = round(time.perf_counter() - t_inf1, 3)
    finetuned_metrics = compute_meeting_role_metrics(eval_gold, ft_eval_preds, label_names)

    del best_model
    gc.collect()

    # 5. Save public_eval predictions JSONL and evaluation/training logs
    eval_dir = settings.paths.workspace_eval_dir
    preds_path = eval_dir / "task4_meeting_public_eval_predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as handle:
        for ex, p_init, p_ft, prob_vec in zip(eval_examples, init_eval_preds, ft_eval_preds, ft_eval_probs):
            handle.write(
                json.dumps(
                    {
                        "meeting_id": ex.meeting_id,
                        "source_file": ex.source_file,
                        "span_id": ex.span_id,
                        "turn_id": ex.turn_id,
                        "speaker": ex.speaker,
                        "offset_start": ex.offset_start,
                        "offset_end": ex.offset_end,
                        "text": ex.text,
                        "gold_label_id": ex.label_id,
                        "gold_label": ex.label_name,
                        "initial_pred_id": p_init,
                        "initial_pred": label_names[p_init],
                        "finetuned_pred_id": p_ft,
                        "finetuned_pred": label_names[p_ft],
                        "finetuned_confidence": prob_vec[p_ft],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary_payload = {
        "config": asdict(cfg),
        "label_order": label_names,
        "splits": {
            "train_meetings": len(train_mids),
            "train_spans": len(train_examples),
            "dev_meetings": len(dev_mids),
            "dev_spans": len(dev_examples),
            "public_eval_meetings": len(eval_mids),
            "public_eval_spans": len(eval_examples),
        },
        "initial_baseline_explanation": (
            f"Pretrained '{cfg.backbone_model}' with a newly initialised 12-label linear classification head "
            f"(seed={cfg.seed}), sharing identical tokenizer, span boundaries, 12-label mapping, and "
            "surrounding turn context window."
        ),
        "training_logs": {
            "epochs": epoch_logs,
            "best_epoch_selected_on_dev": best_epoch,
            "best_dev_macro_f1": best_dev_macro_f1,
            "train_duration_sec": train_duration_sec,
            "process_rss_mib": train_rss_mib,
        },
        "public_eval_comparison": {
            "initial_model": {
                "checkpoint_dir": str(initial_dir),
                "inference_sec": init_inf_sec,
                **initial_metrics,
            },
            "finetuned_model": {
                "checkpoint_dir": str(finetuned_dir),
                "inference_sec": ft_inf_sec,
                **finetuned_metrics,
            },
            "macro_f1_delta": round(finetuned_metrics["macro_f1"] - initial_metrics["macro_f1"], 6),
        },
        "predictions_path": str(preds_path),
    }

    metrics_path = eval_dir / "task4_meeting_metrics.json"
    metrics_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary_payload
