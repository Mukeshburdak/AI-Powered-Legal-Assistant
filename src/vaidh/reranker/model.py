"""CPU-feasible Cross-Encoder reranker baseline, fine-tuning, and checkpoint scoring."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import pathlib
import random
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import psutil
import torch

from vaidh.retrieval.filters import RetrievalResult

logger = logging.getLogger("vaidh.reranker.model")

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RerankerTrainConfig:
    """Hyperparameters and determinism settings for Cross-Encoder fine-tuning."""

    base_model_name: str = DEFAULT_CROSS_ENCODER_MODEL
    seed: int = 42
    epochs: int = 4
    batch_size: int = 8
    learning_rate: float = 2e-5
    max_length: int = 384
    warmup_ratio: float = 0.1


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_checkpoint_hashes(checkpoint_dir: pathlib.Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for fname in ("model.safetensors", "pytorch_model.bin", "config.json"):
        fp = checkpoint_dir / fname
        if fp.exists():
            hashes[fname] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return hashes


def _load_cross_encoder(
    model_name_or_path: str | pathlib.Path,
    max_length: int = 384,
    cache_dir: pathlib.Path | None = None,
) -> Any:
    import os
    from sentence_transformers import CrossEncoder

    model_str = str(model_name_or_path)
    is_local_dir = pathlib.Path(model_str).exists()
    kwargs: dict[str, Any] = {"device": "cpu", "max_length": max_length}

    if not is_local_dir and cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = str(cache_dir)
        snap_root = cache_dir / f"models--{model_str.replace('/', '--')}" / "snapshots"
        if snap_root.exists():
            snapshots = [p for p in snap_root.iterdir() if p.is_dir()]
            if snapshots:
                # Pass exact local snapshot path so transformers loads 100% offline
                return CrossEncoder(str(snapshots[0]), **kwargs)

    return CrossEncoder(model_str, **kwargs)


class CrossEncoderReranker:
    """Wrapper for pretrained or frozen fine-tuned Cross-Encoder scoring."""

    def __init__(
        self,
        model_name_or_path: str | pathlib.Path,
        method_label: str,
        max_length: int = 384,
        cache_dir: pathlib.Path | None = None,
    ) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.method_label = method_label
        self.max_length = max_length
        self.cache_dir = cache_dir
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            logger.info("Lazy-loading CrossEncoder (%s) from %s", self.method_label, self.model_name_or_path)
            self._model = _load_cross_encoder(
                self.model_name_or_path,
                max_length=self.max_length,
                cache_dir=self.cache_dir,
            )
        return self._model

    def unload(self) -> None:
        self._model = None
        gc.collect()

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        model = self._get_model()
        scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Score a fixed candidate pool and sort highest relevance score first."""
        if not candidates:
            return []
        pairs = [(query, c.text) for c in candidates]
        scores = self.score_pairs(pairs)

        scored = list(zip(candidates, scores))
        # Deterministic sort: descending reranker score, tie-break by original Hybrid rank then chunk_id
        scored.sort(key=lambda item: (-item[1], item[0].rank, item[0].chunk_id))
        if top_k is not None:
            scored = scored[:top_k]

        reranked: list[RetrievalResult] = []
        for new_rank, (cand, r_score) in enumerate(scored, start=1):
            new_meta = dict(cand.metadata)
            new_meta["original_hybrid_rank"] = cand.rank
            new_meta["original_hybrid_score"] = cand.score
            new_meta["reranker_model"] = self.model_name_or_path
            reranked.append(
                replace(
                    cand,
                    score=round(float(r_score), 6),
                    method=self.method_label,
                    rank=new_rank,
                    metadata=new_meta,
                )
            )
        return reranked


def compute_grouped_mrr_at_k(
    rows: list[dict[str, Any]],
    scores: list[float],
    k: int = 5,
) -> float:
    """Compute mean reciprocal rank averaged across grouped questions."""
    by_q: dict[str, list[tuple[dict[str, Any], float]]] = {}
    for row, sc in zip(rows, scores):
        by_q.setdefault(row["question_id"], []).append((row, sc))

    rrs: list[float] = []
    for qid, items in sorted(by_q.items()):
        items.sort(key=lambda x: (-x[1], x[0]["pair_id"]))
        rr = 0.0
        for rank_idx, (row, _) in enumerate(items[:k], start=1):
            if int(row["label"]) == 1:
                rr = 1.0 / rank_idx
                break
        rrs.append(rr)
    return round(sum(rrs) / max(1, len(rrs)), 6)


def train_cross_encoder_reranker(
    train_rows: list[dict[str, Any]],
    config: RerankerTrainConfig,
    output_dir: pathlib.Path | str,
    cache_dir: pathlib.Path | None = None,
    val_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fine-tune compact Cross-Encoder on CPU with BCEWithLogitsLoss and save frozen checkpoint."""
    set_deterministic_seed(config.seed)
    out_path = pathlib.Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process()
    t0 = time.perf_counter()

    model = _load_cross_encoder(config.base_model_name, max_length=config.max_length, cache_dir=cache_dir)

    epoch_logs: list[dict[str, Any]] = []
    loss_fct = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=config.learning_rate, weight_decay=0.01)

    model.model.to("cpu")
    for epoch in range(1, config.epochs + 1):
        model.model.train()
        indices = list(range(len(train_rows)))
        random.Random(config.seed + epoch).shuffle(indices)
        total_loss = 0.0
        steps = 0
        for start_i in range(0, len(indices), config.batch_size):
            batch_idx = indices[start_i : start_i + config.batch_size]
            q_batch = [train_rows[i]["question"] for i in batch_idx]
            p_batch = [train_rows[i]["exact_passage"] for i in batch_idx]
            y_batch = torch.tensor([float(train_rows[i]["label"]) for i in batch_idx], dtype=torch.float32)

            enc = model.tokenizer(
                q_batch,
                p_batch,
                padding=True,
                truncation=True,
                max_length=config.max_length,
                return_tensors="pt",
            )
            optimizer.zero_grad()
            logits = model.model(**enc).logits.view(-1)
            loss = loss_fct(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        avg_loss = round(total_loss / max(1, steps), 6)
        epoch_entry: dict[str, Any] = {"epoch": epoch, "train_bce_loss": avg_loss}

        if val_rows:
            model.model.eval()
            val_pairs = [(r["question"], r["exact_passage"]) for r in val_rows]
            with torch.no_grad():
                val_scores = [float(s) for s in model.predict(val_pairs, batch_size=16, show_progress_bar=False)]
            epoch_entry["val_mrr@5"] = compute_grouped_mrr_at_k(val_rows, val_scores, k=5)

        epoch_logs.append(epoch_entry)
        logger.info("Epoch %d/%d | %s", epoch, config.epochs, epoch_entry)

    # Save frozen model checkpoint
    model.save(str(out_path))
    elapsed = round(time.perf_counter() - t0, 3)
    rss_mib = round(proc.memory_info().rss / (1024 ** 2), 2)
    ckpt_hashes = _compute_checkpoint_hashes(out_path)

    del model
    gc.collect()

    train_meta = {
        "config": asdict(config),
        "train_pair_count": len(train_rows),
        "val_pair_count": len(val_rows) if val_rows else 0,
        "epoch_logs": epoch_logs,
        "final_train_loss": epoch_logs[-1]["train_bce_loss"] if epoch_logs else None,
        "final_val_mrr@5": epoch_logs[-1].get("val_mrr@5") if epoch_logs else None,
        "duration_sec": elapsed,
        "process_rss_mib": rss_mib,
        "checkpoint_dir": str(out_path),
        "checkpoint_sha256": ckpt_hashes,
    }
    (out_path / "training_metadata.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    return train_meta
