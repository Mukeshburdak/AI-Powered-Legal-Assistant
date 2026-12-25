"""Dense FAISS retrieval over the 244-record legal corpus (CPU-only, lazy-loaded)."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import pathlib
from typing import Any

import faiss
import numpy as np

from vaidh.config.settings import RetrievalConfig
from vaidh.retrieval.filters import RetrievalResult, SearchFilters, load_corpus_chunks, matches_filters
from vaidh.security.isolation import ClientIsolationError

logger = logging.getLogger("vaidh.retrieval.dense")


class DenseRetriever:
    """FAISS IndexFlatIP dense retriever with L2-normalized embeddings and disk persistence."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        index: faiss.Index,
        model_name: str,
        config: RetrievalConfig | None = None,
        cache_dir: pathlib.Path | None = None,
    ) -> None:
        self.chunks = chunks
        self.index = index
        self.model_name = model_name
        self.config = config or RetrievalConfig()
        self.cache_dir = cache_dir
        self._model: Any = None
        self.indexed_record_ids = {c["document_id"] for c in chunks}

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, Any] = {"device": "cpu"}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs["cache_folder"] = str(self.cache_dir)
            cache_slug = f"models--{self.model_name.replace('/', '--')}"
            if (self.cache_dir / cache_slug).exists():
                kwargs["local_files_only"] = True

        try:
            logger.info("Lazy-loading dense embedding model: %s (cpu)", self.model_name)
            self._model = SentenceTransformer(self.model_name, **kwargs)
        except Exception as exc:
            if kwargs.get("local_files_only"):
                kwargs.pop("local_files_only", None)
                try:
                    self._model = SentenceTransformer(self.model_name, **kwargs)
                    return self._model
                except Exception:
                    pass
            fallback = self.config.dense_fallback_model_name
            if self.model_name != fallback:
                logger.warning("Failed to load %s (%s); falling back to %s", self.model_name, exc, fallback)
                self.model_name = fallback
                self._model = SentenceTransformer(fallback, **kwargs)
            else:
                raise
        return self._model

    def unload_model(self) -> None:
        """Unload SentenceTransformer model from RAM while keeping the lightweight FAISS index."""
        self._model = None
        gc.collect()

    @classmethod
    def build_from_chunks_jsonl(
        cls,
        chunks_jsonl_path: pathlib.Path | str,
        config: RetrievalConfig | None = None,
        cache_dir: pathlib.Path | None = None,
    ) -> "DenseRetriever":
        cfg = config or RetrievalConfig()
        chunks = load_corpus_chunks(chunks_jsonl_path)
        texts = [c["text"] for c in chunks]

        # Build temporary instance to load primary (or fallback) embedding model cleanly
        dummy_index = faiss.IndexFlatIP(1)
        instance = cls(chunks=chunks, index=dummy_index, model_name=cfg.dense_model_name, config=cfg, cache_dir=cache_dir)
        model = instance._get_model()

        logger.info("Encoding %d corpus chunks with %s (batch_size=%d)...", len(texts), instance.model_name, cfg.encode_batch_size)
        cls._assert_public_only_chunks(chunks)
        embeddings = model.encode(
            texts,
            batch_size=cfg.encode_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=cfg.normalize_embeddings,
        ).astype("float32")

        if cfg.normalize_embeddings:
            faiss.normalize_L2(embeddings)

        dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        instance.index = index
        logger.info("Built FAISS IndexFlatIP (ntotal=%d, dim=%d)", index.ntotal, dim)
        return instance

    @staticmethod
    def _file_sha256(path: pathlib.Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _assert_public_only_chunks(chunks: list[dict[str, Any]]) -> None:
        """Ensure private client matter documents never enter the shared public dense index."""
        for c in chunks:
            doc_id = str(c.get("document_id", "")).lower()
            split_val = str(c.get("split", "")).lower()
            if doc_id.startswith("matter-a") or doc_id.startswith("matter-b") or split_val in ("matter-a", "matter-b"):
                raise ClientIsolationError(
                    f"Refused to index private client record '{c.get('document_id')}' into shared public corpus."
                )

    @classmethod
    def compute_cache_key(
        cls,
        chunks_source_path: pathlib.Path | str,
        model_name: str,
        config: RetrievalConfig,
        dimension: int | None = None,
    ) -> str:
        """Derive deterministic cache key from corpus file SHA-256, model, dimension, and config."""
        src_sha = cls._file_sha256(pathlib.Path(chunks_source_path))
        payload = {
            "source_chunks_sha256": src_sha,
            "model_name": model_name,
            "dimension": dimension,
            "normalize_embeddings": config.normalize_embeddings,
            "encode_batch_size": config.encode_batch_size,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def save(
        self,
        index_dir: pathlib.Path | str,
        chunks_source_path: pathlib.Path | str | None = None,
    ) -> dict[str, pathlib.Path]:
        """Atomically persist FAISS index, chunks, and SHA-256 integrity metadata."""
        self._assert_public_only_chunks(self.chunks)
        out_dir = pathlib.Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = out_dir / "dense_faiss.index"
        meta_path = out_dir / "dense_meta.json"
        chunks_path = out_dir / "dense_chunks.jsonl"

        pid = os.getpid()
        tmp_faiss = out_dir / f".dense_faiss.index.{pid}.tmp"
        tmp_chunks = out_dir / f".dense_chunks.jsonl.{pid}.tmp"
        tmp_meta = out_dir / f".dense_meta.json.{pid}.tmp"

        faiss.write_index(self.index, str(tmp_faiss))
        with tmp_chunks.open("w", encoding="utf-8") as handle:
            for c in self.chunks:
                handle.write(json.dumps(c, ensure_ascii=False) + "\n")

        faiss_sha = self._file_sha256(tmp_faiss)
        chunks_sha = self._file_sha256(tmp_chunks)
        source_sha = self._file_sha256(pathlib.Path(chunks_source_path)) if chunks_source_path else chunks_sha
        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "source_chunks_sha256": source_sha,
                    "model_name": self.model_name,
                    "dimension": int(self.index.d),
                    "normalize_embeddings": self.config.normalize_embeddings,
                    "encode_batch_size": self.config.encode_batch_size,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        meta_payload = {
            "model_name": self.model_name,
            "ntotal": int(self.index.ntotal),
            "dimension": int(self.index.d),
            "normalize_embeddings": self.config.normalize_embeddings,
            "encode_batch_size": self.config.encode_batch_size,
            "indexed_records": len(self.indexed_record_ids),
            "total_chunks": len(self.chunks),
            "source_chunks_sha256": source_sha,
            "faiss_index_sha256": faiss_sha,
            "chunks_sha256": chunks_sha,
            "cache_key": cache_key,
            "scope": "public_shared",
        }
        tmp_meta.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        os.replace(tmp_faiss, faiss_path)
        os.replace(tmp_chunks, chunks_path)
        os.replace(tmp_meta, meta_path)
        logger.info("Atomically persisted dense FAISS index to %s (cache_key=%s)", out_dir, cache_key[:12])
        return {"faiss_index": faiss_path, "meta": meta_path, "chunks": chunks_path}

    @classmethod
    def load(
        cls,
        index_dir: pathlib.Path | str,
        config: RetrievalConfig | None = None,
        cache_dir: pathlib.Path | None = None,
        validate_integrity: bool = False,
        chunks_source_path: pathlib.Path | str | None = None,
    ) -> "DenseRetriever":
        in_dir = pathlib.Path(index_dir)
        faiss_path = in_dir / "dense_faiss.index"
        meta_path = in_dir / "dense_meta.json"
        chunks_path = in_dir / "dense_chunks.jsonl"
        if not faiss_path.exists() or not meta_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"Missing dense index artifacts under {in_dir}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = config or RetrievalConfig()

        if validate_integrity:
            if meta.get("scope") != "public_shared":
                raise ValueError(f"Invalid dense cache scope: {meta.get('scope')!r}")
            expected_faiss_sha = meta.get("faiss_index_sha256")
            expected_chunks_sha = meta.get("chunks_sha256")
            if not expected_faiss_sha or cls._file_sha256(faiss_path) != expected_faiss_sha:
                raise ValueError("FAISS index checksum mismatch (corrupt or incomplete cache).")
            if not expected_chunks_sha or cls._file_sha256(chunks_path) != expected_chunks_sha:
                raise ValueError("Dense chunks JSONL checksum mismatch (corrupt or stale cache).")
            if chunks_source_path is not None:
                expected_key = cls.compute_cache_key(
                    chunks_source_path,
                    model_name=meta["model_name"],
                    config=cfg,
                    dimension=int(meta["dimension"]),
                )
                if meta.get("cache_key") != expected_key:
                    raise ValueError("Dense cache key mismatch against current corpus/configuration (stale cache).")

        index = faiss.read_index(str(faiss_path))
        chunks = load_corpus_chunks(chunks_path)
        cls._assert_public_only_chunks(chunks)

        if validate_integrity and (int(index.ntotal) != len(chunks) or int(index.d) != int(meta["dimension"])):
            raise ValueError(
                f"FAISS shape mismatch: ntotal={index.ntotal} vs chunks={len(chunks)}, d={index.d} vs {meta['dimension']}"
            )

        return cls(
            chunks=chunks,
            index=index,
            model_name=meta["model_name"],
            config=cfg,
            cache_dir=cache_dir,
        )

    @classmethod
    def load_or_build_cached(
        cls,
        index_dir: pathlib.Path | str,
        chunks_jsonl_path: pathlib.Path | str,
        config: RetrievalConfig | None = None,
        cache_dir: pathlib.Path | None = None,
        force_rebuild: bool = False,
    ) -> tuple["DenseRetriever", dict[str, Any]]:
        """Load validated persistent dense cache, or atomically rebuild on missing/stale/corrupt/bypass."""
        cfg = config or RetrievalConfig()
        in_dir = pathlib.Path(index_dir)
        reason = "force_rebuild_requested" if force_rebuild else ""

        if not force_rebuild:
            try:
                retriever = cls.load(
                    in_dir,
                    config=cfg,
                    cache_dir=cache_dir,
                    validate_integrity=True,
                    chunks_source_path=chunks_jsonl_path,
                )
                meta = json.loads((in_dir / "dense_meta.json").read_text(encoding="utf-8"))
                return retriever, {
                    "status": "cache_hit",
                    "cache_key": meta["cache_key"],
                    "index_dir": str(in_dir),
                }
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                logger.warning("Dense cache invalid/missing at %s (%s); rebuilding safely.", in_dir, reason)

        retriever = cls.build_from_chunks_jsonl(
            chunks_jsonl_path=chunks_jsonl_path,
            config=cfg,
            cache_dir=cache_dir,
        )
        retriever.save(in_dir, chunks_source_path=chunks_jsonl_path)
        meta = json.loads((in_dir / "dense_meta.json").read_text(encoding="utf-8"))
        return retriever, {
            "status": "rebuilt",
            "reason": reason,
            "cache_key": meta["cache_key"],
            "index_dir": str(in_dir),
        }

    def _format_query(self, query: str) -> str:
        # BGE v1.5 recommends a short query instruction prefix for retrieval queries
        if "bge-" in self.model_name.lower():
            return f"Represent this sentence for searching relevant passages: {query}"
        return query

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[RetrievalResult]:
        """Encode query on CPU and search filter-eligible FAISS vectors."""
        if not query or not query.strip() or top_k <= 0:
            return []

        eligible_indices = [i for i, chunk in enumerate(self.chunks) if matches_filters(chunk, filters)]
        if not eligible_indices:
            return []

        model = self._get_model()
        formatted = self._format_query(query.strip())
        q_vec = model.encode(
            [formatted],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=self.config.normalize_embeddings,
        ).astype("float32")
        if self.config.normalize_embeddings:
            faiss.normalize_L2(q_vec)

        k_eff = min(top_k, len(eligible_indices))
        if len(eligible_indices) == len(self.chunks):
            scores, indices = self.index.search(q_vec, k_eff)
        else:
            sel = faiss.IDSelectorArray(np.asarray(eligible_indices, dtype=np.int64))
            params = faiss.SearchParameters(sel=sel)
            scores, indices = self.index.search(q_vec, k_eff, params=params)

        results: list[RetrievalResult] = []
        for rank_idx, (chunk_idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            idx_int = int(chunk_idx)
            if idx_int < 0:
                continue
            c = self.chunks[idx_int]
            results.append(
                RetrievalResult(
                    chunk_id=c["chunk_id"],
                    document_id=c["document_id"],
                    case_family_id=c["case_family_id"],
                    document_type=c["document_type"],
                    title=c.get("title", ""),
                    court=c.get("court"),
                    decision_date=c.get("decision_date"),
                    language=c.get("language", "en"),
                    split=c.get("split", "unknown"),
                    offset_start=int(c["offset_start"]),
                    offset_end=int(c["offset_end"]),
                    text=c["text"],
                    text_sha256=c["text_sha256"],
                    page_numbers=list(c.get("page_numbers", [])),
                    score=round(float(score), 6),
                    method="dense",
                    rank=rank_idx,
                    metadata={"model_name": self.model_name},
                )
            )
        return results

    def search_cached(
        self,
        query: str,
        top_k: int = 5,
        filters: SearchFilters | None = None,
        query_cache: Any | None = None,
        active_matter_id: str = "public_shared",
        cache_key: str = "unvalidated",
    ) -> tuple[list[RetrievalResult], bool]:
        """Run public-corpus dense search with optional scope-bound query cache."""
        if query_cache is not None:
            payload = {
                "index_cache_key": cache_key,
                "model_name": self.model_name,
                "query": query.strip(),
                "top_k": top_k,
                "filters": {
                    "court": filters.court if filters else None,
                    "decision_date_to": filters.decision_date_to if filters else None,
                    "document_type": filters.document_type if filters else None,
                },
            }
            cached_rows = query_cache.get(
                active_matter_id=active_matter_id,
                operation="public_dense_search",
                payload=payload,
            )
            if cached_rows is not None:
                return [RetrievalResult(**row) for row in cached_rows], True

        results = self.search(query=query, top_k=top_k, filters=filters)
        if query_cache is not None and results:
            query_cache.set(
                active_matter_id=active_matter_id,
                operation="public_dense_search",
                payload=payload,
                value=[r.to_dict() for r in results],
            )
        return results, False
