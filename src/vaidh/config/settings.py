"""Centralized configuration for Vaidh (CPU-only, relative paths, zero hardcoded machine paths)."""

from __future__ import annotations

import logging
import os
import pathlib
from dataclasses import dataclass, field


def resolve_project_root() -> pathlib.Path:
    """Resolve project root from VAIDH_PROJECT_ROOT env var or repository structure."""
    env_root = os.environ.get("VAIDH_PROJECT_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    return pathlib.Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem paths relative to project root."""

    project_root: pathlib.Path
    dataset_root: pathlib.Path
    data_dir: pathlib.Path
    clean_corpus_path: pathlib.Path
    splits_path: pathlib.Path
    required_inputs_path: pathlib.Path
    document_manifest_path: pathlib.Path
    scenario_checks_path: pathlib.Path
    raw_pdfs_dir: pathlib.Path
    matters_dir: pathlib.Path
    client_a_dir: pathlib.Path
    client_b_dir: pathlib.Path
    meetings_dir: pathlib.Path
    evaluation_dir: pathlib.Path
    references_dir: pathlib.Path
    retrieval_queries_path: pathlib.Path
    retrieval_references_path: pathlib.Path
    ocr_ground_truth_path: pathlib.Path
    claim_checks_path: pathlib.Path
    review_example_path: pathlib.Path
    workspace_dir: pathlib.Path
    extracted_dir: pathlib.Path
    ocr_dir: pathlib.Path
    entities_dir: pathlib.Path
    annotations_dir: pathlib.Path
    indexes_dir: pathlib.Path
    graph_dir: pathlib.Path
    workspace_eval_dir: pathlib.Path
    models_dir: pathlib.Path
    logs_dir: pathlib.Path
    metrics_dir: pathlib.Path
    cache_dir: pathlib.Path

    @classmethod
    def from_root(cls, project_root: pathlib.Path) -> "ProjectPaths":
        dataset_root = project_root / "Applied_AI_Student_Pack"
        data_dir = dataset_root / "data"
        workspace_dir = project_root / "workspace"
        return cls(
            project_root=project_root,
            dataset_root=dataset_root,
            data_dir=data_dir,
            clean_corpus_path=data_dir / "clean_corpus" / "documents.jsonl",
            splits_path=data_dir / "clean_corpus" / "splits.jsonl",
            required_inputs_path=data_dir / "required_inputs.json",
            document_manifest_path=data_dir / "document_manifest.json",
            scenario_checks_path=data_dir / "scenario_checks.json",
            raw_pdfs_dir=data_dir / "raw_pdfs",
            matters_dir=data_dir / "matters",
            client_a_dir=data_dir / "matters" / "matter-a",
            client_b_dir=data_dir / "matters" / "matter-b",
            meetings_dir=data_dir / "meetings",
            evaluation_dir=data_dir / "evaluation",
            references_dir=data_dir / "references",
            retrieval_queries_path=data_dir / "evaluation" / "retrieval_queries.jsonl",
            retrieval_references_path=data_dir / "evaluation" / "retrieval_reference_passages.jsonl",
            ocr_ground_truth_path=data_dir / "references" / "ocr_ground_truth.jsonl",
            claim_checks_path=data_dir / "references" / "claim_checks.jsonl",
            review_example_path=data_dir / "references" / "review_example.json",
            workspace_dir=workspace_dir,
            extracted_dir=workspace_dir / "extracted",
            ocr_dir=workspace_dir / "ocr",
            entities_dir=workspace_dir / "entities",
            annotations_dir=workspace_dir / "annotations",
            indexes_dir=workspace_dir / "indexes",
            graph_dir=workspace_dir / "graph",
            workspace_eval_dir=workspace_dir / "evaluation",
            models_dir=workspace_dir / "models",
            logs_dir=workspace_dir / "logs",
            metrics_dir=workspace_dir / "metrics",
            cache_dir=workspace_dir / "cache",
        )

    def ensure_workspace_dirs(self) -> None:
        """Create writable workspace directories without touching original datasets."""
        for directory in (
            self.workspace_dir,
            self.extracted_dir,
            self.ocr_dir,
            self.entities_dir,
            self.annotations_dir,
            self.indexes_dir,
            self.graph_dir,
            self.workspace_eval_dir,
            self.models_dir,
            self.logs_dir,
            self.metrics_dir,
            self.cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class PDFConfig:
    """Configuration for PDF native extraction and fallback decisions."""

    primary_library: str = "pymupdf"
    min_native_chars: int = 25
    detect_corrupted_text: bool = True
    render_dpi: int = 200
    fallback_render_dpi: int = 250


@dataclass(frozen=True)
class OCRConfig:
    """Configuration for CPU-only, lazy-loaded EasyOCR."""

    languages: tuple[str, ...] = ("en", "hi")
    gpu: bool = False
    lazy_load: bool = True
    unload_after_page: bool = False
    max_cached_readers: int = 1
    model_storage_subdir: str = "easyocr"


@dataclass(frozen=True)
class ChunkConfig:
    """Configuration for offset-preserving corpus chunking."""

    chunk_size: int = 1200
    chunk_overlap: int = 200
    boundary_snap_window: int = 160
    min_chunk_chars: int = 100


@dataclass(frozen=True)
class ClientConfig:
    """Client isolation folder mapping."""

    client_folders: dict[str, str] = field(
        default_factory=lambda: {
            "matter-a": "data/matters/matter-a",
            "matter-b": "data/matters/matter-b",
        }
    )
    shared_scope: str = "public_corpus"


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for Sparse BM25, Dense FAISS, and Hybrid RRF retrieval."""

    dense_model_name: str = "BAAI/bge-small-en-v1.5"
    dense_fallback_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    encode_batch_size: int = 32
    normalize_embeddings: bool = True
    rrf_k: int = 60
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    candidate_pool_k: int = 40
    top_k: int = 5


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration."""

    level: str = "INFO"
    log_filename: str = "vaidh.log"
    format_str: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


@dataclass(frozen=True)
class VaidhSettings:
    """Top-level immutable settings bundle for Vaidh."""

    paths: ProjectPaths
    pdf: PDFConfig = field(default_factory=PDFConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    clients: ClientConfig = field(default_factory=ClientConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def get_settings(project_root: pathlib.Path | str | None = None) -> VaidhSettings:
    """Construct VaidhSettings anchored to project_root (or auto-detected root)."""
    root = pathlib.Path(project_root).resolve() if project_root else resolve_project_root()
    paths = ProjectPaths.from_root(root)
    return VaidhSettings(paths=paths)


def setup_logging(settings: VaidhSettings | None = None) -> logging.Logger:
    """Configure root logger for console and workspace log file output."""
    cfg = settings or get_settings()
    cfg.paths.ensure_workspace_dirs()
    log_path = cfg.paths.logs_dir / cfg.logging.log_filename

    logger = logging.getLogger("vaidh")
    logger.setLevel(getattr(logging, cfg.logging.level.upper(), logging.INFO))
    if not logger.handlers:
        formatter = logging.Formatter(cfg.logging.format_str)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger
