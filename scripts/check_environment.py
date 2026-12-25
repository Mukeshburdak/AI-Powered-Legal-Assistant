"""Environment and dependency verification script for Vaidh (CPU-only, lazy-loaded)."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import pathlib
import subprocess
import sys
from typing import Any


REQUIRED_IMPORTS: list[tuple[str, str]] = [
    ("streamlit", "streamlit"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("scipy", "scipy"),
    ("pymupdf", "pymupdf"),
    ("pdfplumber", "pdfplumber"),
    ("PIL", "pillow"),
    ("easyocr", "easyocr"),
    ("rapidfuzz", "rapidfuzz"),
    ("spacy", "spacy"),
    ("rank_bm25", "rank-bm25"),
    ("faiss", "faiss-cpu"),
    ("networkx", "networkx"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("sentence_transformers", "sentence-transformers"),
    ("accelerate", "accelerate"),
    ("psutil", "psutil"),
    ("pytest", "pytest"),
]


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-found"


def check_python_version() -> dict[str, Any]:
    ver = sys.version_info
    ok = ver.major == 3 and ver.minor == 12
    return {
        "ok": ok,
        "executable": sys.executable,
        "version": f"{ver.major}.{ver.minor}.{ver.micro}",
    }


def check_imports() -> dict[str, Any]:
    results: dict[str, dict[str, str | bool]] = {}
    all_ok = True
    for mod_name, dist_name in REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod_name)
            results[dist_name] = {"ok": True, "version": _pkg_version(dist_name)}
        except Exception as exc:  # pragma: no cover - diagnostic path
            all_ok = False
            results[dist_name] = {"ok": False, "version": _pkg_version(dist_name), "error": repr(exc)}
    return {"ok": all_ok, "packages": results}


def check_torch_cpu() -> dict[str, Any]:
    import torch

    cuda_available = torch.cuda.is_available()
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    b = torch.matmul(a, a.T)
    return {
        "ok": b.device.type == "cpu" and float(b[0, 0]) == 5.0,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "device": str(b.device),
        "threads": torch.get_num_threads(),
    }


def check_faiss() -> dict[str, Any]:
    import faiss
    import numpy as np

    dim = 16
    index = faiss.IndexFlatIP(dim)
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((10, dim)).astype("float32")
    faiss.normalize_L2(vectors)
    index.add(vectors)
    query = vectors[:1].copy()
    scores, indices = index.search(query, k=3)
    top_idx = int(indices[0][0])
    top_score = float(scores[0][0])
    return {
        "ok": index.ntotal == 10 and top_idx == 0 and abs(top_score - 1.0) < 1e-4,
        "ntotal": int(index.ntotal),
        "top_index": top_idx,
        "top_score": round(top_score, 6),
    }


def check_pymupdf(project_root: pathlib.Path) -> dict[str, Any]:
    import pymupdf

    sample_pdf = project_root / "Applied_AI_Student_Pack" / "data" / "matters" / "matter-a" / "petition.pdf"
    if not sample_pdf.exists():
        return {"ok": False, "error": f"Missing sample PDF: {sample_pdf}"}

    with pymupdf.open(sample_pdf) as doc:
        page_count = len(doc)
        text = doc[0].get_text("text") if page_count > 0 else ""

    return {
        "ok": page_count >= 1 and len(text.strip()) > 0,
        "sample_pdf": str(sample_pdf.relative_to(project_root)),
        "page_count": page_count,
        "page1_chars": len(text),
    }


def check_easyocr(init_reader: bool = False) -> dict[str, Any]:
    import easyocr

    model_dir = pathlib.Path.home() / ".EasyOCR" / "model"
    cached_weights = list(model_dir.glob("*.pth")) if model_dir.exists() else []
    if not init_reader and not cached_weights:
        return {
            "ok": True,
            "mode": "lazy_deferred",
            "gpu": False,
            "note": "EasyOCR imported cleanly; CPU model weights deferred (lazy loading) until OCR stage or --init-easyocr.",
        }

    reader = easyocr.Reader(["en"], gpu=False, verbose=False, download_enabled=init_reader)
    return {
        "ok": reader is not None,
        "mode": "initialized_cpu",
        "gpu": False,
        "cached_weight_files": len(cached_weights),
    }


def check_spacy() -> dict[str, Any]:
    import spacy

    nlp = spacy.load("en_core_web_sm")
    doc = nlp("Aster Components claimed INR 80,000 from Horizon Assemblies.")
    ents = [(ent.text, ent.label_) for ent in doc.ents]
    return {
        "ok": len(ents) > 0,
        "model": "en_core_web_sm",
        "spacy_version": spacy.__version__,
        "sample_entities": ents,
    }


def check_streamlit() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "streamlit", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout or proc.stderr).strip()
    return {
        "ok": proc.returncode == 0 and "Streamlit" in output,
        "output": output,
    }


def check_memory() -> dict[str, Any]:
    import os
    import psutil

    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    rss_mib = proc.memory_info().rss / (1024 ** 2)
    return {
        "total_ram_gb": round(vm.total / (1024 ** 3), 2),
        "available_ram_gb": round(vm.available / (1024 ** 3), 2),
        "available_ram_mib": round(vm.available / (1024 ** 2), 1),
        "percent_used": vm.percent,
        "process_rss_mib": round(rss_mib, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Vaidh Python 3.12 environment and dependencies.")
    parser.add_argument(
        "--init-easyocr",
        action="store_true",
        help="Initialize EasyOCR Reader on CPU (downloads/loads weights if missing).",
    )
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parent.parent

    py_res = check_python_version()
    imp_res = check_imports()
    torch_res = check_torch_cpu() if imp_res["packages"]["torch"]["ok"] else {"ok": False, "error": "torch not imported"}
    faiss_res = check_faiss() if imp_res["packages"]["faiss-cpu"]["ok"] else {"ok": False, "error": "faiss not imported"}
    fitz_res = check_pymupdf(project_root) if imp_res["packages"]["pymupdf"]["ok"] else {"ok": False, "error": "pymupdf not imported"}
    ocr_res = check_easyocr(init_reader=args.init_easyocr) if imp_res["packages"]["easyocr"]["ok"] else {"ok": False, "error": "easyocr not imported"}
    spacy_res = check_spacy() if imp_res["packages"]["spacy"]["ok"] else {"ok": False, "error": "spacy not imported"}
    st_res = check_streamlit() if imp_res["packages"]["streamlit"]["ok"] else {"ok": False, "error": "streamlit not imported"}
    mem_res = check_memory() if imp_res["packages"]["psutil"]["ok"] else {"ok": False, "error": "psutil not imported"}

    print("=== Vaidh Environment Verification ===")
    print(f"Python Executable : {py_res['executable']}")
    print(f"Python Version    : {py_res['version']} (3.12 required -> {'PASS' if py_res['ok'] else 'FAIL'})")
    print(f"System RAM        : {mem_res.get('available_ram_gb', '?')} GB available / {mem_res.get('total_ram_gb', '?')} GB total ({mem_res.get('available_ram_mib', '?')} MiB free)")
    print(f"Process RSS       : {mem_res.get('process_rss_mib', '?')} MiB")
    print("\n--- Package Versions & Imports ---")
    for dist_name, info in imp_res["packages"].items():
        status = "PASS" if info["ok"] else f"FAIL ({info.get('error', '')})"
        print(f"  {dist_name:<24} {str(info['version']):<14} [{status}]")

    print("\n--- Component Checks ---")
    print(f"  PyTorch CPU       : {'PASS' if torch_res['ok'] else 'FAIL'} | {torch_res}")
    print(f"  FAISS Index/Search: {'PASS' if faiss_res['ok'] else 'FAIL'} | {faiss_res}")
    print(f"  PyMuPDF PDF Read  : {'PASS' if fitz_res['ok'] else 'FAIL'} | {fitz_res}")
    print(f"  EasyOCR (CPU/Lazy): {'PASS' if ocr_res['ok'] else 'FAIL'} | {ocr_res}")
    print(f"  spaCy en_core_web : {'PASS' if spacy_res['ok'] else 'FAIL'} | {spacy_res}")
    print(f"  Streamlit CLI     : {'PASS' if st_res['ok'] else 'FAIL'} | {st_res}")

    all_passed = all(
        [
            py_res["ok"],
            imp_res["ok"],
            torch_res["ok"],
            faiss_res["ok"],
            fitz_res["ok"],
            ocr_res["ok"],
            spacy_res["ok"],
            st_res["ok"],
        ]
    )
    print(f"\nOVERALL STATUS: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
