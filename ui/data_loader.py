"""Data loading and live corpus statistics derived from disk records.

Reads real files from the project's data directory layout without hardcoded
mock counts. Supports both the workspace's chunk JSON format
(`data/processed/chunk_clean_json/<industry>/*_chunk_clean.json`) and the
blueprint's canonical `data/processed/chunks.jsonl`.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_RAW_DIR = DATA_DIR / "images_raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHUNK_CLEAN_DIR = PROCESSED_DIR / "chunk_clean_json"
CHUNKS_JSONL_PATH = PROCESSED_DIR / "chunks.jsonl"
INVENTORY_CSV_PATH = PROCESSED_DIR / "inventory.csv"
OCR_REVIEW_CSV_PATH = PROCESSED_DIR / "ocr_review.csv"
INDEXES_DIR = DATA_DIR / "indexes"
INDEX_MANIFEST_PATH = INDEXES_DIR / "index_manifest.json"
CHROMA_DIR = INDEXES_DIR / "chroma"
BM25_DIR = INDEXES_DIR / "bm25"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
PDF_EXTENSIONS = {".pdf"}


@dataclass
class ChunkRecord:
    chunk_id: str
    document_id: str
    industry: str
    filename: str
    page_start: int | None
    page_end: int | None
    section_title: str
    chunk_text: str
    doc_type: str = "PDF"
    version: str = "unknown"
    effective_date: str = "unknown"
    document_status: str = "current"
    ocr_uncertain: bool = False
    source_json_path: str = ""
    chunk_index: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def page_label(self) -> str:
        if self.page_start is None:
            return "N/A"
        if self.page_end is None or self.page_end == self.page_start:
            return str(self.page_start)
        return f"{self.page_start}-{self.page_end}"


def _safe_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _normalize_chunk(raw: dict[str, Any], source_path: Path, fallback_industry: str) -> ChunkRecord | None:
    chunk_text = str(
        raw.get("chunk_text")
        or raw.get("text")
        or raw.get("content_clean")
        or raw.get("text_clean")
        or ""
    ).strip()
    if not chunk_text:
        return None

    industry = str(raw.get("industry") or fallback_industry or "Unspecified").strip()
    filename = str(raw.get("filename") or source_path.stem).strip()
    document_id = str(raw.get("document_id") or Path(filename).stem).strip()
    page_start = _safe_int(raw.get("page_start", raw.get("page_number", raw.get("page"))))
    page_end = _safe_int(raw.get("page_end", page_start))
    chunk_index = _safe_int(raw.get("chunk_index")) or 0
    chunk_id = str(
        raw.get("chunk_id")
        or f"{document_id}_P{page_start or 0:03d}_C{chunk_index:02d}"
    )
    section_title = str(raw.get("section_title") or raw.get("section") or "").strip()

    ext = Path(filename).suffix.lower()
    raw_file_type = str(raw.get("file_type") or "").lower()
    if ext in IMAGE_EXTENSIONS or raw_file_type in {"image", "png", "jpg", "jpeg"}:
        doc_type = "Images"
    else:
        doc_type = "PDF"

    ocr_quality = str(raw.get("ocr_quality") or "").lower()
    ocr_uncertain = bool(raw.get("ocr_uncertain")) or ocr_quality in {
        "review_required",
        "low",
        "uncertain",
        "needs_review",
    }

    version = str(raw.get("version") or raw.get("document_version") or "unknown")
    effective_date = str(raw.get("effective_date") or "unknown")
    document_status = str(raw.get("document_status") or "current").lower()

    known_keys = {
        "chunk_id", "document_id", "industry", "filename", "page_start", "page_end",
        "page_number", "page", "section_title", "section", "chunk_text", "text",
        "content_clean", "text_clean", "chunk_index", "file_type", "ocr_quality",
        "ocr_uncertain", "version", "document_version", "effective_date", "document_status",
    }
    extra = {k: v for k, v in raw.items() if k not in known_keys}

    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=document_id,
        industry=industry,
        filename=filename,
        page_start=page_start,
        page_end=page_end,
        section_title=section_title,
        chunk_text=chunk_text,
        doc_type=doc_type,
        version=version,
        effective_date=effective_date,
        document_status=document_status,
        ocr_uncertain=ocr_uncertain,
        source_json_path=str(source_path),
        chunk_index=chunk_index,
        extra=extra,
    )


def load_all_chunks() -> list[ChunkRecord]:
    """Load all normalized chunks from processed JSON / JSONL artifacts."""
    chunks: list[ChunkRecord] = []
    seen_ids: set[str] = set()

    if CHUNKS_JSONL_PATH.exists():
        try:
            with CHUNKS_JSONL_PATH.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = _normalize_chunk(json.loads(line), CHUNKS_JSONL_PATH, "Unspecified")
                    if rec and rec.chunk_id not in seen_ids:
                        seen_ids.add(rec.chunk_id)
                        chunks.append(rec)
        except (OSError, json.JSONDecodeError):
            pass

    if CHUNK_CLEAN_DIR.exists():
        for json_file in sorted(CHUNK_CLEAN_DIR.rglob("*.json")):
            rel_parts = json_file.relative_to(CHUNK_CLEAN_DIR).parts
            fallback_industry = rel_parts[0] if len(rel_parts) > 1 else "Unspecified"
            try:
                with json_file.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue

            items = payload if isinstance(payload, list) else payload.get("chunks", [payload]) if isinstance(payload, dict) else []
            for item in items:
                if not isinstance(item, dict):
                    continue
                rec = _normalize_chunk(item, json_file, fallback_industry)
                if rec and rec.chunk_id not in seen_ids:
                    seen_ids.add(rec.chunk_id)
                    chunks.append(rec)

    return chunks


def get_available_industries(chunks: list[ChunkRecord] | None = None) -> list[str]:
    industries: set[str] = set()
    if chunks:
        industries.update(c.industry for c in chunks if c.industry)
    for folder in (CHUNK_CLEAN_DIR, RAW_DIR, IMAGES_RAW_DIR):
        if folder.exists():
            for child in folder.iterdir():
                if child.is_dir() and not child.name.startswith("."):
                    industries.add(child.name)
    return sorted(industries)


def get_available_versions(chunks: list[ChunkRecord]) -> list[str]:
    versions = {c.version for c in chunks if c.version and c.version.lower() != "unknown"}
    return sorted(versions, reverse=True)


def locate_original_file(filename: str, industry: str = "") -> Path | None:
    """Best-effort lookup for the original raw PDF/image matching a citation."""
    if not filename:
        return None
    search_roots = []
    if industry:
        search_roots.extend([RAW_DIR / industry, IMAGES_RAW_DIR / industry])
    search_roots.extend([RAW_DIR, IMAGES_RAW_DIR, DATA_DIR])

    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            return direct
    for root in (RAW_DIR, IMAGES_RAW_DIR):
        if not root.exists():
            continue
        for match in root.rglob(filename):
            if match.is_file():
                return match
    return None


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def read_index_manifest() -> dict[str, Any]:
    if not INDEX_MANIFEST_PATH.exists():
        return {}
    try:
        with INDEX_MANIFEST_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_ocr_review_rows() -> list[dict[str, str]]:
    rows = _read_csv_rows(OCR_REVIEW_CSV_PATH)
    if rows:
        return rows
    # Also scan inventory for OCR-flagged rows
    inv_rows = _read_csv_rows(INVENTORY_CSV_PATH)
    return [
        r for r in inv_rows
        if str(r.get("OCR_required") or r.get("ocr_required") or "").lower() in {"true", "1", "yes"}
        or str(r.get("extraction_quality") or "").lower() in {"review_required", "low", "needs_review"}
    ]


def get_admin_stats(chunks: list[ChunkRecord]) -> dict[str, Any]:
    """Compute Section 12.3 admin dashboard counts from actual disk records."""
    inventory_rows = _read_csv_rows(INVENTORY_CSV_PATH)
    ocr_rows = get_ocr_review_rows()
    manifest = read_index_manifest()

    per_ind: dict[str, dict[str, int]] = {}

    def ensure(ind: str) -> dict[str, int]:
        ind = ind.strip() or "Unspecified"
        if ind not in per_ind:
            per_ind[ind] = {
                "PDFs": 0,
                "Images": 0,
                "Parsed": 0,
                "OCR review": 0,
                "Indexed": 0,
            }
        return per_ind[ind]

    failed_files = 0
    needs_review = 0

    if inventory_rows:
        for row in inventory_rows:
            ind = row.get("industry") or "Unspecified"
            bucket = ensure(ind)
            ftype = (row.get("file_type") or Path(row.get("filename", "")).suffix).lower().lstrip(".")
            status = (row.get("processing_status") or "").lower()
            quality = (row.get("extraction_quality") or "").lower()

            if ftype == "pdf":
                bucket["PDFs"] += 1
            elif ftype in {"png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "image"}:
                bucket["Images"] += 1

            if status in {"parsed", "cleaned", "chunked", "indexed", "success", "completed"}:
                bucket["Parsed"] += 1
            if status in {"failed", "error"}:
                failed_files += 1
            if status == "indexed":
                bucket["Indexed"] += 1
            if quality in {"review_required", "needs_review", "low"} or str(
                row.get("OCR_required") or row.get("ocr_required") or ""
            ).lower() in {"true", "1", "yes"}:
                bucket["OCR review"] += 1
                needs_review += 1
    else:
        # Derive PDF / Image counts from raw folders when inventory.csv doesn't exist yet
        if RAW_DIR.exists():
            for ind_dir in sorted(d for d in RAW_DIR.iterdir() if d.is_dir()):
                for f in ind_dir.rglob("*"):
                    if not f.is_file():
                        continue
                    ext = f.suffix.lower()
                    if ext in PDF_EXTENSIONS:
                        ensure(ind_dir.name)["PDFs"] += 1
                    elif ext in IMAGE_EXTENSIONS:
                        ensure(ind_dir.name)["Images"] += 1
        if IMAGES_RAW_DIR.exists():
            for ind_dir in sorted(d for d in IMAGES_RAW_DIR.iterdir() if d.is_dir()):
                for f in ind_dir.rglob("*"):
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                        ensure(ind_dir.name)["Images"] += 1

        # Count parsed unique documents directly from processed chunk JSONs
        docs_by_ind: dict[str, set[str]] = {}
        ocr_by_ind: dict[str, set[str]] = {}
        for c in chunks:
            ensure(c.industry)
            docs_by_ind.setdefault(c.industry, set()).add(c.document_id)
            if c.ocr_uncertain:
                ocr_by_ind.setdefault(c.industry, set()).add(c.document_id)
        for ind, doc_ids in docs_by_ind.items():
            ensure(ind)["Parsed"] = max(ensure(ind)["Parsed"], len(doc_ids))
            if ensure(ind)["PDFs"] == 0 and ensure(ind)["Images"] == 0:
                ensure(ind)["PDFs"] = len(doc_ids)
        for ind, doc_ids in ocr_by_ind.items():
            ensure(ind)["OCR review"] = max(ensure(ind)["OCR review"], len(doc_ids))
            needs_review += len(doc_ids)

    # Check whether real vector / BM25 index artifacts exist
    has_chroma = CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())
    has_bm25 = BM25_DIR.exists() and any(BM25_DIR.iterdir())
    if has_chroma or has_bm25:
        docs_by_ind = {}
        for c in chunks:
            docs_by_ind.setdefault(c.industry, set()).add(c.document_id)
        for ind, doc_ids in docs_by_ind.items():
            if ensure(ind)["Indexed"] == 0:
                ensure(ind)["Indexed"] = len(doc_ids)

    # Include OCR review CSV count if present
    if ocr_rows:
        needs_review = max(needs_review, len(ocr_rows))
        for r in ocr_rows:
            ind = r.get("industry")
            if ind:
                ensure(ind)

    # Corpus version & last indexed date
    corpus_version = str(manifest.get("corpus_version") or "Not indexed yet")
    last_indexed = str(manifest.get("build_date") or manifest.get("last_indexed") or "")
    if not last_indexed:
        if has_chroma or has_bm25:
            target = CHROMA_DIR if has_chroma else BM25_DIR
            last_indexed = datetime.fromtimestamp(target.stat().st_mtime).strftime("%Y-%m-%d")
        else:
            last_indexed = "—"

    rows = [
        {"Industry": ind, **counts}
        for ind, counts in sorted(per_ind.items())
    ]

    return {
        "rows": rows,
        "corpus_version": corpus_version,
        "last_indexed": last_indexed,
        "failed_files": failed_files,
        "needs_review": needs_review,
        "total_chunks": len(chunks),
        "total_documents": len({c.document_id for c in chunks}),
        "has_inventory_csv": INVENTORY_CSV_PATH.exists(),
        "has_vector_index": has_chroma,
        "has_bm25_index": has_bm25,
    }


def save_uploaded_files(uploaded_files: list[Any], industry: str) -> list[Path]:
    """Save uploaded PDFs or images into data/raw/<industry>/ (never overwrites)."""
    saved: list[Path] = []
    safe_ind = "".join(ch for ch in industry.strip() if ch.isalnum() or ch in ("_", "-", " ")).strip() or "Unspecified"
    target_dir = RAW_DIR / safe_ind
    target_dir.mkdir(parents=True, exist_ok=True)

    for uf in uploaded_files:
        original_name = Path(uf.name).name
        dest = target_dir / original_name
        if dest.exists():
            stem = dest.stem
            suffix = dest.suffix
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = target_dir / f"{stem}_{stamp}{suffix}"
        dest.write_bytes(uf.getbuffer())
        saved.append(dest)
    return saved
