"""Optional human-reviewed document names and aliases."""
from __future__ import annotations
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "data/processed/document_catalog.csv"


def read_catalog():
    if not CATALOG.is_file():
        return {}
    with CATALOG.open(encoding="utf-8-sig", newline="") as f:
        return {r["document_id"]: r for r in csv.DictReader(f) if r.get("document_id")}


def document_label(document_id, filename, catalog):
    row = catalog.get(document_id, {})
    company = (row.get("company_name") or "").strip()
    return f"{company} · {filename}" if company else filename


def match_document(question, catalog):
    """Restrict only on one explicitly reviewed company/alias match."""
    matches = set()
    for doc_id, row in catalog.items():
        if (row.get("reviewed") or "").strip().lower() != "yes":
            continue
        names = [row.get("company_name", ""), *(row.get("aliases") or "").split("|")]
        for name in names:
            name = name.strip()
            if len(name) >= 3 and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", question, re.I):
                matches.add(doc_id)
    return next(iter(matches)) if len(matches) == 1 else None
