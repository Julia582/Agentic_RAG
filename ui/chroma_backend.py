"""Local Chroma access and semantic search over persisted project chunks."""
from __future__ import annotations

import logging
import os
import time
from functools import lru_cache
from pathlib import Path
from threading import RLock

from ui.data_loader import _normalize_chunk
from ui.rag_adapter import _filter_chunks, ask_rag_backend

ROOT = Path(__file__).resolve().parent.parent
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_RESOURCE_LOCK = RLock()


@lru_cache(maxsize=4)
def _client_for_path(path: str):
    import chromadb
    return chromadb.PersistentClient(path=path)


@lru_cache(maxsize=4)
def _get_collection(path: str, name: str):
    return _client_for_path(path).get_collection(name=name, embedding_function=None)


def get_collection():
    path = Path(os.environ.get("CHROMA_PATH", str(ROOT / "data/processed/chroma_db")))
    if not path.is_absolute():
        path = ROOT / path
    if not (path / "chroma.sqlite3").is_file():
        raise RuntimeError(f"Chroma database not found at {path}")
    with _RESOURCE_LOCK:
        return _get_collection(str(path.resolve()), os.environ.get("CHROMA_COLLECTION", "enterprise_rag_bge"))


@lru_cache(maxsize=2)
def _model(local_only: bool):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
                               local_files_only=local_only)


def search_semantic(question, filters, *, local_only=False, top_k=5):
    collection = get_collection()
    total = collection.count()
    if not total:
        return []
    with _RESOURCE_LOCK:
        model = _model(local_only)
    vector = model.encode([QUERY_PREFIX + question], normalize_embeddings=True).tolist()
    industry = filters.get("industry", "All industries")
    clauses = []
    if industry != "All industries":
        clauses.append({"industry": industry})
    if filters.get("document_id"):
        clauses.append({"document_id": filters["document_id"]})
    where = ({"$and": clauses} if len(clauses) > 1 else clauses[0] if clauses else None)
    limit = min(max(top_k * 2, 10), total)
    while limit:
        result = collection.query(query_embeddings=vector, n_results=limit,
                                  include=["documents", "metadatas", "distances"],
                                  **({"where": where} if where else {}))
        ranked = []
        for cid, doc, meta, distance in zip(result["ids"][0], result["documents"][0],
                                            result["metadatas"][0], result["distances"][0]):
            raw = dict(meta or {}, chunk_id=cid, chunk_text=doc or "")
            record = _normalize_chunk(raw, Path("chroma"), "Unspecified")
            if record and _filter_chunks([record], filters):
                ranked.append((record, 1.0 - float(distance)))
        if len(ranked) >= top_k or limit >= total:
            return ranked[:top_k]
        limit = min(total, limit * 2)
    return []


def format_results(question, filters, ranked, route):
    response = ask_rag_backend(question, filters, [], ranked_results=ranked)
    response.update(backend_mode="adaptive_retrieval", retrieval_route=route)
    return response


def ask_chroma(question, filters, *, local_only=False):
    """Compatibility entry point for direct semantic retrieval."""
    start = time.perf_counter()
    try:
        ranked = search_semantic(question, filters, local_only=local_only)
        result = format_results(question, filters, ranked, "Semantic")
        result["latency_ms"] = int((time.perf_counter() - start) * 1000)
        return result
    except Exception as exc:
        logging.getLogger(__name__).exception("Chroma retrieval failed")
        raise RuntimeError("Chroma retrieval failed. Check the database and embedding model.") from exc
