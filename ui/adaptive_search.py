"""BM25, semantic and reciprocal-rank-fusion retrieval over the same chunk IDs."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import RLock

from ui.chroma_backend import get_collection, search_semantic, format_results
from ui.data_loader import _normalize_chunk
from ui.rag_adapter import _filter_chunks, _tokenize

_INDEX_LOCK = RLock()


@lru_cache(maxsize=2)
def _bm25_index(collection_id, count):
    from rank_bm25 import BM25Okapi

    collection = get_collection()
    records, corpus = [], []
    for offset in range(0, count, 500):
        batch = collection.get(limit=500, offset=offset, include=["documents", "metadatas"])
        for cid, doc, meta in zip(batch["ids"], batch["documents"], batch["metadatas"]):
            raw = dict(meta or {}, chunk_id=cid, chunk_text=doc or "")
            record = _normalize_chunk(raw, Path("chroma"), "Unspecified")
            if not record:
                continue
            tokens = _tokenize(record.chunk_text)
            if tokens:
                records.append(record)
                corpus.append(tokens)
    return (BM25Okapi(corpus) if corpus else None), records


def search_bm25(question, filters, top_k=20):
    import numpy as np

    collection = get_collection()
    with _INDEX_LOCK:
        index, records = _bm25_index(str(collection.id), collection.count())
    tokens = _tokenize(question)
    if index is None or not tokens:
        return []
    scores = index.get_scores(tokens)
    positions = [i for i, record in enumerate(records)
                 if scores[i] > 0 and _filter_chunks([record], filters)]
    positions.sort(key=lambda i: (-float(scores[i]), records[i].chunk_id))
    return [(records[i], float(scores[i])) for i in positions[:top_k]]


def fuse(ranked_lists, top_k=5, rank_constant=60):
    scores, records = {}, {}
    for ranked in ranked_lists:
        seen = set()
        for rank, (record, _) in enumerate(ranked, 1):
            cid = record.chunk_id
            if cid in seen:
                continue
            seen.add(cid)
            records[cid] = record
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rank_constant + rank)
    ids = sorted(scores, key=lambda cid: (-scores[cid], cid))[:top_k]
    return [(records[cid], scores[cid]) for cid in ids]


def execute_plan(question, filters, plan, *, local_only=False, cancel=None, progress=None):
    def check():
        if cancel and cancel.is_set():
            raise RuntimeError("Request stopped.")

    def report(label):
        if progress:
            progress(label)

    check()
    method = plan["method"]
    if method == "Semantic":
        report("Running semantic search")
        ranked = search_semantic(question, filters, local_only=local_only, top_k=5)
    elif method == "BM25":
        report("Running BM25 search")
        ranked = search_bm25(question, filters, top_k=5)
        if not ranked:
            report("No keyword matches · trying semantic search")
            ranked = search_semantic(question, filters, local_only=local_only, top_k=5)
            method = "BM25 → Semantic fallback"
    else:
        lists = []
        for i, query in enumerate(plan["queries"], 1):
            check()
            report(f"Hybrid search · query {i} of {len(plan['queries'])}")
            lists.append(search_semantic(query, filters, local_only=local_only, top_k=20))
            check()
            lists.append(search_bm25(query, filters, top_k=20))
        check()
        report("Combining search rankings")
        ranked = fuse(lists, top_k=5)
    check()
    result = format_results(question, filters, ranked, method)
    result.update(retrieval_method=method, complexity_score=plan["score"],
                  routing_reasons=plan["reasons"], retrieval_queries=plan["queries"])
    return result
