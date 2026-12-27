"""Evidence-aware retrieval policy. Thresholds are provisional."""
from __future__ import annotations
import os
from ui.adaptive_search import search_bm25, fuse
from ui.chroma_backend import search_semantic, format_results
from ui.rag_adapter import _tokenize
from ui.reranker import rerank


def lexical_coverage(question, ranked):
    terms = set(_tokenize(question))
    if not terms or not ranked:
        return 0.0
    return max(len(terms & set(_tokenize(r.chunk_text))) / len(terms)
               for r, _ in ranked[:3])


def execute_evidence_plan(question, filters, plan, *, local_only=False, cancel=None, progress=None):
    def check():
        if cancel and cancel.is_set():
            raise RuntimeError("Request stopped.")

    def report(text):
        if progress:
            progress(text)

    check()
    reasons = list(plan["reasons"])
    fact = "fact lookup" in reasons
    if fact:
        report("Searching exact terms with BM25")
        lex = search_bm25(question, filters, top_k=20)
        coverage = lexical_coverage(question, lex)
        if lex and coverage >= 0.45:
            candidates, route = lex, "BM25"
        else:
            check()
            report("Low keyword coverage · adding semantic search")
            sem = search_semantic(question, filters, local_only=local_only, top_k=20)
            candidates, route = fuse([lex, sem], top_k=20), "BM25 + Semantic"
            reasons.append("low lexical coverage")
    else:
        report("Searching semantic and keyword indexes")
        lists = []
        for query in plan["queries"]:
            check()
            lists.append(search_bm25(query, filters, top_k=20))
            check()
            lists.append(search_semantic(query, filters, local_only=local_only, top_k=20))
        candidates, route = fuse(lists, top_k=20), "Hybrid"
        coverage = lexical_coverage(question, candidates)
    check()
    if candidates and os.environ.get("RAG_RERANK", "1") != "0":
        report("Reranking retrieved passages")
        candidates = rerank(question, candidates, top_k=5)
        route += " + Rerank"
    else:
        candidates = candidates[:5]
    check()
    result = format_results(question, filters, candidates, route)
    result.update(retrieval_method=route, complexity_score=plan["score"],
                  routing_reasons=tuple(reasons), retrieval_queries=plan["queries"],
                  lexical_coverage=round(coverage, 3))
    return result


def retrieve_with_policy(question, filters, plan, *, local_only=False, cancel=None, progress=None):
    policy = filters.get("retrieval_policy", "BM25 + rerank")
    if policy == "Evidence-aware (experimental)":
        return execute_evidence_plan(question, filters, plan, local_only=local_only,
                                     cancel=cancel, progress=progress)
    if cancel and cancel.is_set():
        raise RuntimeError("Request stopped.")
    if progress:
        progress("Searching BM25")
    ranked = search_bm25(question, filters, top_k=20)
    route = "BM25"
    if not ranked:
        if progress:
            progress("No BM25 matches · searching semantically")
        ranked = search_semantic(question, filters, local_only=local_only, top_k=20)
        route = "Semantic fallback"
    coverage = lexical_coverage(question, ranked)
    if cancel and cancel.is_set():
        raise RuntimeError("Request stopped.")
    if policy == "BM25 + rerank":
        if progress:
            progress("Reranking retrieved passages")
        ranked = rerank(question, ranked, top_k=5)
        route += " + Rerank"
    else:
        ranked = ranked[:5]
    if cancel and cancel.is_set():
        raise RuntimeError("Request stopped.")
    result = format_results(question, filters, ranked, route)
    result.update(retrieval_method=route, complexity_score=plan["score"],
                  routing_reasons=plan["reasons"], retrieval_queries=plan["queries"],
                  lexical_coverage=round(coverage, 3))
    return result
