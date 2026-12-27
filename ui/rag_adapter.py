"""Pluggable RAG adapter matching the blueprint's Section 11a / 13 / 14 contracts.

By default, runs a lightweight local lexical (BM25-inspired) retrieval fallback
over the workspace's cleaned chunk JSON files so the UI works immediately.
Replace or wrap `run_custom_backend` to connect your ChromaDB + BM25 + LangGraph
+ Ollama pipeline.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Callable

from ui.data_loader import ChunkRecord

TOKEN_RE = re.compile(r"[a-zA-Z0-9$%._-]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "with", "between", "about", "there", "their", "has", "have", "had",
}

CustomRAGHandler = Callable[[str, dict[str, Any]], dict[str, Any]]


def _tokenize(text: str) -> list[str]:
    return [
        t for t in (m.group(0).lower().strip("._-") for m in TOKEN_RE.finditer(text))
        if len(t) > 1 and t not in STOPWORDS
    ]


def _classify_complexity(question: str) -> str:
    q = question.lower()
    words = q.split()
    multi_signals = ("compare", "difference", "versus", "vs", "across", "summarize", "explain why", "reconcil", "impact", "both", "all ")
    if len(words) >= 18 or any(sig in q for sig in multi_signals):
        return "Complex"
    if len(words) >= 9:
        return "Medium"
    return "Simple"


def _filter_chunks(chunks: list[ChunkRecord], filters: dict[str, Any]) -> list[ChunkRecord]:
    selected_industry = filters.get("industry", "All industries")
    doc_types = set(filters.get("doc_types") or ["PDF", "Images"])
    date_version = filters.get("date_version", "Current documents")

    filtered: list[ChunkRecord] = []
    for c in chunks:
        if filters.get("document_id") and c.document_id != filters["document_id"]:
            continue
        if selected_industry != "All industries" and c.industry != selected_industry:
            continue
        if doc_types and c.doc_type not in doc_types:
            continue
        if date_version == "Current documents" and c.document_status == "superseded":
            continue
        if date_version not in ("Current documents", "All versions") and c.version != date_version:
            continue
        filtered.append(c)
    return filtered


def _bm25_rank(
    question: str,
    chunks: list[ChunkRecord],
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[ChunkRecord, float]]:
    q_tokens = _tokenize(question)
    if not q_tokens or not chunks:
        return []

    doc_tokens: list[list[str]] = []
    df: Counter[str] = Counter()
    for c in chunks:
        # Boost section titles slightly so heading matches surface cleanly
        tokens = _tokenize(f"{c.section_title} {c.section_title} {c.chunk_text}")
        doc_tokens.append(tokens)
        for tok in set(tokens):
            df[tok] += 1

    n_docs = len(chunks)
    avgdl = sum(len(t) for t in doc_tokens) / max(n_docs, 1)

    scored: list[tuple[ChunkRecord, float]] = []
    for chunk, tokens in zip(chunks, doc_tokens):
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for tok in q_tokens:
            freq = tf.get(tok, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            score += idf * (freq * (k1 + 1.0)) / denom
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def _extract_best_excerpt(question: str, chunk: ChunkRecord, max_chars: int = 380) -> str:
    q_set = set(_tokenize(question))
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", chunk.chunk_text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return chunk.chunk_text[:max_chars]

    def sent_score(s: str) -> tuple[int, int]:
        toks = set(_tokenize(s))
        overlap = len(q_set & toks)
        has_num = 1 if re.search(r"\d", s) else 0
        return (overlap, has_num)

    best_idx = max(range(len(sentences)), key=lambda i: sent_score(sentences[i]))
    excerpt = sentences[best_idx]
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 1].rstrip() + "…"
    return excerpt


def _detect_difficult_cases(
    question: str,
    ranked: list[tuple[ChunkRecord, float]],
    selected_industry: str,
) -> list[dict[str, str]]:
    """Evaluate Section 14 difficult-case conditions."""
    cases: list[dict[str, str]] = []
    if not ranked:
        cases.append({
            "type": "no_evidence",
            "message": (
                "I could not find sufficient evidence in the selected industry documents. "
                "Try a broader search, clear your filters, or choose another industry."
            ),
        })
        return cases

    top_chunks = [c for c, _ in ranked]
    industries_hit = sorted({c.industry for c in top_chunks})
    if selected_industry == "All industries" and len(industries_hit) > 1:
        cases.append({
            "type": "multi_industry",
            "message": f"Multiple industries matched this query ({', '.join(industries_hit)}). Citations are labeled by industry.",
        })

    if any(c.ocr_uncertain for c in top_chunks):
        cases.append({
            "type": "ocr_uncertain",
            "message": "One or more cited sources are flagged for OCR review. Verify numbers, dates, and identifiers against the original PDF/image.",
        })

    if any(c.document_status == "superseded" for c in top_chunks):
        cases.append({
            "type": "outdated_policy",
            "message": "A cited source is marked superseded. Prefer the current approved version where available.",
        })

    # Detect potential version conflicts within the same filename/section
    versions_by_doc: dict[str, set[str]] = {}
    for c in top_chunks:
        if c.version and c.version != "unknown":
            versions_by_doc.setdefault(c.filename, set()).add(c.version)
    if any(len(vs) > 1 for vs in versions_by_doc.values()):
        cases.append({
            "type": "conflict",
            "message": "Multiple document versions appear in the retrieved evidence. Review both versions and their dates carefully.",
        })

    return cases


def ask_rag_backend(
    question: str,
    filters: dict[str, Any],
    chunks: list[ChunkRecord],
    custom_handler: CustomRAGHandler | None = None,
    ranked_results: list[tuple[ChunkRecord, float]] | None = None,
) -> dict[str, Any]:
    """Run a query and return a Section 11a + Section 13 structured response.

    Pass `custom_handler` to integrate your real ChromaDB / BM25 / LangGraph /
    Ollama backend without changing any UI code.
    """
    if custom_handler is not None:
        return custom_handler(question, filters)

    start = time.perf_counter()
    selected_industry = filters.get("industry", "All industries")
    complexity = _classify_complexity(question)

    # Adaptive routing metadata (mirrors blueprint Section 2 & 13)
    if complexity == "Complex":
        route = "Hybrid + Lexical Preview (Agentic target)"
        model_tier = "Medium (local preview)"
        top_k = 5
        agent_iterations = 1
    elif complexity == "Medium":
        route = "Hybrid / BM25 Preview"
        model_tier = "Small (local preview)"
        top_k = 4
        agent_iterations = 1
    else:
        route = "Direct BM25 Preview"
        model_tier = "Small (local preview)"
        top_k = 3
        agent_iterations = 1

    filtered = _filter_chunks(chunks, filters)
    if ranked_results is not None:
        top_k = 5
    ranked = (_bm25_rank(question, filtered, top_k=top_k)
              if ranked_results is None else ranked_results[:top_k])
    difficult_cases = _detect_difficult_cases(question, ranked, selected_industry)

    citations: list[dict[str, Any]] = []
    answer_lines: list[str] = []

    if not ranked:
        evidence_status = "Insufficient"
        confidence_label = "low"
        answer = (
            "I could not find sufficient evidence in the selected industry documents. "
            "Try broadening your query or adjusting the Knowledge Filters."
        )
    else:
        evidence_status = "Supported" if len(ranked) >= 2 or ranked[0][1] >= 4.0 else "Partial"
        confidence_label = "high" if evidence_status == "Supported" else "medium"
        answer_lines.append(
            "Relevant passages found in the local chunk index *(connect your LLM backend in `ui/rag_adapter.py` to synthesize prose answers)*:"
        )
        for idx, (chunk, score) in enumerate(ranked, start=1):
            excerpt = _extract_best_excerpt(question, chunk).replace("$", r"\$")
            page_txt = f"Page {chunk.page_label}"
            answer_lines.append(f"- **[{idx}]** {excerpt} *({chunk.filename}, {page_txt})*")
            citations.append({
                "evidence_id": f"E{idx}",
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "industry": chunk.industry,
                "page": chunk.page_label,
                "page_start": chunk.page_start,
                "section": chunk.section_title or "Untitled section",
                "chunk_id": chunk.chunk_id,
                "version": chunk.version,
                "effective_date": chunk.effective_date,
                "document_status": chunk.document_status,
                "doc_type": chunk.doc_type,
                "ocr_uncertain": chunk.ocr_uncertain,
                "score": round(score, 3),
                "chunk_text": chunk.chunk_text,
            })
        answer = "\n".join(answer_lines)

    latency_ms = int((time.perf_counter() - start) * 1000)
    unique_docs = len({c["document_id"] for c in citations})
    unique_pages = len({(c["document_id"], c["page"]) for c in citations})
    input_tokens = max(1, (len(question) + sum(len(c["chunk_text"]) for c in citations)) // 4)
    output_tokens = max(1, len(answer) // 4)

    return {
        "question": question,
        "answer": answer,
        "citations": citations,
        "evidence_status": evidence_status,
        "confidence_label": confidence_label,
        "industry_scope": selected_industry,
        "complexity": complexity,
        "retrieval_route": route,
        "model_tier": model_tier,
        "sources_summary": f"{unique_docs} document(s), {unique_pages} page(s)",
        "retrieved_count": len(citations),
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost": 0.0,
        "agent_iterations": agent_iterations,
        "max_iterations": 3,
        "difficult_cases": difficult_cases,
        "backend_mode": "local_lexical_preview",
    }
