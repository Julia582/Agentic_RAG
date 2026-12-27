"""Explainable question routing. Weights are provisional and should be evaluated."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalPlan:
    complexity: str
    score: float
    method: str
    reasons: tuple[str, ...]
    queries: tuple[str, ...]


TASKS = (
    (3.5, "reasoning", r"\b(?:implications?|consequences?|significance|risks?|impact|impacts|strategy|strategies|manage|manages|management)\b"),
    (3.0, "calculation", r"\b(?:calculate|compute|percentage change|growth rate|difference in percentage)\b"),
    (2.5, "comparison", r"\b(?:compare|contrast|versus|vs|differences?|relative to|between)\b"),
    (1.5, "summary", r"\b(?:summari[sz]e|summary|key components|key steps|overview|explain)\b"),
)
IDENTIFIER = re.compile(r'["“][^"”]{2,80}["”]|\b[A-Z]{2,}[ -]?\d{2,}[A-Z0-9-]*\b|\b[A-Z0-9]+-\d+[A-Z0-9-]*\b')
MULTITASK = re.compile(r"\b(?:and|then)\s+(?:also\s+)?(?:explain|compare|calculate|summari[sz]e|describe|justify|evaluate)\b", re.I)


def plan_question(question: str) -> RetrievalPlan:
    q = question.strip()
    hits = [(weight, label) for weight, label, pattern in TASKS
            if re.search(pattern, q, re.I)]
    score, primary = max(hits, default=(0.0, "fact lookup"))
    reasons = [primary]
    if MULTITASK.search(q):
        score += 1.5
        reasons.append("multiple tasks")
    complexity = "Easy" if score < 1.5 else "Medium" if score < 3.5 else "Hard"
    exact = bool(IDENTIFIER.search(q))
    if complexity == "Easy" and exact:
        method = "BM25"
        reasons.append("exact identifier or quoted phrase")
    elif complexity == "Easy":
        method = "Semantic"
    else:
        method = "Hybrid"
    queries = [q]
    if complexity == "Hard":
        # Split only explicit separate tasks. Preserve the original question for context.
        parts = re.split(r"\s*(?:;|\band then\b|\band (?=explain\b|calculate\b|compare\b|summari[sz]e\b))\s*", q, flags=re.I)
        if len(parts) > 1:
            queries.extend(p.strip(" ?.") for p in parts[:2] if len(p.split()) >= 3)
    queries = list(dict.fromkeys(queries))[:3]
    return RetrievalPlan(complexity, score, method, tuple(reasons), tuple(queries))
