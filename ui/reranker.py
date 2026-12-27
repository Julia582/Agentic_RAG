"""Local cross-encoder reranking of retrieved passages."""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock

ROOT = Path(__file__).resolve().parent.parent
_LOCK = RLock()


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    path = Path(os.environ.get("RERANKER_PATH", str(ROOT / "models/ms-marco-MiniLM-L-6-v2")))
    if not path.is_dir():
        raise RuntimeError("Local reranker model folder is missing.")
    return CrossEncoder(str(path), device="cpu", max_length=384, local_files_only=True)


def rerank(question, ranked, top_k=5):
    if not ranked:
        return []
    with _LOCK:
        model = _model()
        scores = model.predict([(question, r.chunk_text) for r, _ in ranked],
                               batch_size=16, show_progress_bar=False)
    order = sorted(range(len(ranked)), key=lambda i: (-float(scores[i]), ranked[i][0].chunk_id))
    return [(ranked[i][0], float(scores[i])) for i in order[:top_k]]

