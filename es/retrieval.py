"""keyword | semantic | hybrid (Reciprocal Rank Fusion) + optional cross-encoder rerank."""
from .config import RERANKER


def rrf(rank_lists, k=60):
    scores = {}
    for lst in rank_lists:
        for r, cid in enumerate(lst):
            scores[cid] = scores.get(cid, 0) + 1.0 / (k + r + 1)
    return sorted(scores, key=lambda c: -scores[c])


class Retriever:
    def __init__(self, store, reranker=RERANKER):
        self.store = store
        self.ce = None
        if reranker and reranker != "none":
            from sentence_transformers import CrossEncoder
            self.ce = CrossEncoder(reranker)

    def search(self, q, mode="hybrid", k=5, source_type=None, pool=25):
        where = {"source_type": source_type} if source_type else None
        sem = self.store.semantic(q, pool, where) if mode in ("semantic", "hybrid") else []
        kw = self.store.keyword(q, pool, source_type) if mode in ("keyword", "hybrid") else []
        ids = rrf([l for l in (sem, kw) if l])
        chunks = self.store.get(ids[:pool])
        if self.ce and chunks:
            sc = self.ce.predict([(q, c["raw"]) for c in chunks])
            chunks = [c for _, c in sorted(zip(sc, chunks), key=lambda x: -x[0])]
        return chunks[:k]
