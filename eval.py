"""Recall@k per retrieval mode on the synthetic QA set (swap in real QA pairs for the benchmark)."""
from es import config
from es.data import synthetic
from es.pipeline import ingest
from es.store import Store
from es.embeddings import get_embedder
from es.retrieval import Retriever

docs, qa = synthetic()
ingest(docs)
r = Retriever(Store(get_embedder(config.EMBEDDER)))
for mode in ("keyword", "semantic", "hybrid"):
    hit = sum(any(c["doc_id"] == x["gold"] for c in r.search(x["q"], mode, 3)) for x in qa)
    print(f"{mode:9s} recall@3 = {hit}/{len(qa)}")
