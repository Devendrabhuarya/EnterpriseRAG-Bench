from . import config
from .chunking import chunk_doc
from .embeddings import get_embedder
from .store import Store
from .retrieval import Retriever
from .generate import answer


def ingest(docs, reset=True):
    store = Store(get_embedder(config.EMBEDDER))
    if reset:
        store.reset()
    chunks = [c for d in docs for c in chunk_doc(d)]
    store.add(chunks)
    return len(docs), len(chunks)


def ask(q, mode="hybrid", k=5, source_type=None):
    store = Store(get_embedder(config.EMBEDDER))
    chunks = Retriever(store).search(q, mode, k, source_type)
    return answer(q, chunks)
