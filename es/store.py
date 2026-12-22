"""Vector DB (ChromaDB, persistent) + keyword index (BM25) over the same chunks."""
import json, os, re
import chromadb
from rank_bm25 import BM25Okapi
from .config import INDEX_DIR


def tok(s):
    return re.findall(r"\w+", s.lower())


class Store:
    def __init__(self, embedder, path=INDEX_DIR):
        self.path, self.emb = path, embedder
        os.makedirs(path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=os.path.join(path, "chroma"))
        self.col = self.client.get_or_create_collection("chunks", metadata={"hnsw:space": "cosine"})
        self.chunks, self.bm25 = [], None
        self._load_chunks()

    def _chunks_file(self):
        return os.path.join(self.path, "chunks.jsonl")

    def _load_chunks(self):
        if os.path.exists(self._chunks_file()):
            with open(self._chunks_file(), encoding="utf-8") as f:
                self.chunks = [json.loads(l) for l in f]
            self.bm25 = BM25Okapi([tok(c["text"]) for c in self.chunks])

    def reset(self):
        self.client.delete_collection("chunks")
        self.col = self.client.get_or_create_collection("chunks", metadata={"hnsw:space": "cosine"})
        self.chunks, self.bm25 = [], None

    def add(self, chunks, batch=256):
        for i in range(0, len(chunks), batch):
            b = chunks[i:i + batch]
            self.col.add(
                ids=[c["chunk_id"] for c in b],
                embeddings=self.emb.embed([c["text"] for c in b]).tolist(),
                documents=[c["raw"] for c in b],
                metadatas=[{"doc_id": c["doc_id"], "source_type": c["source_type"],
                            "title": c["title"]} for c in b])
        self.chunks += chunks
        with open(self._chunks_file(), "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c) + "\n")
        self.bm25 = BM25Okapi([tok(c["text"]) for c in self.chunks])

    def semantic(self, q, k, where=None):
        r = self.col.query(query_embeddings=self.emb.embed_query([q]).tolist(), n_results=k,
                           where=where)
        return r["ids"][0]

    def keyword(self, q, k, source_type=None):
        scores = self.bm25.get_scores(tok(q))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        ids = [self.chunks[i]["chunk_id"] for i in order
               if scores[i] > 0 and (not source_type or self.chunks[i]["source_type"] == source_type)]
        return ids[:k]

    def get(self, ids):
        by_id = {c["chunk_id"]: c for c in self.chunks}
        return [by_id[i] for i in ids if i in by_id]
