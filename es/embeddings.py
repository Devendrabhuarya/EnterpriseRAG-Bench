import re, zlib
import numpy as np
from .text import tokenize


class HashEmbedder:
    """Offline hashing-trick embedder (unigrams + bigrams). Lexical-ish; used for tests."""
    dim = 768

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            toks = tokenize(t)
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                out[i, zlib.crc32(f.encode()) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)

    def embed_query(self, texts):
        return self.embed(texts)


class STEmbedder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name)

    def embed(self, texts):
        return self.m.encode(texts, normalize_embeddings=True, batch_size=64).astype("float32")

    def embed_query(self, texts):
        return self.embed(texts)


class GeminiEmbedder:
    """Free-tier Gemini embeddings (needs GEMINI_API_KEY)."""
    def __init__(self, model="gemini-embedding-001"):
        import os
        from google import genai
        self.model = model
        self.client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    def _embed(self, texts, task):
        import time
        from google.genai import types
        out = []
        for i in range(0, len(texts), 50):          # stay under per-request limits
            r = self.client.models.embed_content(
                model=self.model, contents=texts[i:i + 50],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=768))
            out += [e.values for e in r.embeddings]
            time.sleep(0.5)                          # be gentle with free-tier rate limits
        a = np.array(out, dtype="float32")
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)

    def embed(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, texts):
        return self._embed(texts, "RETRIEVAL_QUERY")


def get_embedder(spec):
    if spec == "gemini":
        return GeminiEmbedder()
    if spec.startswith("st:"):
        return STEmbedder(spec[3:])
    return HashEmbedder()
