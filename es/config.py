import os

DATA_DIR = os.environ.get("ES_DATA_DIR", "data")
INDEX_DIR = os.environ.get("ES_INDEX_DIR", "index")
# "hash" works offline; "st:all-MiniLM-L6-v2" gives real semantic embeddings
EMBEDDER = os.environ.get("ES_EMBEDDER", "hash")
# "none" or a cross-encoder name e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER = os.environ.get("ES_RERANKER", "none")
LLM_MODEL = os.environ.get("ES_LLM_MODEL", "claude-sonnet-4-6")
CHUNK_WORDS = int(os.environ.get("ES_CHUNK_WORDS", 180))
CHUNK_OVERLAP = int(os.environ.get("ES_CHUNK_OVERLAP", 30))
GEMINI_MODEL = os.environ.get("ES_GEMINI_MODEL", "gemini-3.5-flash-lite")
