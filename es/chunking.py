from .config import CHUNK_WORDS, CHUNK_OVERLAP


def chunk_doc(doc, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Word-window chunking with overlap. Short docs (Slack, small emails) stay whole.
    Each chunk is prefixed with source + title so the embedding keeps context."""
    words = doc["text"].split()
    header = f"[{doc['source_type']}] {doc['title']}\n"
    pieces = [words] if len(words) <= size else [
        words[i:i + size] for i in range(0, len(words), size - overlap)
        if words[i:i + size]]
    out = []
    for n, p in enumerate(pieces):
        out.append({
            "chunk_id": f"{doc['id']}::{n}",
            "doc_id": doc["id"],
            "source_type": doc["source_type"],
            "title": doc["title"],
            "text": header + " ".join(p),
            "raw": " ".join(p),
        })
    return out
