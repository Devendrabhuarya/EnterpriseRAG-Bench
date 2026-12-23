"""Answer generation with enforced citations.

Context engineering: sources are numbered [1]..[n]; the model must cite every claim
with [n] and refuse when the sources don't contain the answer. Output is then
validated: invalid citation numbers are stripped and only cited sources are returned.
"""
import os, re
from .config import LLM_MODEL, GEMINI_MODEL

SYSTEM = """You are an enterprise search assistant. Answer ONLY from the numbered sources.
Rules:
- Cite every factual claim with bracketed source numbers, e.g. [1] or [2][3].
- Never cite a number that is not in the sources.
- If the sources do not contain the answer, reply exactly: I couldn't find this in the available documents.
- Be concise."""

NOT_FOUND = "I couldn't find this in the available documents."


def build_prompt(q, chunks):
    ctx = "\n\n".join(
        f"[{i}] ({c['source_type']} | {c['title']} | id={c['doc_id']})\n{c['raw']}"
        for i, c in enumerate(chunks, 1))
    return f"Sources:\n{ctx}\n\nQuestion: {q}"


def _extractive(q, chunks):
    """No-LLM fallback: best-matching sentence per top chunk, with citations."""
    qt = set(re.findall(r"\w+", q.lower()))
    best = []
    for i, c in enumerate(chunks, 1):
        for s in re.split(r"(?<=[.!?])\s+|\n+|\s-\s\[.\]\s", c["raw"]):
            s = s.strip()[:300]
            if len(s) < 15:
                continue
            ov = len(qt & set(re.findall(r"\w+", s.lower())))
            best.append((ov, i, s.strip()))
    best.sort(key=lambda x: -x[0])
    top = [b for b in best[:2] if b[0] > 1 and b[0] >= 0.8 * best[0][0]]
    if not top:
        return NOT_FOUND
    return "(extractive mode, no LLM key set) " + " ".join(f"{s} [{i}]" for _, i, s in top)


def _llm(q, chunks):
    import anthropic
    r = anthropic.Anthropic().messages.create(
        model=LLM_MODEL, max_tokens=500, system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(q, chunks)}])
    return "".join(b.text for b in r.content if b.type == "text")


def _gemini(q, chunks):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    import time
    last = None
    for attempt in range(5):
        try:
            r = client.models.generate_content(
                model=GEMINI_MODEL, contents=build_prompt(q, chunks),
                config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.1,
                                                   max_output_tokens=800))
            return r.text or NOT_FOUND
        except Exception as e:
            last = e
            code = getattr(e, "code", None)
            if code not in (429, 500, 503):      # bad key / wrong model / bad request: don't retry
                raise RuntimeError(f"Gemini error (model={GEMINI_MODEL}): {e}") from e
            time.sleep(5 * 2 ** attempt)         # rate limit / overload: back off and retry
    raise RuntimeError(f"Gemini still failing after retries (model={GEMINI_MODEL}): {last}")


def answer(q, chunks):
    if not chunks:
        return {"answer": NOT_FOUND, "citations": []}
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        text = _gemini(q, chunks)
    elif os.environ.get("ANTHROPIC_API_KEY"):
        text = _llm(q, chunks)
    else:
        text = _extractive(q, chunks)
    used = []
    def fix(m):
        n = int(m.group(1))
        if 1 <= n <= len(chunks):
            if n not in used:
                used.append(n)
            return m.group(0)
        return ""
    text = re.sub(r"\[(\d+)\]", fix, text).strip()
    cites = [{"ref": n, "doc_id": chunks[n - 1]["doc_id"],
              "source_type": chunks[n - 1]["source_type"],
              "title": chunks[n - 1]["title"],
              "snippet": chunks[n - 1]["raw"][:200]} for n in sorted(used)]
    return {"answer": text, "citations": cites}
