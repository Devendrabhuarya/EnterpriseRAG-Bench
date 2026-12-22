"""Load documents (Enterprise RAG Bench or any JSONL) or generate synthetic ones.

Normalized doc schema:
  {"id", "source_type": slack|email|jira|confluence, "title", "text", "meta": {...}}
"""
import json, os, random, glob, re, zipfile
from pathlib import Path

ID_KEYS = ("id", "doc_id", "_id", "uid")
TEXT_KEYS = ("text", "content", "body", "message")
TITLE_KEYS = ("title", "subject", "summary", "name")
TYPE_KEYS = ("source_type", "source", "type", "doc_type")


def _first(d, keys, default=""):
    for k in keys:
        if d.get(k):
            return d[k]
    return default


def normalize(raw, fallback_type="doc", idx=0):
    t = str(_first(raw, TYPE_KEYS, fallback_type)).lower()
    for known in ("slack", "email", "jira", "confluence"):
        if known in t:
            t = known
    meta = {k: v for k, v in raw.items()
            if isinstance(v, (str, int, float)) and k not in TEXT_KEYS}
    return {
        "id": str(_first(raw, ID_KEYS, f"{fallback_type}-{idx}")),
        "source_type": t,
        "title": str(_first(raw, TITLE_KEYS, "(untitled)")),
        "text": str(_first(raw, TEXT_KEYS, "")),
        "meta": meta,
    }


def load_jsonl_dir(path):
    """Reads every *.jsonl / *.json under `path`. File name hints the source type
    (e.g. slack.jsonl, emails.jsonl, jira.jsonl, confluence.jsonl)."""
    docs = []
    for f in sorted(glob.glob(os.path.join(path, "**", "*.json*"), recursive=True)):
        hint = os.path.basename(f).split(".")[0].lower()
        with open(f, encoding="utf-8") as fh:
            if f.endswith(".jsonl"):
                rows = [json.loads(l) for l in fh if l.strip()]
            else:
                rows = json.load(fh)
                rows = rows if isinstance(rows, list) else [rows]
        docs += [normalize(r, hint, i) for i, r in enumerate(rows)]
    return docs


def load_hf(name="onyx-dot-app/EnterpriseRAG-Bench", split="train"):
    """Optional: pull the dataset from HuggingFace (adjust `name` to the real repo)."""
    from datasets import load_dataset
    ds = load_dataset(name, split=split)
    return [normalize(dict(r), "doc", i) for i, r in enumerate(ds)]


# ---------- synthetic fallback so the whole pipeline runs offline ----------
_PEOPLE = ["Priya", "Marcus", "Aiko", "Diego", "Fatima", "Liam"]
_FACTS = [
    ("Project Orion", "launch date", "March 14", "confluence"),
    ("Project Orion", "owner", "Priya", "confluence"),
    ("VPN policy", "required client", "WireGuard v2", "confluence"),
    ("Q3 budget", "cloud spend cap", "$480,000", "email"),
    ("On-call rotation", "handoff day", "Monday 10am", "confluence"),
    ("Payments API", "rate limit", "600 requests per minute", "confluence"),
    ("Vendor Acme", "contract renewal", "November 30", "email"),
    ("Incident INC-204", "root cause", "expired TLS certificate on the gateway", "jira"),
    ("Data retention", "log retention period", "90 days", "confluence"),
    ("Security review", "approver", "Fatima", "jira"),
]


def synthetic(seed=7):
    rnd = random.Random(seed)
    docs, qa = [], []
    for i, (topic, attr, val, src) in enumerate(_FACTS):
        who = rnd.choice(_PEOPLE)
        body = f"{topic}: the {attr} is {val}. Confirmed by {who}. " + \
               " ".join(rnd.choice([
                   "Please see the linked runbook for details.",
                   "This was agreed in the weekly sync.",
                   "Open questions are tracked in the team backlog.",
                   "Any changes must go through change management."]) for _ in range(4))
        docs.append({"id": f"{src}-{i}", "source_type": src,
                     "title": f"{topic} - {attr}", "text": body,
                     "meta": {"author": who}})
        qa.append({"q": f"What is the {attr} for {topic}?", "gold": f"{src}-{i}", "answer": val})
    # distractor chatter
    for j in range(40):
        who = rnd.choice(_PEOPLE)
        docs.append({"id": f"slack-{j}", "source_type": "slack",
                     "title": f"#general msg {j}", "text":
                     f"{who}: " + rnd.choice([
                         "anyone up for lunch today?", "deploy finished, all green",
                         "reminder: timesheets due Friday", "can someone review my PR?",
                         "the build is slow again"]), "meta": {"author": who}})
    return docs, qa


# ---------- EnterpriseRAG-Bench export format ----------
# .txt files named dsid_<hex>_<semantic name>.txt ; first line = title ; top-level dir = source
# (slack, gmail, linear, google_drive, hubspot, fireflies, github, jira, confluence).
# Works on all_documents.zip, <source>_slice_N.zip files, or an extracted folder.
_DSID = re.compile(r"dsid_[0-9a-f]+")


def _doc_id(name):
    m = _DSID.search(os.path.basename(name))
    return m.group(0) if m else Path(name).stem


def _norm_src(x):
    return re.sub(r"[\s-]+", "_", x.strip().lower())


def _bench_entries(path):
    p, seen = Path(path), set()
    zips = [p] if p.is_file() else sorted(p.rglob("*.zip"))
    for z in zips:
        zf = zipfile.ZipFile(z)
        zsrc = _norm_src(re.sub(r"_slice.*$", "", z.stem))
        for n in zf.namelist():
            if not n.endswith(".txt"):
                continue
            did = _doc_id(n)
            if did in seen:
                continue
            seen.add(did)
            parts = n.split("/")
            src = _norm_src(parts[0]) if len(parts) > 1 else zsrc
            yield did, src, (lambda zf=zf, n=n: zf.read(n).decode("utf-8", "ignore"))
    if p.is_dir():
        for f in sorted(p.rglob("*.txt")):
            did = _doc_id(f.name)
            if did in seen:
                continue
            seen.add(did)
            rel = f.relative_to(p).parts
            src = _norm_src(rel[0]) if len(rel) > 1 else "unknown"
            yield did, src, (lambda f=f: f.read_text(encoding="utf-8", errors="ignore"))


def load_bench(path, sources=None, keep_ids=None, distractors=None, seed=7):
    """keep_ids: doc ids that must be included (e.g. gold docs of the questions).
    distractors: how many other random docs to add (None = all). Use this to build a
    small but realistic subset of the 500k-doc corpus."""
    entries = [e for e in _bench_entries(path) if not sources or e[1] in sources]
    keep_ids = set(keep_ids or [])
    gold = [e for e in entries if e[0] in keep_ids]
    rest = [e for e in entries if e[0] not in keep_ids]
    if distractors is not None and distractors < len(rest):
        rest = random.Random(seed).sample(rest, distractors)
    docs = []
    for did, src, read in gold + rest:
        text = read().strip()
        lines = text.split("\n", 1)
        docs.append({"id": did, "source_type": src,
                     "title": lines[0].strip()[:200] or "(untitled)",
                     "text": text, "meta": {}})
    missing = keep_ids - {d["id"] for d in docs}
    return docs, missing


def load_questions(path, limit=None):
    with open(path, encoding="utf-8") as f:
        qs = [json.loads(l) for l in f if l.strip()]
    return qs[:limit] if limit else qs
