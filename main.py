import argparse, json
from es import config
from es.data import synthetic, load_jsonl_dir, load_bench, load_questions
from es.pipeline import ingest, ask

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
i = sub.add_parser("ingest")
i.add_argument("--source", default="synthetic",
               help="synthetic | bench:<zip-or-folder> | dir:<jsonl folder>")
i.add_argument("--questions", default=None, help="questions.jsonl: always include their gold docs")
i.add_argument("--distractors", type=int, default=2000, help="random non-gold docs to add (bench)")
i.add_argument("--sources", default=None, help="comma list, e.g. slack,gmail,confluence")
a = sub.add_parser("ask")
a.add_argument("question")
a.add_argument("--mode", default="hybrid", choices=["keyword", "semantic", "hybrid"])
a.add_argument("--k", type=int, default=5)
a.add_argument("--source-type", default=None)
args = p.parse_args()

if args.cmd == "ingest":
    s = args.source
    if s == "synthetic":
        docs = synthetic()[0]
    elif s.startswith("bench:"):
        keep = set()
        if args.questions:
            keep = {d for q in load_questions(args.questions) for d in q.get("expected_doc_ids", [])}
        srcs = set(args.sources.split(",")) if args.sources else None
        docs, missing = load_bench(s[6:], srcs, keep, args.distractors)
        print(f"Gold docs requested: {len(keep)}, not found in this data: {len(missing)}")
    else:
        docs = load_jsonl_dir(s[4:])
    n, c = ingest(docs)
    print(f"Ingested {n} documents -> {c} chunks")
else:
    print(json.dumps(ask(args.question, args.mode, args.k, args.source_type), indent=2))
