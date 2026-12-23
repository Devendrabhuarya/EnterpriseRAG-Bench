"""Run EnterpriseRAG-Bench questions through the pipeline.

  python eval_bench.py --questions questions.jsonl --retrieval-only          # document recall only
  python eval_bench.py --questions questions.jsonl --limit 50 --out answers.jsonl

answers.jsonl uses the benchmark's format ({question_id, answer, document_ids}) so you can score it
with the repo's own `python -m src.scripts.answer_evaluation.metrics_based_eval`.
"""
import argparse, json, time
from collections import defaultdict
from es import config
from es.data import load_questions
from es.embeddings import get_embedder
from es.store import Store
from es.retrieval import Retriever
from es.generate import answer

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="questions.jsonl")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--mode", default="hybrid", choices=["keyword", "semantic", "hybrid"])
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--retrieval-only", action="store_true")
ap.add_argument("--only-answerable-in-index", action="store_true",
                help="skip questions whose gold docs are not in the ingested subset")
ap.add_argument("--debug", default=None, help="question_id: show where its gold docs rank in each mode")
ap.add_argument("--out", default="answers.jsonl")
ap.add_argument("--sleep", type=float, default=2.0, help="seconds between LLM calls (free tier)")
args = ap.parse_args()

store = Store(get_embedder(config.EMBEDDER))
retr = Retriever(store)
indexed = {c["doc_id"] for c in store.chunks}
by_type, rows = defaultdict(list), []

if args.debug:
    q = next(x for x in load_questions(args.questions) if x["question_id"] == args.debug)
    gold = q["expected_doc_ids"]
    print("Q:", q["question"])
    print("gold docs:", gold, "| in index:", [g in indexed for g in gold])
    for mode in ("keyword", "semantic", "hybrid"):
        order = []
        for c in retr.search(q["question"], mode, 100, pool=100):
            if c["doc_id"] not in order:
                order.append(c["doc_id"])
        ranks = [order.index(g) + 1 if g in order else None for g in gold]
        print(f"{mode:9s} gold doc rank (of top 100 docs): {ranks}")
        print("          top 3:", [c["title"][:60] for c in retr.search(q["question"], mode, 3)])
    raise SystemExit

for q in load_questions(args.questions, args.limit):
    gold = set(q.get("expected_doc_ids", []))
    if args.only_answerable_in_index and gold and not gold <= indexed:
        continue
    chunks = retr.search(q["question"], args.mode, args.k)
    got = {c["doc_id"] for c in chunks}
    if gold:
        by_type[q["question_type"]].append(len(gold & got) / len(gold))
    if not args.retrieval_only:
        r = answer(q["question"], chunks)
        rows.append({"question_id": q["question_id"], "answer": r["answer"],
                     "document_ids": [c["doc_id"] for c in r["citations"]]})
        time.sleep(args.sleep)

print(f"Document recall@{args.k} ({args.mode}) by question type:")
allv = [v for vs in by_type.values() for v in vs]
for t, vs in sorted(by_type.items()):
    print(f"  {t:26s} {sum(vs)/len(vs):.2f}  (n={len(vs)})")
if allv:
    print(f"  {'OVERALL':26s} {sum(allv)/len(allv):.2f}  (n={len(allv)})")
if rows:
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"Wrote {len(rows)} answers to {args.out}")
