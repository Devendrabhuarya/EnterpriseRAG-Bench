# Enterprise Search (RAG with citations)

Pipeline: documents -> chunking -> embeddings -> ChromaDB (+ BM25) -> keyword / semantic / hybrid (RRF)
-> optional cross-encoder rerank -> citation-enforced answer (Claude, or extractive fallback).

## Run
    pip install -r requirements.txt
    python main.py ingest --source synthetic          # or: --source dir:path/to/enterprise-rag-bench | hf
    python main.py ask "What is the rate limit for Payments API?" --mode hybrid
    python eval.py                                    # recall@3 for each mode
    uvicorn es.api:app --reload                       # POST /ask

## Free Google Gemini key
Get a key at https://aistudio.google.com/apikey, then:
    export GEMINI_API_KEY=your_key
    export ES_EMBEDDER=gemini          # free embeddings (gemini-embedding-001)
    python main.py ingest --source synthetic   # re-ingest whenever you change the embedder
    python main.py ask "What is the rate limit for Payments API?"
Answers use gemini-flash-latest (change with ES_GEMINI_MODEL). Free tier has rate limits, so ingest a subset first.

## Config (env vars)
- ES_EMBEDDER=st:all-MiniLM-L6-v2   real embeddings (default `hash` works offline)
- ES_RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2
- ANTHROPIC_API_KEY=...             LLM answers (else extractive fallback); ES_LLM_MODEL to change model

## Using EnterpriseRAG-Bench (github.com/onyx-dot-app/EnterpriseRAG-Bench)
The full corpus is ~500k docs, so index a subset: every gold doc of the questions plus random distractors.
1. From the repo's latest release (or HuggingFace) download `questions.jsonl` and either `all_documents.zip`
   or a few `<source>_slice_N.zip` files (e.g. slack, gmail, confluence, jira).
2. Ingest:
       python main.py ingest --source bench:all_documents.zip --questions questions.jsonl --distractors 3000
   (add `--sources slack,gmail,confluence` to restrict; the zip/folder path can also be a directory of slice zips)
3. Benchmark:
       python eval_bench.py --questions questions.jsonl --retrieval-only --mode hybrid   # doc recall by question type
       python eval_bench.py --questions questions.jsonl --limit 50 --only-answerable-in-index --out answers.jsonl
4. Score `answers.jsonl` with the repo's evaluator (`python -m src.scripts.answer_evaluation.metrics_based_eval
   --answers-file answers.jsonl`); it expects {question_id, answer, document_ids}, which is what this writes.
Note: the evaluator needs its own LLM key (LLM_PROVIDER / LLM_API_KEY; the repo supports openai or anthropic).

## Citation enforcement
Numbered sources in the prompt, strict system rules, refusal string when unsupported, and post-validation
that strips invalid [n] and returns only the cited sources.
