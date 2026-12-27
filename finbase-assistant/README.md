# FinBase Customer Support Assistant (RAG)
Answers customer questions from six FinBase policy PDFs, with sources, and abstains when unsupported.

## Architecture
```mermaid
flowchart LR
 P[6 PDFs] --> C[Clean + section/FAQ chunks] --> E[MiniLM embeddings] --> V[(ChromaDB)]
 C --> B[BM25]
 U[React UI] --> A[FastAPI] --> Q[Standalone query] --> R[Rank fusion]
 V --> R
 B --> R --> G[Relevance gate] --> L[Gemini, grounded prompt] --> U
```

## Run
```
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY
uvicorn app.main:app --reload   # http://127.0.0.1:8000  (API docs: /docs)
python evaluate.py && python -m pytest
```
Without a key the app shows the best passage verbatim. `RETRIEVAL=bm25` skips the embedding model.

## Environment variables
`GEMINI_API_KEY`, `LLM_MODEL`, `EMBED_MODEL`, `RETRIEVAL` (hybrid or bm25).

## API
`POST /api/chat` `{"question": "...", "conversation_id": "abc"}` returns `answer`, `sources[]` (document, page, section, excerpt), `grounded`, `query`. `GET /health`.

## Design choices
- pdfplumber for layout-aware text; the rupee glyph extracts as "n" and is repaired.
- Chunks follow Section and FAQ headings (900 chars, 150 overlap), prefixed with category and section.
- MiniLM is small and free to run; BM25 catches codes such as U69; reciprocal rank fusion needs no score calibration.
- Hallucination controls: relevance gate, context-only prompt, temperature 0, citations built from retrieved metadata.

## Evaluation (20 questions: 17 answerable, 3 unanswerable)
Measured with BM25 only and no LLM. Re-run `python evaluate.py` with hybrid + key and update this table.

| Metric | Result |
|---|---|
| Hit@4 | 0.824 |
| MRR | 0.794 |
| Precision@4 | 0.750 |
| Citation accuracy (document level) | 1.000 |
| Expected value in top passage | 0.765 |
| Abstention accuracy | 1.000 |

Groundedness and full answer correctness need manual review of `eval_results.json`.

## Limitations and next steps
In-memory chat history, simple table handling, small evaluation set. Next: table-aware extraction, a reranker, chunk-size and top-k comparison.

## Deploy
Use the Dockerfile on any container host. Hybrid mode needs roughly 1 GB RAM or more; on a smaller instance set `RETRIEVAL=bm25`.

Live URL: _add here_
