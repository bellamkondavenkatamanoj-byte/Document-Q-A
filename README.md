# Document Q&A with cited answers

Ask questions about insurance policies, bank rules or government schemes. Answers come only from your documents, and every claim links to the exact sentence and page that supports it. If the documents don't cover a question, the system is told to say so.

**Stack:** Python, FastAPI, PostgreSQL with pgvector, Claude API or Groq, Docker.

## Run it

```bash
cp .env.example .env          # then put a Claude or Groq API key in it
./fetch_data.sh               # 10 health policies (IRDAI) and 3 bank rulebooks (RBI)
docker compose up -d --build
docker compose exec api python -m app.ingest data
```

Open <http://localhost:8000>, or see the API at <http://localhost:8000/docs>. To use your own files, put them in `data/` or upload them on the page. PDF, HTML, DOCX, TXT and MD work.

The two search models (about 150 MB) download on first use. Search works without an API key; answering does not.

## How it works

```
file -> parse -> chunk -> embed -> Postgres (vector index + full-text index)

question -> vector search (30) --+
         -> BM25 search   (30) --+-> rank fusion -> reranker -> top 6 -> Claude -> cited answer
```

| Step | What it does | Why |
|---|---|---|
| Parse (`app/parse.py`) | Drops repeated headers and footers, reads two-column pages in order, turns tables into rows, OCRs scanned pages | Real files are messy: an early version indexed RBI pages twice because they nest layout tables |
| Chunk (`app/chunk.py`) | Packs whole sentences up to 1,200 characters, repeats table headers | A row such as "Rs. 40,000" means nothing without its header |
| Search (`app/search.py`) | Vector search for meaning, BM25 in SQL for exact terms, merged by reciprocal rank fusion | Postgres's own `ts_rank` ignores how rare a word is |
| Rerank (`app/models.py`) | A cross-encoder reads the question and each passage together | More accurate than comparing vectors, too slow to run on every chunk |
| Answer (`app/answer.py`) | Sends passages as `search_result` blocks, one sentence per block | The API returns citations as positions in the text, so the model cannot invent a quote |

## Measure it

This is the part that makes the project worth showing. Write 100+ questions yourself. These commands run on your machine against the database in Docker, and need [uv](https://docs.astral.sh/uv/):

```bash
uv run --env-file .env python -m eval.write        # shows a random passage, you type the question
uv run --env-file .env python -m eval.questions    # checks that every quoted proof is in the documents
uv run --env-file .env python -m eval.run --retrieval-only    # free
uv run --env-file .env python -m eval.run          # answers and grades; two model calls per question per mode
uv run --env-file .env python -m eval.run --resume # continues after a rate limit
```

`eval.run` compares vector-only search (your A%) with the full pipeline (your B%), and says whether the difference could be chance. Each answer and grade is saved in `eval/results/`. Read about 20 of the grades yourself before quoting a number: the grader is also a model.

Tips for a set that holds up in an interview:

- Phrase questions the way a customer would, not in the document's words.
- Include about 15 that the documents don't answer, and some that need a table or two documents.
- Tune settings on one part of the questions and report the score on the rest.

### Trial run

`eval/smoke.jsonl` holds 24 questions written by an AI assistant to test the harness. **Don't quote these as results.** Retrieval only, on the 20 that have an answer:

| Mode | Recall@6 | MRR |
| --- | --- | --- |
| vector | 80.0% | 0.492 |
| keyword | 50.0% | 0.271 |
| hybrid | 85.0% | 0.499 |
| hybrid_rerank | 85.0% | 0.602 |

Recall@6 is how often the passage with the proof is among the six sent to Claude. With 20 questions, one question is 5 points, so these differences are mostly noise. The set is hard on purpose: ten insurers use nearly identical wording.

A stronger reranker looked better on the first 15 questions (proof in the top 6 for 14, against 12 for the default) but took 5.4 s per question instead of 0.6 s on 4 CPU cores. Try it with `RERANK_MODEL=BAAI/bge-reranker-v2-m3-int8` in `.env`.

## Settings

Set any field of `app/config.py` in `.env` in capitals, for example `TOP_K=8`. Changing the embedding model or chunk size means ingesting again from an empty database (`docker compose down -v`).

`ANSWER_MODEL` defaults to `claude-opus-5-6`, which needs 30-day data retention on your API account. If a safety filter declines a question, the API retries on a fallback model.

### Claude or Groq

The app uses Claude if `ANTHROPIC_API_KEY` is set, otherwise Groq (`GROQ_API_KEY`, model `openai/gpt-oss-120b`, change with `GROQ_MODEL`).

- **Claude** has citations built into its API.
- **Groq** does not, so each sentence is sent with an ID and the model returns IDs. The app looks the quotes up itself, so they are always real text, but the model could point at a sentence that doesn't support its claim.

Groq limits how much you can use per minute and per day. If a scoring run stops at the daily limit, continue later with `--resume`.

## Before you put it online

Set `ADMIN_TOKEN` so that strangers can't upload or delete. `/ask` spends your API credit and has no rate limit, so put one in front of it. Both ports are bound to localhost until you change them.

## Known limits

- English only: the full-text index and both search models are English.
- Some two-column pages with boxes across the middle still come out interleaved (Tata AIG, page 9).
- HTML, DOCX and text files have no pages, so their citations say page 1.
- Sample policies are 2019-2021 filings. Check the insurer's current wording before relying on an answer.

## Tests

```bash
docker compose up -d db
uv sync && uv run pytest
```
