"""Retrieval. Four modes, so each step's contribution can be measured on its own."""

from typing import Literal, get_args

from . import models
from .config import settings
from .db import pool

Mode = Literal["vector", "keyword", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = get_args(Mode)

VECTOR_SQL = "SELECT id FROM chunks ORDER BY embedding <=> %(v)s LIMIT %(n)s"

# BM25 on Postgres full-text search. The built-in ts_rank ignores how rare a word is,
# so "policy" would count as much as "cataract". Every chunk holding any query term is in
# `hits`, so counting rows per term there gives the document frequency.
KEYWORD_SQL = """
WITH terms AS (
    SELECT lexeme FROM unnest(to_tsvector('english', %(q)s))
), query AS (
    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS q FROM terms
), stats AS (
    SELECT count(*)::float AS n, avg(length(content)) AS avg_len FROM chunks
), hits AS (
    SELECT c.id, length(c.content) AS len, t.lexeme, coalesce(cardinality(t.positions), 1) AS tf,
           count(*) OVER (PARTITION BY t.lexeme) AS df
    FROM chunks c, unnest(c.tsv) t
    WHERE c.tsv @@ (SELECT q FROM query) AND t.lexeme IN (SELECT lexeme FROM terms)
)
SELECT id
FROM hits, stats
GROUP BY id
ORDER BY sum(ln(1 + (n - df + 0.5) / (df + 0.5)) * tf * 2.2
             / (tf + 1.2 * (0.25 + 0.75 * len / avg_len))) DESC, id
LIMIT %(n)s
"""


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: uses ranks only, so the two score scales never need matching."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def search(question: str, mode: Mode = "hybrid_rerank", top_k: int = settings.top_k) -> list[dict]:
    n = max(settings.candidates, top_k)
    vector = models.embed_query(question) if mode != "keyword" else None
    with pool.connection() as conn:
        rankings = []
        if vector is not None:
            # HNSW returns at most ef_search rows, and more of them means better recall.
            conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(min(1000, max(100, n))),))
            rankings.append([r["id"] for r in conn.execute(VECTOR_SQL, {"v": vector, "n": n})])
        if mode != "vector":
            q = question.replace("\\", " ")
            rankings.append([r["id"] for r in conn.execute(KEYWORD_SQL, {"q": q, "n": n})])
        ids = rrf(rankings)[: n if mode == "hybrid_rerank" else top_k]
        rows = conn.execute(
            """SELECT c.id, c.document_id, d.title, d.filename, c.section, c.content, c.segments
               FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)""",
            (ids,),
        ).fetchall()
    by_id = {r["id"]: r for r in rows}
    results = [by_id[i] for i in ids if i in by_id]
    if mode == "hybrid_rerank" and results:
        texts = [f"{r['title']} - {r['section']}\n{r['content']}" for r in results]
        scores = models.rerank_scores(question, texts)
        order = sorted(range(len(results)), key=lambda i: -scores[i])
        results = [results[i] | {"score": scores[i]} for i in order[:top_k]]
    return results
