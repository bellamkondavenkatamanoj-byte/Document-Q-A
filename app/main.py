import logging
import secrets
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path, PurePath

import anthropic
import groq
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .answer import AnswerRefused, NotConfigured, answer
from .config import settings
from .db import open_pool, pool
from .ingest import EmptyDocument, ingest
from .parse import SUFFIXES
from .search import Mode, search

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    open_pool()
    yield
    pool.close()


app = FastAPI(title="Document Q&A", lifespan=lifespan)


def admin(x_admin_token: str = Header("")):
    if settings.admin_token and not secrets.compare_digest(x_admin_token.encode(), settings.admin_token.encode()):
        raise HTTPException(401, "missing or wrong X-Admin-Token")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(settings.top_k, ge=1, le=20)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
def health():
    with pool.connection() as conn:
        return conn.execute("SELECT count(*) AS documents FROM documents").fetchone()


@app.get("/documents")
def documents():
    with pool.connection() as conn:
        return conn.execute(
            """SELECT d.id, d.title, d.filename, d.pages, d.created_at, count(c.id) AS chunks
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.id ORDER BY d.title"""
        ).fetchall()


@app.post("/documents", status_code=201, dependencies=[Depends(admin)])
def upload(file: UploadFile):
    name = PurePath((file.filename or "").replace("\\", "/")).name
    suffix = PurePath(name).suffix.lower()
    if suffix not in SUFFIXES:
        raise HTTPException(415, f"supported types: {', '.join(sorted(SUFFIXES))}")
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file is larger than {settings.max_upload_mb} MB")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            return ingest(path, name)
        except EmptyDocument as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:
            log.exception("ingest failed for %s", name)
            raise HTTPException(422, "could not read this file") from e


@app.delete("/documents/{doc_id}", status_code=204, dependencies=[Depends(admin)])
def delete(doc_id: int):
    with pool.connection() as conn:
        if not conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,)).rowcount:
            raise HTTPException(404, "no such document")


@app.post("/search")
def search_only(q: Query):
    """Retrieval without the LLM call."""
    return search(q.question, q.mode, q.top_k)


@app.post("/ask")
def ask(q: Query):
    start = time.perf_counter()
    passages = search(q.question, q.mode, q.top_k)
    retrieved = time.perf_counter()
    try:
        result = answer(q.question, passages)
    except AnswerRefused as e:
        raise HTTPException(422, str(e)) from e
    except (NotConfigured, anthropic.AuthenticationError, groq.AuthenticationError) as e:
        raise HTTPException(503, "no working API key: check ANTHROPIC_API_KEY or GROQ_API_KEY in .env") from e
    except (anthropic.RateLimitError, groq.RateLimitError) as e:
        raise HTTPException(503, "the language model's rate limit was reached; wait a minute and try again") from e
    except (anthropic.APIStatusError, groq.APIStatusError, ValueError) as e:
        log.error("Language model error: %s", e)
        raise HTTPException(502, "the language model returned an error; see the server log") from e
    except (anthropic.APIConnectionError, groq.APIConnectionError) as e:
        raise HTTPException(502, "could not reach the language model") from e
    result["mode"] = q.mode
    result["ms"] = {
        "retrieval": round((retrieved - start) * 1000),
        "generation": round((time.perf_counter() - retrieved) * 1000),
    }
    return result
