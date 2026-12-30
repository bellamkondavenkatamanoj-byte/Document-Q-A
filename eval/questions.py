"""The question set: loading, checking and matching evidence.

    python -m eval.questions          check every question against the ingested documents

One JSON object per line:
  id        unique
  type      lookup | table | multi | unanswerable
  question  what a real user would type, not the document's own wording
  answer    the correct answer (for unanswerable: what the documents fail to cover)
  evidence  list of {"document": filename, "quote": text copied from the document}; [] if unanswerable.
            When a document states the same fact in several places, make quote a list of them all:
            finding any one counts. Separate list entries are facts that are all needed.
"""

import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

TYPES = ("lookup", "table", "multi", "unanswerable")
DEFAULT = Path(__file__).parent / "questions.jsonl"


def load(path: Path = DEFAULT) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def covers(passage: str, quote: str | list[str]) -> bool:
    """True if the passage holds the quote, or an unbroken 60% of it when a chunk boundary cut it."""
    if isinstance(quote, list):
        return any(covers(passage, q) for q in quote)
    p, q = words(passage), words(quote)
    if not q:
        return False
    match = SequenceMatcher(None, p, q, autojunk=False).find_longest_match()
    return match.size >= max(1, 0.6 * len(q))


def problems(questions: list[dict], chunks: dict[str, list[str]]) -> list[str]:
    """`chunks` maps filename to its chunk texts."""
    found = []
    ids = Counter(q.get("id") for q in questions)
    texts = Counter(" ".join(words(q.get("question", ""))) for q in questions)
    for q in questions:
        name = q.get("id", "?")
        if missing := {"id", "type", "question", "answer", "evidence"} - q.keys():
            found.append(f"{name}: missing {', '.join(sorted(missing))}")
            continue
        if ids[name] > 1:
            found.append(f"{name}: duplicate id")
        if texts[" ".join(words(q["question"]))] > 1:
            found.append(f"{name}: duplicate question")
        if q["type"] not in TYPES:
            found.append(f"{name}: type must be one of {', '.join(TYPES)}")
        if not q["answer"].strip():
            found.append(f"{name}: empty answer")
        if (q["type"] == "unanswerable") != (not q["evidence"]):
            found.append(f"{name}: evidence must be empty for unanswerable questions, and only for those")
        for e in q["evidence"]:
            if e["document"] not in chunks:
                found.append(f"{name}: document not ingested: {e['document']}")
            for quote in e["quote"] if isinstance(e["quote"], list) else [e["quote"]]:
                if not any(covers(c, quote) for c in chunks.get(e["document"], [])):
                    found.append(f"{name}: quote not found in {e['document']}: {quote[:60]!r}")
    return found


def chunks_by_file() -> dict[str, list[str]]:
    from app.db import pool

    out: dict[str, list[str]] = {}
    with pool.connection() as conn:
        for r in conn.execute("SELECT filename, content FROM chunks JOIN documents d ON d.id = document_id"):
            out.setdefault(r["filename"], []).append(r["content"])
    return out


def main() -> int:
    from app.db import open_pool, pool

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    questions = load(path)
    open_pool()
    found = problems(questions, chunks_by_file())
    pool.close()
    counts = Counter(q.get("type") for q in questions)
    print(f"{len(questions)} questions in {path}:", ", ".join(f"{n} {t}" for t, n in counts.items()) or "none yet")
    print("\n".join(found) if found else "no problems found")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
