"""Measure retrieval and answer accuracy for each search mode.

python -m eval.run --retrieval-only           free: no LLM calls
python -m eval.run                            answers and grades every question, baseline vs full pipeline
python -m eval.run --resume                   finishes the last run after a rate limit stopped it
python -m eval.run --modes vector keyword hybrid hybrid_rerank
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from math import comb
from pathlib import Path

from app import answer as qa
from app import groq_llm
from app.config import settings
from app.db import open_pool, pool
from app.search import MODES, search

from .questions import DEFAULT, chunks_by_file, covers, load, problems

JUDGE = """You grade answers from a document Q&A system against a reference answer written by a person.

Mark the answer correct only if a user relying on it would be right:
- Every fact the reference gives in reply to the question is present and agrees, including amounts, dates and limits.
- Nothing in it contradicts the reference.
- Different wording, more detail or a different order is fine.

If the question type is "unanswerable", the answer is correct only if it says the documents do not cover it. \
For every other type, saying the documents do not cover it is incorrect."""

SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "correct": {"type": "boolean"}},
    "required": ["reason", "correct"],
    "additionalProperties": False,
}


def grade(q: dict, given: str) -> dict:
    prompt = (
        f"<type>{q['type']}</type>\n<question>{q['question']}</question>\n"
        f"<reference>{q['answer']}</reference>\n<answer>{given}</answer>"
    )
    if settings.groq_key:
        return groq_llm.ask_json(JUDGE, prompt, SCHEMA, "low")[0]
    r = qa.client().beta.messages.create(
        model=settings.judge_model,
        max_tokens=8000,
        system=JUDGE,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": prompt}],
        **qa.request_options(settings.judge_model),
    )
    if r.stop_reason != "end_turn":
        raise RuntimeError(f"judge stopped with {r.stop_reason}")
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def run_one(q: dict, mode: str, retrieval_only: bool) -> dict:
    row = {"id": q["id"], "type": q["type"], "mode": mode, "source": q}
    try:
        passages = search(q["question"], mode)
        row["retrieved"] = [p["id"] for p in passages]
        if q["evidence"]:
            ranks = [
                next(
                    (
                        rank
                        for rank, p in enumerate(passages, 1)
                        if p["filename"] == e["document"] and covers(p["content"], e["quote"])
                    ),
                    None,
                )
                for e in q["evidence"]
            ]
            row["recall"] = sum(r is not None for r in ranks) / len(ranks)
            row["rr"] = max(1 / r if r else 0 for r in ranks)
        if not retrieval_only:
            result = qa.answer(q["question"], passages)
            row |= {k: result[k] for k in ("answer", "citations", "usage")}
            row |= grade(q, result["answer"])
    except Exception as e:  # recorded and reported; the other questions still run
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def finished_rows(folder: Path, config: dict, questions: list[dict]) -> dict[tuple[str, str], dict]:
    """Reusable rows of the newest run with these settings: question unchanged, no error."""
    current = {q["id"]: q for q in questions}
    for file in sorted(folder.glob("*.json"), reverse=True):
        run = json.loads(file.read_text(encoding="utf-8"))
        if run["config"] == config:
            return {
                (r["id"], r["mode"]): r
                for r in run["rows"]
                if "error" not in r and r["id"] in current and r["source"] == current[r["id"]]
            }
    return {}


def mcnemar(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided p-value for paired right/wrong results."""
    gained = sum(y and not x for x, y in zip(a, b, strict=True))
    lost = sum(x and not y for x, y in zip(a, b, strict=True))
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n) if n else 1.0


def mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def report(rows: list[dict], modes: list[str]) -> str:
    k = settings.top_k
    lines = [f"| Mode | Recall@{k} | MRR | Answer accuracy | Graded | Errors |", "|---|---|---|---|---|---|"]
    graded: dict[str, dict[str, bool]] = {}
    for mode in modes:
        mine = [r for r in rows if r["mode"] == mode]
        graded[mode] = {r["id"]: r["correct"] for r in mine if "correct" in r}
        mrr = mean([r["rr"] for r in mine if "rr" in r])
        lines.append(
            f"| {mode} | {pct(mean([r['recall'] for r in mine if 'recall' in r]))} "
            f"| {'-' if mrr is None else f'{mrr:.3f}'} | {pct(mean(list(graded[mode].values())))} "
            f"| {len(graded[mode])} | {sum('error' in r for r in mine)} |"
        )
    base = modes[0]
    for mode in modes[1:]:
        if shared := sorted(graded[base].keys() & graded[mode].keys()):
            p = mcnemar([graded[base][i] for i in shared], [graded[mode][i] for i in shared])
            verdict = "unlikely to be chance" if p < 0.05 else "could be chance"
            lines.append(f"\n{base} to {mode}, on {len(shared)} shared questions: p = {p:.3f} ({verdict}).")
    kinds = sorted({r["type"] for r in rows if "correct" in r})
    if kinds:
        lines += ["", "| Accuracy by type | " + " | ".join(modes) + " |", "|---" * (len(modes) + 1) + "|"]
        for kind in kinds:
            cells = [pct(mean([r["correct"] for r in rows if r["mode"] == m and r["type"] == kind and "correct" in r]))
                     for m in modes]  # fmt: skip
            lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=DEFAULT)
    ap.add_argument("--modes", nargs="+", choices=MODES, help="the first one is the baseline")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int, help="first N questions only, to try things out")
    ap.add_argument("--resume", action="store_true", help="keep the finished answers of the last run")
    ap.add_argument("--workers", type=int, help="default 4, or 1 on Groq")
    args = ap.parse_args()
    modes = args.modes or (list(MODES) if args.retrieval_only else ["vector", "hybrid_rerank"])

    questions = load(args.questions)[: args.limit]
    if not questions:
        print(f"No questions in {args.questions}. Write some with: python -m eval.write")
        return 2
    open_pool()
    if found := problems(questions, chunks_by_file()):
        print("Fix these questions first:", *found, sep="\n")
        pool.close()
        return 2

    settings.llm_retries = 10  # wait out per-minute limits
    config = settings.model_dump(exclude={"database_url", "admin_token", "anthropic_api_key", "groq_api_key"})
    config |= {"provider": "groq" if settings.groq_key else "claude", "retrieval_only": args.retrieval_only}
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    done = finished_rows(out, config, questions) if args.resume else {}
    if args.resume:
        print(f"Keeping {len(done)} finished answers.")
    limit_reached = False

    def job(q: dict, mode: str) -> dict:
        nonlocal limit_reached
        row = done.get((q["id"], mode))
        if not row and limit_reached:
            row = {"id": q["id"], "type": q["type"], "mode": mode, "error": "not run: rate limit reached earlier"}
        row = row or run_one(q, mode, args.retrieval_only)
        limit_reached |= row.get("error", "").startswith("RateLimitError")
        print("x" if "error" in row else ".", end="", flush=True)
        return row

    # All modes of one question before the next, so a run cut short still compares the same questions.
    jobs = [(q, m) for q in questions for m in modes]
    with ThreadPoolExecutor(args.workers or (1 if settings.groq_key else 4)) as ex:
        rows = list(ex.map(lambda j: job(*j), jobs))
    print("\n")
    pool.close()

    table = report(rows, modes)
    print(table)
    path = out / f"{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    path.write_text(
        json.dumps({"config": config, "questions": str(args.questions), "report": table, "rows": rows}, indent=1),
        encoding="utf-8",
    )
    print(f"\nEvery answer and grade: {path}")
    errors = [r for r in rows if "error" in r]
    for r in errors[:5]:
        print(f"ERROR {r['mode']} {r['id']}: {r['error'][:200]}")
    if errors:
        print(
            f"{len(errors)} runs are missing from these averages. Finish them with --resume before quoting any number."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
