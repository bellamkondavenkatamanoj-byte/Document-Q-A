import json

from eval.questions import covers, problems
from eval.run import finished_rows, mcnemar, report

GOOD = {
    "id": "q1", "type": "lookup", "question": "How long?", "answer": "24 months",
    "evidence": [{"document": "a.md", "quote": "waiting period of 24 months"}],
}  # fmt: skip
CHUNKS = {"a.md": ["Cataract has a waiting\nperiod of 24 months."]}


def test_covers():
    assert covers("a Waiting  period\nof 24 months.", "waiting period of 24 months")
    assert covers("period of 24 months", "waiting period of 24 months")  # cut by a chunk boundary
    assert covers("cover starts after two years", ["waiting period of 24 months", "after two years"])
    assert not covers("waiting 24 for the period months of", "waiting period of 24 months")


def test_problems():
    assert problems([GOOD], CHUNKS) == []
    assert problems([GOOD, GOOD], CHUNKS)
    assert problems([GOOD | {"evidence": []}], CHUNKS)
    assert problems([GOOD | {"evidence": [{"document": "a.md", "quote": "something else entirely"}]}], CHUNKS)
    assert problems([GOOD | {"evidence": [{"document": "b.md", "quote": "x"}]}], CHUNKS)


def test_mcnemar():
    assert mcnemar([True, False], [True, False]) == 1.0
    assert mcnemar([False] * 6, [True] * 6) == 2 / 64


def test_report_counts_errors_separately():
    rows = [
        {"id": "a", "type": "lookup", "mode": "vector", "recall": 1, "rr": 0.5, "correct": True},
        {"id": "b", "type": "lookup", "mode": "vector", "error": "x"},
    ]
    assert "| vector | 100.0% | 0.500 | 100.0% | 1 | 1 |" in report(rows, ["vector"])


def test_resume_keeps_only_good_matching_rows(tmp_path):
    rows = [
        {"id": "q1", "mode": "vector", "source": GOOD, "correct": True},
        {"id": "q1", "mode": "hybrid", "source": GOOD, "error": "RateLimitError"},
        {"id": "q2", "mode": "vector", "source": GOOD | {"id": "q2", "answer": "old"}, "correct": True},
    ]
    (tmp_path / "1.json").write_text(json.dumps({"config": {"k": 6}, "rows": rows}))
    questions = [GOOD, GOOD | {"id": "q2"}]
    assert list(finished_rows(tmp_path, {"k": 6}, questions)) == [("q1", "vector")]
    assert finished_rows(tmp_path, {"k": 8}, questions) == {}
