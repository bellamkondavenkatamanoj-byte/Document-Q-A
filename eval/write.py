"""Write questions quickly:  python -m eval.write

Shows a random passage; you type a question it answers, the answer, and the words that prove it.
Phrase questions as a customer would. Copying the document's wording makes keyword search look
better than it is.
"""

import json
import textwrap

from app.db import open_pool, pool

from .questions import DEFAULT, covers, load


def next_id(existing: list[dict]) -> str:
    numbers = [int(q["id"][1:]) for q in existing if q["id"][1:].isdigit()]
    return f"q{max(numbers, default=0) + 1:03d}"


def main() -> None:
    open_pool()
    print("Enter: skip passage | u: write an unanswerable question | Ctrl-D: quit")
    try:
        while True:
            with pool.connection() as conn:
                row = conn.execute(
                    """SELECT filename, section, content FROM chunks
                       JOIN documents d ON d.id = document_id ORDER BY random() LIMIT 1"""
                ).fetchone()
            if not row:
                print("No documents ingested yet.")
                return
            questions = load()
            print(f"\n{'=' * 90}\n{len(questions)} written | {row['filename']} | {row['section']}\n")
            print("\n".join(textwrap.fill(line, 90) for line in row["content"].splitlines()))
            question = input("\nQuestion: ").strip()
            if not question:
                continue
            if question == "u":
                question = input("Question the documents do NOT answer: ").strip()
                entry = {"type": "unanswerable", "answer": input("What is missing: ").strip(), "evidence": []}
            else:
                answer = input("Answer: ").strip()
                while not covers(row["content"], quote := input("Proof (paste from the passage): ").strip()):
                    print("That text is not in the passage.")
                kind = "table" if quote.startswith("|") else "lookup"
                entry = {
                    "type": kind,
                    "answer": answer,
                    "evidence": [{"document": row["filename"], "quote": quote}],
                }
            if not question or not entry["answer"]:
                print("Not saved: the question or answer was empty.")
                continue
            with DEFAULT.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": next_id(questions), "question": question} | entry, ensure_ascii=False) + "\n")
    except (EOFError, KeyboardInterrupt):
        print(f"\n{len(load())} questions in {DEFAULT}")
    finally:
        pool.close()


if __name__ == "__main__":
    main()
