"""Groq as an alternative to Claude.

Groq has no citations feature, so every sentence we send gets an ID and the model returns the IDs
behind each statement. Quotes are then looked up in our own copy: the model never types a quote,
so it cannot make one up. Whether the cited sentence supports the claim still depends on the model.
"""

import json
from functools import lru_cache

import groq

from .config import settings

FORMAT = """

Each sentence in the search results starts with an ID such as [2.5]. Split your answer into statements. \
For each one give its text, without any IDs in it, and in "sources" the IDs of the sentences that \
prove it. Leave "sources" empty only when saying that the documents do not cover something."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "statements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "sources"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["statements"],
    "additionalProperties": False,
}


@lru_cache
def client() -> groq.Groq:
    return groq.Groq(api_key=settings.groq_key, timeout=120, max_retries=settings.llm_retries)


def ask_json(system: str, prompt: str, schema: dict, effort: str) -> tuple[dict, object]:
    r = client().chat.completions.create(
        model=settings.groq_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        response_format={"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}},
        reasoning_effort=effort,
        max_completion_tokens=3000,  # the free plan allows about 8,000 tokens a minute in total
    )
    if r.choices[0].finish_reason != "stop":
        raise ValueError(f"the reply was cut short ({r.choices[0].finish_reason})")
    return json.loads(r.choices[0].message.content), r


def answer(system: str, question: str, passages: list[dict]) -> dict:
    sentences: dict[str, tuple[dict, int, str]] = {}
    lines = []
    for i, p in enumerate(passages, 1):
        lines.append(f"\n## {p['title']} - {p['section']}")
        for j, (page, text) in enumerate(p["segments"], 1):
            sentences[f"{i}.{j}"] = (p, page, text)
            lines.append(f"[{i}.{j}] {text}")
    prompt = f"<search_results>{chr(10).join(lines)}\n</search_results>\n\n<question>{question}</question>"
    reply, response = ask_json(system + FORMAT, prompt, ANSWER_SCHEMA, "medium")

    citations: list[dict] = []
    numbers: dict[str, int] = {}
    parts = []
    for statement in reply["statements"]:
        marks = []
        for source in statement["sources"]:
            source = source.strip("[] ")
            if source not in sentences:
                continue  # an ID the model made up
            if source not in numbers:
                p, page, text = sentences[source]
                numbers[source] = len(citations) + 1
                citations.append(
                    {
                        "number": numbers[source],
                        "title": p["title"],
                        "filename": p["filename"],
                        "section": p["section"],
                        "pages": [page],
                        "quote": text,
                    }
                )
            marks.append(f"[{numbers[source]}]")
        parts.append(statement["text"].strip() + "".join(dict.fromkeys(marks)))
    return {
        "answer": " ".join(parts),
        "citations": citations,
        "truncated": False,
        "model": response.model,
        "usage": {"input_tokens": response.usage.prompt_tokens, "output_tokens": response.usage.completion_tokens},
    }
