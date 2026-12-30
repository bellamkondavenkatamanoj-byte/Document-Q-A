import json

import anthropic
import groq
import httpx
import httpx2
import pytest

from app import answer as qa
from app import groq_llm
from app.config import settings
from app.search import MODES, rrf, search

AUTH = {"X-Admin-Token": "secret"}
HEALTH = """# Exclusions
Cataract surgery has a waiting period of 24 months. The policy does not cover cosmetic surgery.
# Claims
Submit the claim form within 15 days of discharge. The policy pays by bank transfer.
"""
FARM = """# Benefits
Each farmer family receives Rs. 6,000 per year in three instalments. The policy is set by the ministry.
"""


@pytest.fixture
def docs(client):
    for name, text in {"health.md": HEALTH, "farm.md": FARM}.items():
        r = client.post("/documents", files={"file": (name, text)}, headers=AUTH)
        assert r.status_code == 201, r.text
    return client


def sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


@pytest.fixture
def claude(monkeypatch):
    """The real SDK over a fake transport, so the request and stream parsing are the real ones."""
    state = {"requests": [], "stop_reason": "end_turn", "status": 200}

    def handler(request):
        body = json.loads(request.content)
        state["requests"].append(body)
        if state["status"] != 200:
            error = {"type": "api_error", "message": "boom"}
            return httpx2.Response(state["status"], json={"type": "error", "error": error})
        first = body["messages"][0]["content"][0]
        citation = {
            "type": "search_result_location", "cited_text": first["content"][-1]["text"], "source": first["source"],
            "title": first["title"], "search_result_index": 0,
            "start_block_index": len(first["content"]) - 1, "end_block_index": len(first["content"]),
        }  # fmt: skip
        message = {
            "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1},
        }  # fmt: skip
        events = [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "", "citations": []}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": citation}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "24 months."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": state["stop_reason"], "stop_sequence": None},
             "usage": {"output_tokens": 5}},
            {"type": "message_stop"},
        ]  # fmt: skip
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse(events))

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    fake = anthropic.Anthropic(api_key="x", http_client=http, max_retries=0)
    monkeypatch.setattr(qa, "client", lambda: fake)
    return state


def test_ask_returns_cited_answer(docs, claude):
    r = docs.post("/ask", json={"question": "cataract surgery waiting period"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "24 months.[1]"
    assert body["citations"][0]["filename"] == "health.md" and body["citations"][0]["pages"] == [1]
    sent = claude["requests"][0]
    assert sent["messages"][0]["content"][-1]["text"] == "cataract surgery waiting period"
    assert sent["fallbacks"] == "default"


@pytest.mark.parametrize(
    "change,status",
    [({"stop_reason": "refusal"}, 422), ({"status": 500}, 502), ({"status": 429}, 503), ({"status": 401}, 503)],
)
def test_llm_failures(docs, claude, change, status):
    claude.update(change)
    assert docs.post("/ask", json={"question": "cataract surgery"}).status_code == status


def test_no_documents_skips_llm(client, claude):
    body = client.post("/ask", json={"question": "anything at all"}).json()
    assert body["citations"] == [] and claude["requests"] == []


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_passage(docs, mode):
    assert "24 months" in search("What is the cataract waiting period?", mode, 1)[0]["content"]


def test_bm25_prefers_the_rare_word(docs):
    # "policy" is in every document; "farmer" is in one.
    assert search("policy policy farmer", "keyword", 1)[0]["filename"] == "farm.md"


@pytest.mark.parametrize("q", ["the of and", "'; DROP TABLE chunks; --", "a\\b'c", "???"])
def test_awkward_queries(docs, q):
    for mode in MODES:
        search(q, mode)


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [3, 2, 4]])[0] in (2, 3) and rrf([[1, 2], [2, 3]])[0] == 2


def test_reupload(docs):
    same = docs.post("/documents", files={"file": ("farm.md", FARM)}, headers=AUTH).json()
    assert same["status"] == "unchanged"
    new = FARM.replace("6,000", "8,000")
    assert docs.post("/documents", files={"file": ("farm.md", new)}, headers=AUTH).json()["status"] == "replaced"
    assert len(docs.get("/documents").json()) == 2
    assert "8,000" in search("farmer instalments", "keyword", 1)[0]["content"]


def test_upload_rules(client):
    assert client.post("/documents", files={"file": ("a.md", "x")}).status_code == 401
    assert client.post("/documents", files={"file": ("a.exe", "x")}, headers=AUTH).status_code == 415
    assert client.post("/documents", files={"file": ("a.md", "")}, headers=AUTH).status_code == 422
    assert client.post("/documents", files={"file": ("a.pdf", "not a pdf")}, headers=AUTH).status_code == 422


def test_delete(docs):
    doc = docs.get("/documents").json()[0]
    assert docs.delete(f"/documents/{doc['id']}").status_code == 401
    assert docs.delete(f"/documents/{doc['id']}", headers=AUTH).status_code == 204
    assert docs.delete(f"/documents/{doc['id']}", headers=AUTH).status_code == 404


def test_missing_api_key(docs, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", "/nonexistent")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    qa.client.cache_clear()
    r = docs.post("/ask", json={"question": "cataract surgery"})
    qa.client.cache_clear()
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]


@pytest.fixture
def groq_api(monkeypatch):
    """The real Groq SDK over a fake transport."""
    state = {"requests": [], "status": 200, "finish": "stop", "sources": ["1.2", "[1.2]", "9.9"]}

    def handler(request):
        state["requests"].append(json.loads(request.content))
        if state["status"] != 200:
            return httpx.Response(state["status"], json={"error": {"message": "boom"}})
        reply = {"statements": [{"text": "24 months.", "sources": state["sources"]}]}
        message = {"role": "assistant", "content": json.dumps(reply)}
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 1, "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "finish_reason": state["finish"], "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })  # fmt: skip

    http = httpx.Client(transport=httpx.MockTransport(handler))
    fake = groq.Groq(api_key="x", http_client=http, max_retries=0)
    monkeypatch.setattr(groq_llm, "client", lambda: fake)
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", "gsk_test")
    return state


def test_groq_quotes_come_from_the_document(docs, groq_api):
    body = docs.post("/ask", json={"question": "cataract surgery waiting period"}).json()
    assert body["answer"] == "24 months.[1]"  # repeated and invented IDs are dropped
    assert [c["quote"] for c in body["citations"]] == ["Cataract surgery has a waiting period of 24 months."]
    sent = groq_api["requests"][0]
    assert "[1.2] Cataract surgery has" in sent["messages"][1]["content"]
    assert sent["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize("change,status", [
    ({"status": 401}, 503), ({"status": 429}, 503), ({"status": 400}, 502), ({"finish": "length"}, 502),
])  # fmt: skip
def test_groq_failures(docs, groq_api, change, status):
    groq_api.update(change)
    assert docs.post("/ask", json={"question": "cataract surgery"}).status_code == status


def test_which_provider(monkeypatch):
    for claude_key, groq_key, expected in [
        ("sk-ant-1", "gsk_1", ""), ("", "gsk_1", "gsk_1"), ("gsk_2", "", "gsk_2"), ("", "", ""),
    ]:  # fmt: skip
        monkeypatch.setattr(settings, "anthropic_api_key", claude_key)
        monkeypatch.setattr(settings, "groq_api_key", groq_key)
        assert settings.groq_key == expected
