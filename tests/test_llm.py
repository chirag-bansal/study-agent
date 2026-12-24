"""Checks the OpenAI connection against a small local server, so no key or credit is needed."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import book_text
from fastapi.testclient import TestClient

from study_agent import llm
from study_agent.api import create_app
from study_agent.schemas import Term


@pytest.fixture
def server(monkeypatch):
    seen, reply = [], {"status": 200, "body": {}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(reply["body"]).encode()
            self.send_response(reply["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("x-should-retry", "false")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_MODEL", "my-model")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{http.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    llm._model.cache_clear()
    yield seen, reply
    llm._model.cache_clear()
    http.shutdown()


def says(text):
    return {"id": "1", "object": "chat.completion", "created": 0, "model": "my-model", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def test_openai_replies(server):
    seen, reply = server
    reply["body"] = says('{"term": "Stroma", "definition": "A fluid."}')
    assert llm.ask(Term, "Define it") == Term(term="Stroma", definition="A fluid.")
    assert seen[0]["model"] == "my-model"
    assert seen[0]["response_format"]["json_schema"]["strict"] is True
    reply["body"] = says("Hello")
    assert llm.write("Say hello") == "Hello"


@pytest.mark.parametrize("status, code, expected", [
    (401, "invalid_api_key", "OPENAI_API_KEY"),
    (404, "model_not_found", "model name"),
    (429, "insufficient_quota", "no credit"),
    (429, "rate_limit_exceeded", "rate limit"),
])
def test_openai_errors_are_explained(server, tmp_path, status, code, expected):
    _, reply = server
    reply.update(status=status, body={"error": {"message": "no", "code": code, "type": code}})
    client = TestClient(create_app(str(tmp_path)))
    r = client.post("/api/books", data={"text": book_text()})
    assert r.status_code == 502 and expected in r.json()["detail"]


def test_which_key_is_used(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert llm.key_name() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert llm.key_name() == "ANTHROPIC_API_KEY"
    monkeypatch.setenv("OPENAI_API_KEY", "b")
    assert llm.key_name() == "OPENAI_API_KEY"
