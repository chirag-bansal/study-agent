"""The tests replace the model with a scripted one, so they need no API key."""
import re

import pytest
from fastapi.testclient import TestClient

from study_agent import llm
from study_agent.api import create_app
from study_agent.schemas import Grade, Notes, Outline, QuestionSet, Review

CHAPTER = "Plants turn light into chemical energy. " * 20


class FakeModel:
    def __init__(self):
        self.calls = []
        self.reject_first = False  # the reviewer rejects question 0 of the first batch
        self.fail_on = None  # raise when this schema is asked for

    def ask(self, schema, prompt):
        self.calls.append(schema.__name__)
        if self.fail_on is schema:
            raise ValueError("model down")
        if schema is Notes:
            return Notes(points=["a point"], terms=[])
        if schema is Outline:
            return Outline(title="Photosynthesis", gist="Light becomes glucose.", topics=[
                {"name": n, "points": [f"About {n}."], "terms": [{"term": "Stroma", "definition": "A fluid."}]}
                for n in ("Chloroplasts", "Light reactions", "Calvin cycle")])
        if schema is QuestionSet:
            made = len(self.calls)
            wanted = re.findall(r"- topic (\d+), .*?: (\d+) question", prompt)
            topics = [int(t) for t, count in wanted for _ in range(int(count))]
            written = "'written'" in prompt
            return QuestionSet(questions=[
                {"topic": t, "kind": "written" if written and i == 0 else "mcq", "question": f"Question {made}-{i}?",
                 "correct": "Right", "wrong": [] if written and i == 0 else ["W1", "W2", "W3"], "why": "Because."}
                for i, t in enumerate(topics)])
        if schema is Review:
            count = len(re.findall(r"^\d+\. Question", prompt, re.M))
            bad = self.reject_first and self.calls.count("Review") == 1
            return Review(verdicts=[
                {"index": i, "ok": not (bad and i == 0), "problem": "Unclear" if bad and i == 0 else ""} for i in range(count)])
        if schema is Grade:
            return Grade(verdict="partly", note="You missed a step.")
        raise AssertionError(schema)


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(llm, "ask", fake.ask)
    monkeypatch.setattr(llm, "write", lambda prompt: "Think of a kitchen.")
    return fake


@pytest.fixture
def client(model, tmp_path):
    return TestClient(create_app(str(tmp_path)), raise_server_exceptions=False)


@pytest.fixture
def chapter(client):
    return client.post("/api/chapters", json={"text": CHAPTER}).json()
