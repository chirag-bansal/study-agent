"""The tests replace the model with a scripted one, so they need no API key."""
import re

import pytest
from fastapi.testclient import TestClient

from study_agent import llm
from study_agent.api import create_app
from study_agent.schemas import ContentsPage, Notes, Outline, QuestionSet, Review, SectionNames

TOPICS = ("Chloroplasts", "Calvin cycle")


def book_text(chapters=2):
    """A book with a contents page, page headers and prose that mentions chapters."""
    contents = "Contents\n" + "\n".join(f"Chapter {i}: Part {i} .... {i}0" for i in range(1, chapters + 1))
    preface = "\nPreface\n" + "Thank you for reading. " * 40
    body = "".join(
        f"\nChapter {i}\nPart {i}\n" + f"Fact about part {i}.\n" * 60 + f"Chapter {i}\n" + f"More on part {i}.\n" * 60
        + "Chapter 2 explains this again.\n" + "The end of it.\n" * 5 for i in range(1, chapters + 1))
    return contents + preface + body


class FakeModel:
    def __init__(self):
        self.calls = []
        self.contents = []  # replies to give when asked to read a contents page
        self.reject_first = False  # the reviewer rejects question 0 of the first batch
        self.reject_all = False
        self.fail_on = None  # raise when this schema is asked for

    def ask(self, schema, prompt):
        self.calls.append(schema.__name__)
        if self.fail_on is schema:
            raise ValueError("model down")
        if schema is SectionNames:
            return SectionNames(sections=[
                {"index": int(i), "label": "", "title": t, "is_chapter": True}
                for i, t in re.findall(r"^(\d+)\. (.*?) \| opening:", prompt, re.M)])
        if schema is ContentsPage:
            return self.contents.pop(0) if self.contents else ContentsPage(found=False, entries=[], continues=False)
        if schema is Notes:
            return Notes(points=["a point"], terms=[])
        if schema is Outline:
            return Outline(title="T", gist="Light becomes glucose.", topics=[
                {"name": n, "points": [f"About {n}."], "terms": [{"term": "Stroma", "definition": "A fluid."}]}
                for n in TOPICS])
        if schema is QuestionSet:
            made = len(self.calls)
            wanted = re.findall(r"- topic (\d+), .*?: (\d+) question", prompt)
            topics = [int(t) for t, count in wanted for _ in range(int(count))]
            return QuestionSet(questions=[
                {"topic": t, "question": f"Question {made}-{i}?",
                 "correct": "Right", "wrong": ["W1", "W2", "W3"], "why": "Because."}
                for i, t in enumerate(topics)])
        if schema is Review:
            count = len(re.findall(r"^\d+\. Question", prompt, re.M))
            bad = self.reject_first and self.calls.count("Review") == 1
            return Review(verdicts=[
                {"index": i, "ok": not (self.reject_all or bad and i == 0), "problem": ""} for i in range(count)])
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
