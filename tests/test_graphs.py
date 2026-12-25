import sqlite3
import threading
import time

import pytest
from conftest import book_text
from fastapi.testclient import TestClient

from study_agent import ingest, llm, quiz
from study_agent.api import create_app
from study_agent.schemas import Outline, QuestionSet
from study_agent.store import Store


def upload(client, chapters=2):
    r = client.post("/api/books", files={"file": ("My_book.txt", book_text(chapters).encode())})
    assert r.status_code == 201, r.text
    return r.json()


def begin(client, chapters=2):
    book = upload(client, chapters)
    r = client.post(f"/api/books/{book['id']}/start", json={"chapters": [c["id"] for c in book["chapters"] if c["study"]]})
    assert r.status_code == 200, r.text
    return r.json()


def reply(client, book, answer=None):
    return client.post(f"/api/books/{book['id']}/reply", json={"step": book["step"]["id"], "answer": answer})


def play(client, book, answers, until=None):
    """Answer with `answers(step)` until the book ends or `until(step)` is true. Returns the steps seen."""
    seen = []
    while book["state"] == "waiting" and not (until and until(book["step"])):
        s = book["step"]
        seen.append((s["type"], s.get("kind"), s["topic"] if s["type"] != "report" else None))
        r = reply(client, book, answers(s) if s["type"] == "question" else None)
        assert r.status_code == 200, r.text
        book = r.json()
        assert len(seen) < 200
    return book, seen


def test_perfect_student_goes_straight_through(client):
    book, seen = play(client, begin(client), lambda s: "Right")
    lesson = lambda t: [("lesson", None, t)] + [("question", "practice", t)] * 3 + [("report", "practice", None)]
    final = [("question", "final", 0)] * 3 + [("question", "final", 1)] * 3 + [("report", "final", None)]
    assert seen == (lesson(0) + lesson(1) + final) * 2
    assert book["state"] == "finished"
    assert [(c["status"], c["grade"], c["scores"]) for c in book["chapters"] if c["study"]] == [("passed", 100, [100, 100])] * 2


def test_weakest_topic_is_reviewed_until_it_reaches_80(client):
    tries = {"n": 0}

    def answers(s):
        if s["kind"] == "final":  # topic 0 gets 67%, topic 1 gets 0%
            return "Right" if s["topic"] == 0 and s["number"] != 1 else "W1"
        if s["kind"] == "retry" and s["topic"] == 1:
            tries["n"] += 1
            return "Right" if tries["n"] > 2 else "W1"  # first retry 60%, second 100%
        return "Right"

    book = begin(client, 1)
    book, _ = play(client, book, answers, lambda s: s["type"] == "report" and s["kind"] == "final")
    assert (book["step"]["scores"], book["step"]["score"], book["step"]["letter"]) == ([67, 0], 33, "F")
    book, seen = play(client, book, answers)
    reviews = [s for s in seen if s[0] == "review"]
    assert reviews == [("review", None, 1), ("review", None, 1), ("review", None, 0)]
    chapter = book["chapters"][-1]
    assert chapter["status"] == "passed" and chapter["scores"] == [100, 100]
    assert chapter["grade"] == 33  # the first chapter quiz grade is kept


def test_next_chapter_is_not_read_until_this_one_is_passed(client, model):
    book, _ = play(client, begin(client), lambda s: "Right", lambda s: s["type"] == "report" and s["kind"] == "final")
    assert model.calls.count("Outline") == 1
    assert [c["status"] for c in book["chapters"] if c["study"]] == ["current", "waiting"]
    assert reply(client, book).json()["step"]["type"] == "lesson"
    assert model.calls.count("Outline") == 2


def test_correct_answer_is_sent_only_after_grading(client):
    book = reply(client, begin(client)).json()
    assert not {"correct", "why"} & set(book["step"])
    assert reply(client, book, "W1").json()["step"]["last"]["correct"] == "Right"


def test_progress_survives_a_restart(client, tmp_path):
    book = reply(client, reply(client, begin(client)).json(), "Right").json()
    restarted = TestClient(create_app(str(tmp_path)))
    assert restarted.get(f"/api/books/{book['id']}").json() == book
    assert reply(restarted, book, "Right").json()["step"]["number"] == 3


def test_same_step_cannot_be_answered_twice(client):
    book = reply(client, begin(client)).json()
    assert reply(client, book, "Right").status_code == 200
    assert reply(client, book, "Right").status_code == 409


@pytest.mark.parametrize("schema", [Outline, QuestionSet])
def test_failed_run_can_be_retried(client, model, schema):
    book = upload(client)
    url = f"/api/books/{book['id']}"
    model.fail_on = schema
    r = client.post(url + "/start", json={"chapters": [c["id"] for c in book["chapters"] if c["study"]]})
    if schema is QuestionSet:
        r = reply(client, r.json())
    assert r.status_code == 500
    assert client.get(url).json()["state"] == "stopped"
    model.fail_on = None
    step = client.post(url + "/retry").json()["step"]
    assert step["type"] == ("lesson" if schema is Outline else "question")
    assert not step.get("last")


def test_written_questions_from_an_older_version_are_dropped_unscored(client, monkeypatch):
    # The older version saved written questions with no options.
    monkeypatch.setattr(quiz.random, "sample", lambda options, k: [])
    book = reply(client, begin(client)).json()
    monkeypatch.undo()
    book = reply(client, book).json()
    assert (book["step"]["type"], book["step"]["total"]) == ("report", 0)
    assert reply(client, book).json()["step"]["type"] == "lesson"


def test_question_without_four_different_options_is_replaced(client, model, monkeypatch):
    def repeated(schema, prompt):
        out = model.ask(schema, prompt)
        if schema is QuestionSet and model.calls.count("QuestionSet") == 1:
            out.questions[0].wrong = ["Right", "W1", "W2"]
        return out

    monkeypatch.setattr(llm, "ask", repeated)
    book = reply(client, begin(client)).json()
    assert book["step"]["total"] == 3 and len(book["step"]["options"]) == 4
    assert model.calls.count("QuestionSet") == 2


def test_rejected_question_is_rewritten(client, model):
    model.reject_first = True
    assert reply(client, begin(client)).json()["step"]["total"] == 3
    assert model.calls.count("QuestionSet") == 2


def test_quiz_with_no_usable_questions_does_not_trap_or_pass_the_student(client, model):
    model.reject_all = True
    book, _ = play(client, begin(client), None, lambda s: s["type"] == "review")
    assert book["step"]["score"] is None
    model.reject_all = False
    assert play(client, book, lambda s: "Right")[0]["state"] == "finished"


def test_page_can_see_that_a_step_is_running(client, monkeypatch, model):
    book, gate = begin(client), threading.Event()
    monkeypatch.setattr(llm, "ask", lambda *a: (gate.wait(5), model.ask(*a))[1])
    t = threading.Thread(target=reply, args=(client, book))
    t.start()
    time.sleep(0.3)
    assert client.get(f"/api/books/{book['id']}").json()["state"] == "working"
    assert reply(client, book).status_code == 409
    gate.set()
    t.join()
    assert client.get(f"/api/books/{book['id']}").json()["step"]["type"] == "question"


def go_to(client, book, number):
    chapters = [c for c in book["chapters"] if c["study"]]
    r = client.post(f"/api/books/{book['id']}/jump", json={"chapter": chapters[number]["id"]})
    assert r.status_code == 200, r.text
    return r.json()


def studied(book, key):
    return [c[key] for c in book["chapters"] if c["study"]]


def test_skip_ahead_from_the_middle_of_a_question(client):
    book = reply(client, begin(client, 3)).json()
    book = reply(client, book, "Right").json()
    book = go_to(client, book, 2)
    assert book["step"]["type"] == "lesson"
    assert studied(book, "status") == ["left", "waiting", "current"]
    book, seen = play(client, book, lambda s: "Right")  # old answers don't leak into the new chapter
    assert [s for s in seen if s[0] == "question"][:3] == [("question", "practice", 0)] * 3
    assert book["state"] == "finished"
    assert studied(book, "status") == ["left", "waiting", "passed"]
    assert studied(book, "level") == [None, None, 100]


def test_going_back_picks_up_where_you_left_off(client):
    report = lambda kind: lambda s: s["type"] == "report" and s["kind"] == kind
    # Leave after practising one topic: 1 of 2 topics known.
    book, _ = play(client, begin(client, 3), lambda s: "Right", report("practice"))
    book = go_to(client, book, 1)
    assert studied(book, "level")[0] == 50
    # Leave the second chapter after failing its quiz.
    book, _ = play(client, book, lambda s: "W1" if s["kind"] == "final" and s["topic"] else "Right", report("final"))
    book = go_to(client, book, 0)
    assert (book["step"]["type"], book["step"]["topic"]) == ("lesson", 1)
    assert studied(book, "level")[1] == 50
    book = go_to(client, book, 1)
    assert (book["step"]["type"], book["step"]["topic"]) == ("review", 1)
    # Practise everything in the first chapter, then leave: its quiz comes next.
    book, _ = play(client, go_to(client, book, 0), lambda s: "Right", report("practice"))
    book = go_to(client, go_to(client, book, 2), 0)
    assert (book["step"]["type"], book["step"]["kind"]) == ("question", "final")


def test_passed_chapters_are_not_repeated_but_can_be_reopened(client):
    book, _ = play(client, go_to(client, begin(client, 2), 1), lambda s: "Right")
    assert book["state"] == "finished"
    book, seen = play(client, go_to(client, book, 0), lambda s: "Right")
    assert book["state"] == "finished" and len([s for s in seen if s == ("report", "final", None)]) == 1
    book = go_to(client, book, 0)
    assert (book["step"]["type"], book["step"]["topic"]) == ("lesson", 0)
    assert studied(go_to(client, book, 1), "status") == ["passed", "current"]


def test_failed_jump_can_be_retried(client, model):
    book = begin(client, 2)
    model.fail_on = Outline
    url = f"/api/books/{book['id']}"
    assert client.post(url + "/jump", json={"chapter": book["chapters"][-1]["id"]}).status_code == 500
    model.fail_on = None
    assert client.get(url).json()["state"] == "stopped"
    book = client.post(url + "/retry").json()
    assert book["step"]["type"] == "lesson" and studied(book, "status") == ["left", "current"]


def test_cannot_jump_to_a_chapter_that_was_not_picked(client):
    book = begin(client)
    r = client.post(f"/api/books/{book['id']}/jump", json={"chapter": book["chapters"][0]["id"]})
    assert r.status_code == 422


def test_answered_questions_can_be_looked_back_at(client):
    book = reply(client, begin(client)).json()
    chapters = [c["id"] for c in book["chapters"] if c["study"]]
    url = f"/api/books/{book['id']}/chapters/{chapters[0]}/answers"
    assert client.get(url).json() == []  # the question on screen isn't given away
    first = book["step"]
    book = reply(client, reply(client, book, "W1").json()).json()
    wrong, unknown = client.get(url).json()
    assert (wrong["question"], wrong["options"]) == (first["question"], first["options"])
    assert (wrong["given"], wrong["correct"], wrong["why"], wrong["kind"]) == ("W1", "Right", "Because.", "practice")
    assert unknown["given"] == "I don't know"
    assert [c["answered"] for c in book["chapters"] if c["study"]] == [2, 0]
    assert reply(client, book, "Right").status_code == 200  # looking back doesn't disturb the quiz
    play(client, go_to(client, book, 1), lambda s: "Right")
    assert len(client.get(url).json()) == 3  # still there after moving on
    assert client.get(url.replace(chapters[0], "nope")).status_code == 404


def test_books_from_older_versions_still_open(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE books (id TEXT PRIMARY KEY, title TEXT, started INTEGER DEFAULT 0, created REAL);
        CREATE TABLE chapters (id TEXT PRIMARY KEY, book_id TEXT, number INTEGER, title TEXT, text TEXT, study INTEGER,
            status TEXT, gist TEXT, topics TEXT, scores TEXT, grade INTEGER);
        CREATE TABLE answers (key TEXT PRIMARY KEY, chapter_id TEXT, topic INTEGER, score REAL, question TEXT,
            given TEXT, correct TEXT, created REAL);
        INSERT INTO books VALUES ('b', 'Old', 1, 0);
        INSERT INTO chapters VALUES ('c', 'b', 0, 'One', 'text', 1, 'current', 'gist', '[{"name": "A"}]', '[70]', 70);
        INSERT INTO answers VALUES ('q-0', 'c', 0, 0.5, 'Why?', 'Because', 'Since', 0);
    """)
    store = Store(path)
    chapter = store.book("b")["chapters"][0]
    assert (chapter["level"], chapter["practice"], chapter["answered"]) == (70, [None], 1)
    assert store.answers("c")[0] | {"options": [], "why": ""} == store.answers("c")[0]


def test_long_chapter_is_read_in_parts_with_nothing_lost(model):
    text = "x" * 40_000 + "\n" + "A line.\n" * 1000
    out = ingest.build().invoke({"text": text})
    assert "".join(out["parts"]).replace("\n", "") == text.replace("\n", "")
    assert model.calls.count("Notes") == len(out["parts"]) > 1


def test_delete_and_bad_input(client):
    book = begin(client)
    assert client.delete(f"/api/books/{book['id']}").status_code == 204
    assert client.get("/api/books").json() == []
    assert client.get(f"/api/books/{book['id']}").status_code == 404
    assert client.post("/api/books", data={"text": "short"}).status_code == 422
    assert client.post("/api/books", files={"file": ("a.exe", b"x")}).status_code == 422
    pasted = client.post("/api/books", data={"text": "Some notes here. " * 30, "title": "Mine"}).json()
    assert [c["title"] for c in pasted["chapters"]] == ["Mine"]
