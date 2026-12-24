import threading
import time

import pytest
from conftest import book_text
from fastapi.testclient import TestClient

from study_agent import ingest, llm
from study_agent.api import create_app
from study_agent.schemas import Grade, Outline, QuestionSet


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


def test_failed_grading_asks_the_same_question_again(client, model, monkeypatch):
    def written(schema, prompt):
        out = model.ask(schema, prompt)
        for q in out.questions if schema is QuestionSet else []:
            q.kind, q.wrong = "written", []
        return out

    monkeypatch.setattr(llm, "ask", written)
    first = reply(client, begin(client)).json()
    model.fail_on = Grade
    again = reply(client, first, "first try").json()
    assert again["step"]["problem"] and again["step"]["question"] == first["step"]["question"]
    model.fail_on = None
    step = reply(client, again, "second try").json()["step"]
    assert (step["number"], step["problem"]) == (2, "")  # one answer counted, not two
    assert (step["last"]["given"], step["last"]["score"]) == ("second try", 0.5)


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
