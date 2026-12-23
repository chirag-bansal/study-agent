from fastapi.testclient import TestClient

from study_agent import ingest
from study_agent.api import create_app
from study_agent.schemas import Grade


def start(client, chapter, **options):
    r = client.post(f"/api/chapters/{chapter['id']}/quizzes", json={"n": 3, "written": False, **options})
    assert r.status_code == 201, r.text
    return r.json()


def answer(client, quiz, text):
    return client.post(f"/api/quizzes/{quiz['id']}/answer", json={"number": quiz["number"], "answer": text})


def test_short_chapter_skips_the_parallel_readers(client, chapter, model):
    assert model.calls == ["Outline"]
    assert len(chapter["topics"]) == 3


def test_long_chapter_is_read_in_parts_with_nothing_lost(model):
    text = "x" * 40_000 + "\n" + "A line.\n" * 1000
    out = ingest.build().invoke({"text": text})
    assert "".join(out["parts"]).replace("\n", "") == text.replace("\n", "")
    assert all(len(p) <= ingest.PART + 1 for p in out["parts"])
    assert model.calls.count("Notes") == len(out["parts"]) > 1


def test_full_quiz_updates_strengths(client, chapter):
    quiz = start(client, chapter)
    assert "correct" not in quiz["question"]  # the page can't peek
    while not quiz["done"]:
        quiz = answer(client, quiz, "Right" if quiz["question"]["topic"] == 0 else "W1").json()
    assert [r["score"] for r in quiz["results"]] == [1, 0, 0]
    c = client.get(f"/api/chapters/{chapter['id']}").json()
    assert [s["percent"] for s in c["strengths"]] == [100, 0, 0]
    assert c["missed"][1][0]["given"] == "W1" and c["open_quiz"] is None


def test_rejected_question_is_rewritten(client, chapter, model):
    model.reject_first = True
    assert start(client, chapter)["total"] == 3
    assert model.calls.count("QuestionSet") == 2


def test_quiz_survives_a_restart(client, chapter, tmp_path):
    quiz = answer(client, start(client, chapter), "Right").json()
    restarted = TestClient(create_app(str(tmp_path)))
    assert restarted.get(f"/api/quizzes/{quiz['id']}").json() == quiz
    assert answer(restarted, quiz, "Right").json()["number"] == 2


def test_same_question_cannot_be_answered_twice(client, chapter):
    quiz = start(client, chapter)
    assert answer(client, quiz, "Right").status_code == 200
    assert answer(client, quiz, "Right").status_code == 409


def test_failed_grading_can_be_retried(client, chapter, model):
    quiz = start(client, chapter, written=True)
    model.fail_on = Grade
    assert answer(client, quiz, "first try").status_code == 500
    model.fail_on = None
    after = answer(client, quiz, "second try").json()
    assert [(r["given"], r["score"]) for r in after["results"]] == [("second try", 0.5)]


def test_stop_and_delete(client, chapter):
    quiz = start(client, chapter)
    assert client.post(f"/api/quizzes/{quiz['id']}/stop").json()["done"]
    assert client.delete(f"/api/chapters/{chapter['id']}").status_code == 204
    assert client.get("/api/chapters").json() == []
    assert client.get(f"/api/quizzes/{quiz['id']}").status_code == 404


def test_extract_rejects_other_files(client):
    ok = client.post("/api/extract", files={"file": ("a.txt", b"hello")})
    assert ok.json() == {"text": "hello", "cut": False}
    assert client.post("/api/extract", files={"file": ("a.exe", b"x")}).status_code == 415
    assert client.post("/api/extract", files={"file": ("a.pdf", b"x")}).status_code == 422
