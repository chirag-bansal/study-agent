"""Chapters, quizzes and answers in SQLite."""
import json
import sqlite3
import threading
import time
import uuid

from .mastery import strength

TABLES = """
CREATE TABLE IF NOT EXISTS chapters (
    id TEXT PRIMARY KEY, title TEXT, gist TEXT, topics TEXT, text TEXT, created REAL);
CREATE TABLE IF NOT EXISTS quizzes (
    id TEXT PRIMARY KEY, chapter_id TEXT REFERENCES chapters(id) ON DELETE CASCADE,
    done INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS answers (
    quiz_id TEXT REFERENCES quizzes(id) ON DELETE CASCADE, number INTEGER,
    chapter_id TEXT, topic INTEGER, score REAL, question TEXT, given TEXT,
    correct TEXT, why TEXT, created REAL, PRIMARY KEY (quiz_id, number));
"""


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(TABLES)

    def _write(self, sql: str, args: tuple) -> None:
        with self.lock, self.db:
            self.db.execute(sql, args)

    def _read(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def add_chapter(self, title: str, gist: str, topics: list[dict], text: str) -> str:
        cid = uuid.uuid4().hex[:12]
        self._write(
            "INSERT INTO chapters VALUES (?,?,?,?,?,?)",
            (cid, title, gist, json.dumps(topics), text, time.time()),
        )
        return cid

    def chapter(self, cid: str) -> dict | None:
        """A chapter with its strengths and recent mistakes per topic."""
        rows = self._read("SELECT * FROM chapters WHERE id = ?", (cid,))
        if not rows:
            return None
        c = dict(rows[0]) | {"topics": json.loads(rows[0]["topics"])}
        answers = [dict(a) for a in self._read("SELECT * FROM answers WHERE chapter_id = ? ORDER BY created", (cid,))]
        c["asked"] = [a["question"] for a in answers]
        c["strengths"], c["missed"] = [], []
        for i in range(len(c["topics"])):
            mine = [a for a in answers if a["topic"] == i]
            c["strengths"].append(strength([a["score"] for a in mine]))
            c["missed"].append([
                {k: a[k] for k in ("question", "given", "correct")} for a in mine if a["score"] < 1
            ][-5:][::-1])
        still_open = self._read(
            "SELECT id FROM quizzes WHERE chapter_id = ? AND done = 0 ORDER BY created DESC LIMIT 1", (cid,))
        c["open_quiz"] = still_open[0]["id"] if still_open else None
        return c

    def chapters(self) -> list[dict]:
        return [self.chapter(r["id"]) for r in self._read("SELECT id FROM chapters ORDER BY created DESC")]

    def delete_chapter(self, cid: str) -> list[str]:
        """Delete a chapter and everything under it. Returns its quiz ids."""
        quizzes = [r["id"] for r in self._read("SELECT id FROM quizzes WHERE chapter_id = ?", (cid,))]
        self._write("DELETE FROM chapters WHERE id = ?", (cid,))
        return quizzes

    def add_quiz(self, qid: str, cid: str) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE quizzes SET done = 1 WHERE chapter_id = ?", (cid,))
            self.db.execute("INSERT INTO quizzes VALUES (?,?,0,?)", (qid, cid, time.time()))

    def quiz_chapter(self, qid: str) -> str | None:
        rows = self._read("SELECT chapter_id FROM quizzes WHERE id = ?", (qid,))
        return rows[0]["chapter_id"] if rows else None

    def finish_quiz(self, qid: str) -> None:
        self._write("UPDATE quizzes SET done = 1 WHERE id = ?", (qid,))

    def add_answer(self, qid: str, number: int, cid: str, a: dict) -> None:
        # Keyed on quiz and question number, so a replayed graph step can't count twice.
        self._write(
            "INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?,?,?,?,?,?)",
            (qid, number, cid, a["topic"], a["score"], a["question"], a["given"], a["correct"], a["why"], time.time()),
        )
