"""Books, chapters and answers in SQLite."""
import json
import sqlite3
import threading
import time
import uuid

from .mastery import level

TABLES = """
CREATE TABLE IF NOT EXISTS books (id TEXT PRIMARY KEY, title TEXT, started INTEGER DEFAULT 0, created REAL);
CREATE TABLE IF NOT EXISTS chapters (
    id TEXT PRIMARY KEY, book_id TEXT REFERENCES books(id) ON DELETE CASCADE, number INTEGER,
    title TEXT, text TEXT, study INTEGER, status TEXT DEFAULT 'waiting',
    gist TEXT DEFAULT '', topics TEXT DEFAULT '[]', scores TEXT DEFAULT '[]', grade INTEGER,
    practice TEXT DEFAULT '[]');
CREATE TABLE IF NOT EXISTS answers (
    key TEXT PRIMARY KEY, chapter_id TEXT REFERENCES chapters(id) ON DELETE CASCADE,
    topic INTEGER, score REAL, question TEXT, given TEXT, correct TEXT, created REAL,
    options TEXT DEFAULT '[]', why TEXT DEFAULT '', kind TEXT DEFAULT '');
"""
ADDED = {  # columns that databases made by older versions don't have
    "chapters": {"practice": "TEXT DEFAULT '[]'"},
    "answers": {"options": "TEXT DEFAULT '[]'", "why": "TEXT DEFAULT ''", "kind": "TEXT DEFAULT ''"},
}


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(TABLES)
        for table, columns in ADDED.items():
            present = {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}
            for name, kind in columns.items():
                if name not in present:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")

    def _write(self, sql: str, args: tuple) -> None:
        with self.lock, self.db:
            self.db.execute(sql, args)

    def _read(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    @staticmethod
    def _unpack(c: dict) -> dict:
        """Turn a chapter's JSON columns into lists, with one score per topic."""
        c["topics"] = json.loads(c["topics"])
        for key in ("scores", "practice"):
            c[key] = json.loads(c[key]) or [None] * len(c["topics"])
        c["level"] = level(c["scores"], c["practice"])
        return c

    # Books

    def add_book(self, title: str, chapters: list[dict]) -> str:
        bid = uuid.uuid4().hex[:12]
        with self.lock, self.db:
            self.db.execute("INSERT INTO books (id, title, created) VALUES (?,?,?)", (bid, title, time.time()))
            self.db.executemany(
                "INSERT INTO chapters (id, book_id, number, title, text, study) VALUES (?,?,?,?,?,?)",
                [(uuid.uuid4().hex[:12], bid, i, c["title"], c["text"], c["study"]) for i, c in enumerate(chapters)])
        return bid

    def books(self) -> list[str]:
        return [r["id"] for r in self._read("SELECT id FROM books ORDER BY created DESC")]

    def book(self, bid: str) -> dict | None:
        """A book and its chapters, without the chapter texts."""
        rows = self._read("SELECT * FROM books WHERE id = ?", (bid,))
        if not rows:
            return None
        chapters = self._read(
            "SELECT id, title, study, status, topics, scores, practice, grade, length(text) AS size, "
            "(SELECT count(*) FROM answers WHERE chapter_id = chapters.id) AS answered FROM chapters WHERE book_id = ? ORDER BY number", (bid,))
        for c in chapters:
            self._unpack(c)
            c["topics"] = [t["name"] for t in c["topics"]]
        return rows[0] | {"chapters": chapters}

    def start_book(self, bid: str, chapter_ids: list[str]) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE chapters SET study = 0 WHERE book_id = ?", (bid,))
            self.db.executemany("UPDATE chapters SET study = 1 WHERE book_id = ? AND id = ?", [(bid, c) for c in chapter_ids])
            self.db.execute("UPDATE books SET started = 1 WHERE id = ?", (bid,))

    def delete_book(self, bid: str) -> None:
        self._write("DELETE FROM books WHERE id = ?", (bid,))

    # Chapters

    def chapter(self, cid: str) -> dict:
        return self._unpack(self._read("SELECT * FROM chapters WHERE id = ?", (cid,))[0])

    def set_status(self, cid: str, status: str) -> None:
        self._write("UPDATE chapters SET status = ? WHERE id = ?", (status, cid))

    def save_summary(self, cid: str, gist: str, topics: list[dict]) -> None:
        self._write("UPDATE chapters SET gist = ?, topics = ? WHERE id = ?",
                    (gist, json.dumps(topics), cid))

    def set_scores(self, cid: str, new: dict[int, int], practice: bool = False) -> None:
        column = "practice" if practice else "scores"
        scores = self.chapter(cid)[column]
        for topic, score in new.items():
            scores[topic] = score
        self._write(f"UPDATE chapters SET {column} = ? WHERE id = ?", (json.dumps(scores), cid))

    def set_grade(self, cid: str, grade: int) -> None:
        self._write("UPDATE chapters SET grade = ? WHERE id = ?", (grade, cid))

    # Answers

    def add_answer(self, key: str, cid: str, kind: str, r: dict) -> None:
        # Keyed on the question, so a replayed graph step can't save it twice.
        self._write("INSERT OR REPLACE INTO answers (key, chapter_id, topic, score, question, given, correct, created, "
                    "options, why, kind) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (key, cid, r["topic"], r["score"], r["question"], r["given"], r["correct"], time.time(),
                     json.dumps(r["options"]), r["why"], kind))

    def answers(self, cid: str) -> list[dict]:
        """Every question answered in a chapter, oldest first."""
        rows = self._read("SELECT topic, score, question, given, correct, options, why, kind FROM answers "
                          "WHERE chapter_id = ? ORDER BY created", (cid,))
        return [r | {"options": json.loads(r["options"])} for r in rows]

    def asked(self, cid: str) -> list[str]:
        return [r["question"] for r in self._read("SELECT question FROM answers WHERE chapter_id = ? ORDER BY created", (cid,))]

    def mistakes(self, cid: str, topic: int) -> list[dict]:
        return self._read("SELECT question, given, correct FROM answers WHERE chapter_id = ? AND topic = ? AND score < 1 "
                          "ORDER BY created DESC LIMIT 6", (cid, topic))
