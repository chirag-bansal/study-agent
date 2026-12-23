"""HTTP layer. Each quiz is one LangGraph thread, and the quiz id is its thread id."""
import io
import logging
import os
import sqlite3
import threading
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field
from pypdf import PdfReader

from . import coach, ingest, quiz
from .store import Store

load_dotenv()
log = logging.getLogger("study_agent")
MAX_TEXT, MAX_FILE = 120_000, 30_000_000


class NewChapter(BaseModel):
    text: str = Field(min_length=200, max_length=MAX_TEXT)
    title: str = Field("", max_length=120)


class NewQuiz(BaseModel):
    n: int = Field(10, ge=1, le=20)
    focus: Literal["all", "weak"] = "all"
    written: bool = True


class Answer(BaseModel):
    number: int
    answer: str | None = Field(None, max_length=3000)


def create_app(data_dir: str | None = None) -> FastAPI:
    folder = Path(data_dir or os.getenv("STUDY_DATA") or "data")
    folder.mkdir(parents=True, exist_ok=True)
    store = Store(str(folder / "study.db"))
    saver = SqliteSaver(sqlite3.connect(folder / "checkpoints.db", check_same_thread=False))
    ingest_graph, quiz_graph = ingest.build(), quiz.build(store, saver)
    locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
    app = FastAPI(title="Study agent")

    @app.exception_handler(anthropic.APIError)
    def model_failed(_: Request, err: anthropic.APIError):
        log.warning("Model call failed: %s", err)
        if isinstance(err, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
            detail = "The API key was refused. Check ANTHROPIC_API_KEY in your .env file."
        elif isinstance(err, anthropic.RateLimitError):
            detail = "The API rate limit was reached. Wait a minute, then try again."
        else:
            detail = "The model call failed. Please try again."
        return JSONResponse({"detail": detail}, 502)

    def config(qid: str) -> dict:
        return {"configurable": {"thread_id": qid}}

    def chapter_or_404(cid: str) -> dict:
        c = store.chapter(cid)
        if not c:
            raise HTTPException(404, "Chapter not found.")
        return c

    def public(c: dict) -> dict:
        return {k: v for k, v in c.items() if k not in ("text", "asked")}

    def quiz_view(qid: str) -> dict:
        """What the page may see. Correct answers stay on the server until graded."""
        s = quiz_graph.get_state(config(qid))
        v = s.values
        waiting = [i.value for t in s.tasks for i in t.interrupts]
        return {"id": qid, "chapter_id": v["chapter_id"], "number": v["number"], "total": len(v["questions"]),
                "question": waiting[0] if waiting else None, "results": v.get("results", []), "done": not s.next}

    @app.get("/api/chapters")
    def list_chapters():
        return [public(c) for c in store.chapters()]

    @app.post("/api/chapters", status_code=201)
    def add_chapter(body: NewChapter):
        out = ingest_graph.invoke({"text": body.text})["outline"]
        cid = store.add_chapter(body.title.strip() or out["title"], out["gist"], out["topics"], body.text)
        return public(store.chapter(cid))

    @app.get("/api/chapters/{cid}")
    def get_chapter(cid: str):
        return public(chapter_or_404(cid))

    @app.delete("/api/chapters/{cid}", status_code=204)
    def delete_chapter(cid: str):
        chapter_or_404(cid)
        for qid in store.delete_chapter(cid):
            saver.delete_thread(qid)

    @app.post("/api/chapters/{cid}/topics/{topic}/explain")
    def explain(cid: str, topic: int):
        c = chapter_or_404(cid)
        if not 0 <= topic < len(c["topics"]):
            raise HTTPException(404, "Topic not found.")
        return {"text": coach.explain(c, topic)}

    @app.post("/api/extract")
    def extract(file: UploadFile):
        """Get the text out of a PDF, .txt or .md file."""
        raw, name = file.file.read(MAX_FILE + 1), (file.filename or "").lower()
        if len(raw) > MAX_FILE:
            raise HTTPException(413, "That file is over 30 MB.")
        if name.endswith(".pdf"):
            try:
                text = "\n\n".join(p.extract_text() for p in PdfReader(io.BytesIO(raw)).pages).strip()
            except Exception as err:
                raise HTTPException(422, "That PDF could not be read.") from err
            if len(text) < 200:
                raise HTTPException(422, "This PDF looks scanned, so it has no text to read.")
        elif name.endswith((".txt", ".md")):
            text = raw.decode("utf-8", errors="replace").strip()
        else:
            raise HTTPException(415, "Choose a PDF, .txt or .md file.")
        return {"text": text[:MAX_TEXT], "cut": len(text) > MAX_TEXT}

    @app.post("/api/chapters/{cid}/quizzes", status_code=201)
    def start_quiz(cid: str, body: NewQuiz):
        chapter_or_404(cid)
        qid = uuid.uuid4().hex
        # Runs until the first question, where the graph pauses.
        quiz_graph.invoke({"quiz_id": qid, "chapter_id": cid, **body.model_dump()}, config(qid))
        store.add_quiz(qid, cid)
        return quiz_view(qid)

    def quiz_or_404(qid: str) -> None:
        if not store.quiz_chapter(qid):
            raise HTTPException(404, "Quiz not found.")

    @app.get("/api/quizzes/{qid}")
    def get_quiz(qid: str):
        quiz_or_404(qid)
        return quiz_view(qid)

    @app.post("/api/quizzes/{qid}/answer")
    def answer(qid: str, body: Answer):
        quiz_or_404(qid)
        with locks[qid]:  # a double click must not answer two questions
            s = quiz_graph.get_state(config(qid))
            if not s.next or s.values["number"] != body.number:
                raise HTTPException(409, "That question was already answered.")
            if s.next == ("grade",):  # grading failed last time: put the new answer in and carry on
                quiz_graph.update_state(config(qid), {"answer": body.answer, "stop": False}, as_node="ask")
                quiz_graph.invoke(None, config(qid))
            else:
                quiz_graph.invoke(Command(resume={"answer": body.answer}), config(qid))
            return quiz_view(qid)

    @app.post("/api/quizzes/{qid}/stop")
    def stop(qid: str):
        quiz_or_404(qid)
        with locks[qid]:
            s = quiz_graph.get_state(config(qid))
            if s.next == ("grade",):
                quiz_graph.update_state(config(qid), {"stop": True}, as_node="ask")
                quiz_graph.invoke(None, config(qid))
            elif s.next:
                quiz_graph.invoke(Command(resume={"stop": True}), config(qid))
            return quiz_view(qid)

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app
