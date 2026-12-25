"""HTTP layer. Each book is one LangGraph thread, and the book id is its thread id."""
import logging
import os
import sqlite3
import threading
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import books, contents, course, llm
from .store import Store

load_dotenv()
log = logging.getLogger("study_agent")
MAX_FILE = 100_000_000


class Start(BaseModel):
    chapters: list[str] = Field(min_length=1)


class Jump(BaseModel):
    chapter: str


class Reply(BaseModel):
    step: str
    answer: str | None = Field(None, max_length=3000)


def create_app(data_dir: str | None = None) -> FastAPI:
    folder = Path(data_dir or os.getenv("STUDY_DATA") or "data")
    folder.mkdir(parents=True, exist_ok=True)
    store = Store(str(folder / "books.db"))
    saver = SqliteSaver(sqlite3.connect(folder / "progress.db", check_same_thread=False))
    graph, find_chapters = course.build(store, saver), contents.build()
    locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
    app = FastAPI(title="Study agent")

    def model_failed(_: Request, err: Exception):
        log.warning("Model call failed: %s", err)
        return JSONResponse({"detail": llm.describe(err)}, 502)

    for error in llm.API_ERRORS:
        app.add_exception_handler(error, model_failed)

    def config(bid: str) -> dict:
        return {"configurable": {"thread_id": bid}, "recursion_limit": 200}

    def book_or_404(bid: str) -> dict:
        book = store.book(bid)
        if not book:
            raise HTTPException(404, "Book not found.")
        return book

    def waiting(bid: str):
        """The interrupt the graph is paused on, if any."""
        found = [i for t in graph.get_state(config(bid)).tasks for i in t.interrupts]
        return found[0] if found else None

    def view(bid: str) -> dict:
        """A book, plus the step the student is on."""
        book = book_or_404(bid)
        if not book["started"]:
            return book | {"state": "new"}
        if locks[bid].locked():
            return book | {"state": "working"}
        if pause := waiting(bid):
            return book | {"state": "waiting", "step": pause.value | {"id": pause.id}}
        # Paused with no question means the last run failed part-way.
        s = graph.get_state(config(bid))
        return book | {"state": "stopped" if s.next or not s.values else "finished"}

    def run(bid: str, make_input) -> dict:
        """Run the graph until it next needs the student. One run at a time per book."""
        if not locks[bid].acquire(blocking=False):
            raise HTTPException(409, "Still working on your last step.")
        try:
            graph.invoke(make_input(), config(bid))
        finally:
            locks[bid].release()
        return view(bid)

    def first_input(bid: str) -> dict:
        return {"chapters": [c["id"] for c in book_or_404(bid)["chapters"] if c["study"]], "position": 0}

    @app.get("/api/books")
    def list_books():
        return [store.book(b) for b in store.books()]

    @app.post("/api/books", status_code=201)
    def add_book(file: UploadFile | None = None, text: str = Form(""), title: str = Form("", max_length=120)):
        if file and file.filename:
            raw, name = file.file.read(MAX_FILE + 1), file.filename
            if len(raw) > MAX_FILE:
                raise HTTPException(413, "That file is over 100 MB.")
        else:
            raw, name = text.encode(), "Pasted text.txt"
        title = title.strip() or Path(name).stem.replace("_", " ")
        try:
            book = books.read(raw, name)
        except books.UnreadableBook as err:
            raise HTTPException(422, str(err)) from err
        if len(book.text.strip()) < 200:
            raise HTTPException(422, "Add a bit more text. A few paragraphs is the minimum.")
        found = find_chapters.invoke({"book": book})
        chapters = books.split(book.text, found["marks"])
        if len(chapters) == 1:
            chapters[0] |= {"title": title, "study": True}
        return view(store.add_book(title, chapters)) | {"lost": found["lost"]}

    @app.get("/api/books/{bid}")
    def get_book(bid: str):
        return view(bid)

    @app.get("/api/books/{bid}/chapters/{cid}/answers")
    def past_answers(bid: str, cid: str):
        """Questions already answered, to look back at. Unanswered ones are never included."""
        if cid not in [c["id"] for c in book_or_404(bid)["chapters"]]:
            raise HTTPException(404, "Chapter not found.")
        return store.answers(cid)

    @app.delete("/api/books/{bid}", status_code=204)
    def delete_book(bid: str):
        book_or_404(bid)
        if locks[bid].locked():
            raise HTTPException(409, "Still working on this book. Try again in a moment.")
        store.delete_book(bid)
        saver.delete_thread(bid)

    @app.post("/api/books/{bid}/start")
    def start(bid: str, body: Start):
        book = book_or_404(bid)
        if book["started"]:
            raise HTTPException(409, "You have already started this book.")
        if not {c["id"] for c in book["chapters"]} >= set(body.chapters):
            raise HTTPException(422, "Unknown chapter.")
        store.start_book(bid, body.chapters)
        return run(bid, lambda: first_input(bid))

    @app.post("/api/books/{bid}/reply")
    def reply(bid: str, body: Reply):
        book_or_404(bid)

        def answer():
            pause = waiting(bid)
            if not pause or pause.id != body.step:  # a double click must not answer two steps
                raise HTTPException(409, "You have already done that step.")
            # Name the interrupt. A bare value could also be taken as the answer to the next question.
            return Command(resume={pause.id: body.answer or ""})

        return run(bid, answer)

    @app.post("/api/books/{bid}/jump")
    def jump(bid: str, body: Jump):
        """Go to any chapter, whatever the scores so far."""
        book = book_or_404(bid)
        ids = [c["id"] for c in book["chapters"] if c["study"]]
        if not book["started"] or body.chapter not in ids:
            raise HTTPException(422, "You can't open that chapter.")
        position = ids.index(body.chapter)

        def move():
            if not graph.get_state(config(bid)).values:
                return first_input(bid) | {"position": position}
            course.jump(graph, store, config(bid), position)

        return run(bid, move)

    @app.post("/api/books/{bid}/retry")
    def retry(bid: str):
        """Carry on after a failed run. Finished steps are not repeated."""
        if view(bid)["state"] != "stopped":
            return view(bid)
        return run(bid, lambda: None if graph.get_state(config(bid)).values else first_input(bid))

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app
