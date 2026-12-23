"""Graph 1: turn a chapter into a topic-by-topic summary.

A long chapter is split up, each part is read in parallel, and the notes are merged.
"""
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import llm
from .schemas import Notes, Outline

PART = 15_000  # characters
MAX_TOPICS = 6


class IngestState(TypedDict, total=False):
    text: str
    parts: list[str]
    notes: Annotated[list[dict], add]  # parallel readers append here
    outline: dict


def split(state: IngestState) -> dict:
    parts, current = [], ""
    for para in state["text"].split("\n"):
        while len(para) > PART:  # a PDF can come out as one giant line
            parts.append(current) if current else None
            current, para = para[:PART], para[PART:]
        if current and len(current) + len(para) > PART:
            parts.append(current)
            current = ""
        current += para + "\n"
    return {"parts": [p for p in [*parts, current] if p.strip()]}


def fan_out(state: IngestState):
    if len(state["parts"]) == 1:
        return "outline"
    return [Send("read_part", {"index": i, "part": p}) for i, p in enumerate(state["parts"])]


def read_part(job: dict) -> dict:
    notes = llm.ask(Notes, (
        "Take thorough study notes on this part of a chapter. Keep every formula, date, number, "
        "definition and cause. Add nothing from outside it. Use the chapter's language.\n\n"
        + llm.source(job["part"])))
    return {"notes": [{"index": job["index"], **notes.model_dump()}]}


def outline(state: IngestState) -> dict:
    if state.get("notes"):
        ordered = sorted(state["notes"], key=lambda n: n["index"])  # parts finish in any order
        text = "\n\n".join(
            "\n".join([*n["points"], *(f"{t['term']}: {t['definition']}" for t in n["terms"])]) for n in ordered)
    else:
        text = state["parts"][0]
    out = llm.ask(Outline, (
        "You are a careful tutor. Summarise this chapter for a student who will be tested on it. "
        "Use only what it says, in its own language, in plain words, with no markdown.\n"
        "- gist: 3 or 4 sentences on the whole chapter\n"
        f"- topics: 3 to {MAX_TOPICS} that don't overlap and cover everything examinable. Each has a name of "
        "2 to 5 words, 3 to 6 key points as full sentences, and up to 5 terms with definitions.\n\n"
        + llm.source(text))).model_dump()
    out["topics"] = [t for t in out["topics"] if t["points"]][:MAX_TOPICS]
    if not out["topics"]:
        raise ValueError("No topics found in this text.")
    return {"outline": out}


def build():
    g = StateGraph(IngestState)
    g.add_node("split", split)
    g.add_node("read_part", read_part)
    g.add_node("outline", outline)
    g.add_edge(START, "split")
    g.add_conditional_edges("split", fan_out, ["read_part", "outline"])
    g.add_edge("read_part", "outline")
    g.add_edge("outline", END)
    return g.compile()
