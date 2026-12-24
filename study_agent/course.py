"""Graph 3: takes a student through a whole book.

For each chapter:
  1. Teach a topic, then ask practice questions on it. Repeat for every topic.
  2. Give a graded quiz on the whole chapter.
  3. While any topic is under 80%, re-explain the weakest one and quiz it again.
  4. Move on to the next chapter that isn't passed yet.

The student can also jump to any chapter at any time. See `jump`.

The nodes that wait for the student (`teach`, `report`, `reteach`) only wait,
because LangGraph reruns a node from the top when it resumes.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import coach, ingest, quiz
from .mastery import FINAL, PASS, PRACTICE, RETRY, by_topic, letter, percent, weakest
from .store import Store


class CourseState(TypedDict, total=False):
    chapters: list[str]  # chapter ids, in order
    position: int
    chapter_id: str
    topic: int | None  # the topic in hand; None once every topic has passed
    explanation: str
    # Shared with the quiz subgraph
    kind: str
    plan: list[int]
    results: list[dict]


def quizzed(chapter: dict) -> bool:
    """Whether the student has taken the chapter quiz."""
    return any(s is not None for s in chapter["scores"])


def first_topic(chapter: dict) -> int | None:
    """Where to pick a chapter up. None means every topic is practised and the chapter quiz is next."""
    if quizzed(chapter):
        low = weakest(chapter["scores"])
        return 0 if low is None else low  # a passed chapter starts again from the top
    return next((i for i, p in enumerate(chapter["practice"]) if p is None), None)


def jump(graph, store: Store, config: dict, position: int) -> None:
    """Leave the current chapter and point the graph at another one.

    This writes a new checkpoint as if `close_chapter` had just chosen `position`, which drops
    the question the graph was waiting on. Run the graph with None to carry on from there.
    """
    state = graph.get_state(config).values
    if cid := state.get("chapter_id"):
        c = store.chapter(cid)
        if c["status"] == "current":
            store.set_status(cid, "passed" if c["topics"] and weakest(c["scores"]) is None else "left")
    graph.update_state(config, {"position": position}, as_node="close_chapter")


def build(store: Store, checkpointer):
    summarise = ingest.build()

    def open_chapter(state: CourseState) -> dict:
        cid = state["chapters"][state["position"]]
        store.set_status(cid, "current")
        c = store.chapter(cid)
        if not c["topics"]:
            out = summarise.invoke({"text": c["text"]})["outline"]
            store.save_summary(cid, out["gist"], out["topics"])
            if not out["topics"]:  # nothing to study, such as a page of pictures
                store.set_status(cid, "skipped")
        return {"chapter_id": cid, "topic": first_topic(store.chapter(cid))}

    def after_open(state: CourseState) -> str:
        c = store.chapter(state["chapter_id"])
        if not c["topics"]:
            return "close_chapter"
        if quizzed(c) and weakest(c["scores"]) is not None:
            return "explain"
        return "teach" if state["topic"] is not None else "start_final"

    def teach(state: CourseState) -> dict:
        c, t = store.chapter(state["chapter_id"]), state["topic"]
        interrupt({"type": "lesson", "topic": t, "count": len(c["topics"]),
                   "gist": c["gist"] if t == 0 else "", "lesson": c["topics"][t]})
        return {"kind": "practice", "plan": [t] * PRACTICE}

    def start_final(state: CourseState) -> dict:
        topics = range(len(store.chapter(state["chapter_id"])["topics"]))
        return {"kind": "final", "plan": [t for t in topics for _ in range(FINAL)]}

    def mark(state: CourseState) -> dict:
        """The chapter quiz sets the scores, and a retry replaces one of them. Practice is kept apart."""
        store.set_scores(state["chapter_id"], by_topic(state["results"]), practice=state["kind"] == "practice")
        if state["kind"] == "final":
            store.set_grade(state["chapter_id"], percent(state["results"]))
        return {}

    def report(state: CourseState) -> dict:
        scores, results = store.chapter(state["chapter_id"])["scores"], state["results"]
        score, low = percent(results), weakest(scores)
        interrupt({"type": "report", "kind": state["kind"], "topic": state["topic"], "score": score,
                   "letter": letter(score), "right": sum(r["score"] for r in results), "total": len(results),
                   "last": results[-1] if results else None, "scores": scores, "next_topic": low, "pass": PASS})
        return {"topic": state["topic"] + 1 if state["kind"] == "practice" else low}

    def after_report(state: CourseState) -> str:
        if state["kind"] == "practice":
            more = state["topic"] < len(store.chapter(state["chapter_id"])["topics"])
            return "teach" if more else "start_final"
        return "close_chapter" if state["topic"] is None else "explain"

    def explain(state: CourseState) -> dict:
        c = store.chapter(state["chapter_id"])
        return {"explanation": coach.explain(c, state["topic"], store.mistakes(c["id"], state["topic"]))}

    def reteach(state: CourseState) -> dict:
        c, t = store.chapter(state["chapter_id"]), state["topic"]
        interrupt({"type": "review", "topic": t, "score": c["scores"][t], "pass": PASS,
                   "explanation": state["explanation"], "lesson": c["topics"][t]})
        return {"kind": "retry", "plan": [t] * RETRY}

    def close_chapter(state: CourseState) -> dict:
        if store.chapter(state["chapter_id"])["topics"]:
            store.set_status(state["chapter_id"], "passed")
        later = range(state["position"] + 1, len(state["chapters"]))
        done = ("passed", "skipped")
        return {"position": next(
            (i for i in later if store.chapter(state["chapters"][i])["status"] not in done), len(state["chapters"]))}

    g = StateGraph(CourseState)
    for node in (open_chapter, teach, start_final, mark, report, explain, reteach, close_chapter):
        g.add_node(node.__name__, node)
    g.add_node("quiz", quiz.build(store))
    g.add_edge(START, "open_chapter")
    g.add_conditional_edges("open_chapter", after_open, ["teach", "start_final", "explain", "close_chapter"])
    g.add_edge("teach", "quiz")
    g.add_edge("start_final", "quiz")
    g.add_edge("reteach", "quiz")
    g.add_edge("quiz", "mark")
    g.add_edge("mark", "report")
    g.add_conditional_edges("report", after_report, ["teach", "start_final", "explain", "close_chapter"])
    g.add_edge("explain", "reteach")
    g.add_conditional_edges(
        "close_chapter", lambda s: "open_chapter" if s["position"] < len(s["chapters"]) else END, ["open_chapter", END])
    return g.compile(checkpointer=checkpointer)
