"""Graph 2: one multiple-choice quiz. The course graph runs it as a subgraph.

write -> review -> ask -> grade -> ask -> ... -> end

`review` checks the questions and sends bad ones back to be rewritten.
`ask` pauses until the student answers.
"""
import random
import uuid
from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import llm
from .schemas import QuestionSet, Review
from .store import Store

MAX_ROUNDS = 3


class QuizState(TypedDict, total=False):
    # Shared with the course graph
    chapter_id: str
    kind: str  # "practice", "final" or "retry"
    plan: list[int]  # a topic number for each question
    results: list[dict]
    # Private to the quiz
    quiz_id: str
    draft: list[dict]  # waiting for review
    questions: list[dict]  # passed review
    problems: list[str]  # why earlier drafts were rejected
    rounds: int
    answer: str | None  # None means "I don't know"


def missing(state: QuizState) -> Counter:
    """How many questions each topic still needs."""
    return Counter(state["plan"]) - Counter(q["topic"] for q in state["questions"])


def build(store: Store):
    def begin(state: QuizState) -> dict:
        return {"quiz_id": uuid.uuid4().hex, "results": [], "questions": [], "problems": [], "rounds": 0}

    def write(state: QuizState) -> dict:
        c, need = store.chapter(state["chapter_id"]), missing(state)
        wanted = "\n".join(f"- topic {i}, {c['topics'][i]['name']}: {n} question(s)" for i, n in need.items())
        level = {
            "practice": "The student has just read about this for the first time. Start with the basics.",
            "final": "This is the graded end-of-chapter test. Mix recall, understanding and application.",
            "retry": "The student scored low on this. Test the same ideas from new angles.",
        }[state["kind"]]
        avoid = store.asked(c["id"])[-60:] + [q["question"] for q in state["questions"]]
        drafts = llm.ask(QuestionSet, (
            f"You are a tutor writing multiple-choice questions on this chapter:\n{wanted}\n\n{level}\n"
            "Each must be answerable from the chapter alone and test understanding, not wording. "
            "Each has one correct option and exactly 3 wrong ones, based on real misunderstandings. Keep all four similar in "
            "length and detail, so the right one doesn't stand out. "
            "Never use 'all of the above'. 'why' explains the answer in one or two sentences and never refers to options "
            "by letter or position. Use the chapter's language, no markdown.\n"
            f"Don't repeat these: {avoid}\n"
            + (f"Earlier drafts were rejected for: {state['problems']}\n" if state["problems"] else "")
            + "\n" + llm.source(c["text"]))).model_dump()["questions"]
        keep = []
        for q in drafts:  # don't trust the counts or the format
            fine = len(q["wrong"]) == 3 and len({q["correct"], *q["wrong"]}) == 4
            if fine and need[q["topic"]] > 0:
                need[q["topic"]] -= 1
                keep.append(q)
        return {"draft": keep, "rounds": state["rounds"] + 1}

    def review(state: QuizState) -> dict:
        if not state["draft"]:
            return {}
        listed = "\n".join(
            f"{i}. {q['question']} | correct: {q['correct']} | wrong: {q['wrong']}" for i, q in enumerate(state["draft"]))
        verdicts = llm.ask(Review, (
            "Check these quiz questions against the chapter, as a strict examiner. Reject one if the chapter doesn't "
            "answer it, if the 'correct' answer is wrong, if a 'wrong' option could also be right, or if it is unclear. "
            "Give one verdict per question, by index. Leave problem empty when ok.\n\n"
            f"{listed}\n\n" + llm.source(store.chapter(state["chapter_id"])["text"]))).verdicts
        ok = {v.index for v in verdicts if v.ok}
        passed = []
        for i, q in enumerate(state["draft"]):
            if i in ok:
                passed.append(q | {"options": random.sample([q["correct"], *q["wrong"]], 4)})
        return {"questions": sorted(state["questions"] + passed, key=lambda q: q["topic"]), "draft": [],
                "problems": state["problems"] + [v.problem for v in verdicts if not v.ok and v.problem]}

    def after_review(state: QuizState) -> str:
        if missing(state) and state["rounds"] < MAX_ROUNDS:
            return "write"
        return "ask" if state["questions"] else END

    def ask(state: QuizState) -> dict:
        # This node reruns from the top when resumed, so it must do nothing but wait.
        # The correct answer is left out, so the page can't reveal it early.
        done = state["results"]
        q = state["questions"][len(done)]
        return {"answer": interrupt({
            "type": "question", "kind": state["kind"], "number": len(done) + 1, "total": len(state["questions"]),
            "last": done[-1] if done else None, **{k: q[k] for k in ("topic", "question", "options")}})}

    def grade(state: QuizState) -> dict:
        number = len(state["results"])
        q, answer = state["questions"][number], state["answer"]
        if not q["options"]:  # a written question saved by an older version: drop those without scoring them
            return {"questions": state["questions"][:number] + [x for x in state["questions"][number:] if x["options"]]}
        result = {"topic": q["topic"], "score": int(answer == q["correct"]), "question": q["question"],
                  "given": answer or "I don't know", "correct": q["correct"], "why": q["why"],
                  "options": q["options"]}
        store.add_answer(f"{state['quiz_id']}-{number}", state["chapter_id"], state["kind"], result)
        return {"results": state["results"] + [result]}

    g = StateGraph(QuizState)
    for node in (begin, write, review, ask, grade):
        g.add_node(node.__name__, node)
    g.add_edge(START, "begin")
    g.add_edge("begin", "write")
    g.add_edge("write", "review")
    g.add_conditional_edges("review", after_review, ["write", "ask", END])
    g.add_edge("ask", "grade")
    g.add_conditional_edges("grade", lambda s: "ask" if len(s["results"]) < len(s["questions"]) else END, ["ask", END])
    return g.compile()  # uses the course graph's checkpointer
