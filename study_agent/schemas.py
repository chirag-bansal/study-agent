"""Shapes the model must reply in. Limits are enforced in code, not in the schema."""
from typing import Literal

from pydantic import BaseModel


class Term(BaseModel):
    term: str
    definition: str


class Topic(BaseModel):
    name: str
    points: list[str]
    terms: list[Term]


class Notes(BaseModel):
    """Notes on one part of a long chapter."""

    points: list[str]
    terms: list[Term]


class Outline(BaseModel):
    title: str
    gist: str
    topics: list[Topic]


class Question(BaseModel):
    topic: int
    kind: Literal["mcq", "written"]
    question: str
    correct: str
    wrong: list[str]
    why: str


class QuestionSet(BaseModel):
    questions: list[Question]


class Verdict(BaseModel):
    index: int
    ok: bool
    problem: str


class Review(BaseModel):
    verdicts: list[Verdict]


class Grade(BaseModel):
    verdict: Literal["right", "partly", "wrong"]
    note: str
