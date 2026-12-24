"""Shapes the model must reply in. Limits are enforced in code, not in the schema."""
from pydantic import BaseModel


class Entry(BaseModel):
    """One line of a book's contents page."""

    label: str  # "Chapter 3", or "" if it isn't numbered
    title: str
    page: int  # the printed page number, or 0
    is_chapter: bool  # False for a preface, introduction, index and so on


class ContentsPage(BaseModel):
    found: bool
    entries: list[Entry]
    continues: bool  # the list runs past the pages shown


class SectionName(BaseModel):
    index: int
    label: str
    title: str
    is_chapter: bool


class SectionNames(BaseModel):
    sections: list[SectionName]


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
