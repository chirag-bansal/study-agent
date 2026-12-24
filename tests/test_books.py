import io

import pytest
from conftest import book_text
from pypdf import PdfWriter

from study_agent import books


def titles(marks):
    return [m.title for m in marks]


def test_headings_ignore_contents_page_headers_and_prose():
    text = book_text(3)
    marks = books.headings(text)
    assert titles(marks) == ["Chapter 1: Part 1", "Chapter 2: Part 2", "Chapter 3: Part 3"]
    first = books.split(text, marks)[1]["text"]
    assert "More on part 1" in first and "part 2" not in first


def test_nothing_is_lost():
    text = book_text(4)
    for marks in (books.headings(text), books.sections(text * 9)):
        whole = text if len(marks) == 4 else text * 9
        joined = "".join(c["text"] for c in books.split(whole, marks))
        assert "".join(joined.split()) == "".join(whole.split())


def test_number_words_and_roman_numerals():
    text = "".join(f"CHAPTER {n}\n" + "Some text here.\n" * 60 for n in ("ONE", "TWO")) + "Unit IV - Cells\n" + "Words.\n" * 90
    assert titles(books.headings(text)) == ["Chapter One", "Chapter Two", "Unit IV: Cells"]


def test_long_chapter_is_split_into_parts():
    text = "Chapter 1\n" + "Line of text.\n" * 10_000 + "Chapter 2\n" + "Line.\n" * 100
    names = [c["title"] for c in books.split(text, books.headings(text))]
    assert names == ["Chapter 1 (part 1 of 2)", "Chapter 1 (part 2 of 2)", "Chapter 2"]


def pdf(outline):
    w = PdfWriter()
    for _ in range(6):
        w.add_blank_page(100, 100)
    parents = {}
    for title, page, parent in outline:
        parents[title] = w.add_outline_item(title=title, page_number=page, parent=parents.get(parent))
    out = io.BytesIO()
    w.write(out)
    return books.PdfReader(io.BytesIO(out.getvalue()))


def test_bookmarks_find_chapters_inside_parts():
    reader = pdf([("Part I", 0, None), ("Chapter 1: Atoms", 1, "Part I"), ("1.1 Size", 1, "Chapter 1: Atoms"),
                  ("Chapter 2: Bonds", 3, "Part I"), ("Index", 5, None)])
    marks = books.bookmarks(reader, [0, 10, 20, 30, 40, 50])
    assert [(m.title, m.start) for m in marks] == [
        ("Part I", 0), ("Chapter 1: Atoms", 10), ("Chapter 2: Bonds", 30), ("Index", 50)]


@pytest.mark.parametrize("name", ["a.exe", "a.pdf"])
def test_unreadable_files(name):
    with pytest.raises(books.UnreadableBook):
        books.read(b"nonsense", name)
