from study_agent import contents
from study_agent.books import Book, Mark
from study_agent.schemas import ContentsPage

FILLER = "Plain text that fills the page and says nothing much.\n" * 25
FRONT = [("", "Preface", 0, False), ("", "Introduction", 1, False)]
CHAPTERS = [("Chapter 1", "Atoms", 5, True), ("Chapter 2", "Bonds: How Atoms Join", 9, True), ("Chapter 3", "Reactions", 14, True)]
BACK = [("", "About the Author", 18, False), ("", "Index", 19, False)]


def page(entries, continues=False):
    return ContentsPage(found=True, continues=continues, entries=[
        dict(zip(("label", "title", "page", "is_chapter"), e)) for e in entries])


def pdf_book(hide=(), front_pages=6, bookmarks=()):
    """A 27-page book. Printed page 1 is the PDF's seventh page. Titles in `hide` can't be read."""
    entries = FRONT + CHAPTERS + BACK
    pages = ["Title page\n"] + ["Contents\n" + "\n".join(f"{a} {b} ..... {c or 'v'}" for a, b, c, _ in entries)] + [
        "Preface\n" + FILLER] + [FILLER] * (front_pages - 3)
    for n in range(1, 22):
        head = ""
        for label, title, start, _ in entries:
            if start == n and title not in hide:
                head = f"{label}\n" + title.upper().replace(": ", "\n") + "\n"
            elif 0 < start < n and title not in hide:
                head = f"{title} {n}\n"  # a running header
        pages.append(head + f"This is printed page {n}. Atoms and reactions are mentioned.\n" + FILLER)
    text, starts = "", []
    for p in pages:
        starts.append(len(text))
        text += p + "\n\n"
    return Book(text, starts, list(bookmarks))


def find(book):
    out = contents.build().invoke({"book": book})
    return out["marks"], out["lost"]


def printed_page(book, mark):
    return sum(s <= mark.start for s in book.pages) - 6


def test_contents_page_gives_names_and_starts(model):
    model.contents = [page(FRONT + CHAPTERS + BACK)]
    book = pdf_book()
    marks, lost = find(book)
    assert [m.title for m in marks if m.study] == ["Chapter 1: Atoms", "Chapter 2: Bonds: How Atoms Join", "Chapter 3: Reactions"]
    assert [printed_page(book, m) for m in marks if m.study] == [5, 9, 14]
    assert {m.title for m in marks if not m.study} == {"Preface", "Introduction", "About the Author", "Index"}
    assert not lost and model.calls == ["ContentsPage"]


def test_chapter_with_an_unreadable_title_is_found_by_page_number(model):
    model.contents = [page(FRONT + CHAPTERS + BACK)]
    book = pdf_book(hide=["Reactions"])
    marks, lost = find(book)
    assert [printed_page(book, m) for m in marks if m.study] == [5, 9, 14] and not lost


def test_text_file_without_page_numbers(model):
    entries = [(a, b, 0, d) for a, b, _, d in FRONT + CHAPTERS + BACK]
    model.contents = [page(entries)]
    book = pdf_book()
    book.pages = []
    marks, lost = find(book)
    studied = [book.text[m.start:m.start + 30].split("\n") for m in marks if m.study]
    assert [s[0] for s in studied] == ["Chapter 1", "Chapter 2", "Chapter 3"] and not lost


def test_first_chapter_straight_after_the_contents_list(model):
    names = ("Atoms", "Bonds", "Reactions")
    text = "Contents\n" + "\n".join(names) + "\n\n" + "".join(f"{n}\n{FILLER * 6}" for n in names)
    model.contents = [page([("", n, 0, True) for n in names])]
    marks, lost = find(Book(text, [], []))
    assert [text[m.start:].split("\n")[1][:10] for m in marks] == ["Plain text"] * 3 and not lost


def test_model_mistake_cannot_put_the_introduction_in(model):
    wrong = [(a, b, c, True) for a, b, c, _ in FRONT + CHAPTERS + BACK]
    model.contents = [page(wrong)]
    assert len([m for m in find(pdf_book())[0] if m.study]) == 3


def test_numbered_introduction_is_a_chapter(model):
    entries = [("Chapter 1", "Introduction", 1, True), *CHAPTERS[1:]]
    model.contents = [page(entries)]
    assert [m.title for m in find(pdf_book())[0] if m.study][0] == "Chapter 1: Introduction"


def test_contents_list_over_several_reads(model, monkeypatch):
    monkeypatch.setattr(contents, "opening", lambda book, read: book.text if read < 2 else "")
    model.contents = [page(FRONT + CHAPTERS[:2], continues=True), page(CHAPTERS[2:] + BACK)]
    assert len([m for m in find(pdf_book())[0] if m.study]) == 3
    assert model.calls == ["ContentsPage"] * 2


def test_invented_chapters_are_ignored(model):
    model.contents = [page([*FRONT, *CHAPTERS, ("Chapter 4", "Quantum Gravity", 17, True), *BACK])]
    marks, lost = find(pdf_book())
    assert len([m for m in marks if m.study]) == 3 and not lost


def test_without_a_contents_page_bookmarks_are_named_by_the_model(model):
    book = pdf_book()
    book.bookmarks = [Mark("About the Author", 0), Mark("c01_final.indd", book.pages[10]), Mark("c02_final.indd", book.pages[14])]
    marks, _ = find(book)
    assert model.calls == ["ContentsPage", "ContentsPage", "SectionNames"]  # it looked further in before giving up
    assert [m.study for m in marks] == [False, True, True]


def test_plain_notes_need_no_model(model):
    marks, _ = find(Book("A short note. " * 50, [], []))
    assert len(marks) == 1 and model.calls == []
