"""Gets the text out of a book and cuts it at chapter starts. Plain Python, no model.

`contents.py` decides which chapters there are.
"""
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

MAX_CHAPTER = 120_000  # characters; a longer chapter becomes several parts
SECTION = 30_000  # used when a text has no chapter headings
MIN_BODY = 400  # shorter than this is a contents line or a title page
WORDS = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
HEADING = re.compile(
    r"^[ \t#*]*(chapter|unit|lesson|module)[ \t]+(\d{1,3}|[ivxlc]{1,7}|" + "|".join(WORDS) + r")\b(.{0,90})$", re.I | re.M)
NOT_STUDIED = re.compile(
    r"^\W*(front ?matter|cover|title page|half title|(table of )?contents|brief contents|copyright|dedication|preface|foreword|"
    r"preamble|prologue|introduction|epilogue|afterword|how to use|praise for|also by|acknowledge?ments?|about (the|this)|index|glossary|bibliography|references|appendi(x|ces)|answers?|solutions?|credits)\b", re.I)


class UnreadableBook(ValueError):
    """The message is shown to the student."""


@dataclass
class Mark:
    """Where a chapter starts."""

    title: str
    start: int
    study: bool = True


@dataclass
class Book:
    text: str
    pages: list[int]  # where each PDF page starts in `text`; empty for a text file
    bookmarks: list[Mark]


def read(raw: bytes, filename: str) -> Book:
    name = filename.lower()
    if name.endswith((".txt", ".md")):
        return Book(raw.decode("utf-8", errors="replace").replace("\r\n", "\n"), [], [])
    if not name.endswith(".pdf"):
        raise UnreadableBook("Choose a PDF, .txt or .md file.")
    try:
        reader = PdfReader(io.BytesIO(raw))
        text, starts = "", []
        for page in reader.pages:
            starts.append(len(text))
            text += page.extract_text() + "\n\n"
    except Exception as err:
        raise UnreadableBook("That PDF could not be read.") from err
    if len(text.strip()) < 200:
        raise UnreadableBook("This PDF looks scanned, so it has no text to read.")
    try:
        marks = bookmarks(reader, starts)
    except Exception:  # a damaged outline shouldn't stop the upload
        marks = []
    return Book(text, starts, marks)


def bookmarks(reader: PdfReader, page_starts: list[int]) -> list[Mark]:
    found: list[tuple[int, Mark]] = []

    def walk(items, depth: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, depth + 1)
            elif (page := reader.get_destination_page_number(item)) is not None and page >= 0:
                found.append((depth, Mark(str(item.title).strip(), page_starts[page])))

    walk(reader.outline, 0)
    if not found:
        return []
    # Chapters may sit under "Part I", so use the level where most titles look like chapters.
    # Failing that, use the first level with several entries.
    levels = sorted({d for d, _ in found})
    chapters = {d: sum(bool(HEADING.match(m.title)) for x, m in found if x == d) for d in levels}
    level = max(levels, key=lambda d: chapters[d])
    if chapters[level] < 2:
        level = next((d for d in levels if sum(x == d for x, _ in found) > 1), levels[0])
    return sorted((m for d, m in found if d <= level), key=lambda m: m.start)


def headings(text: str) -> list[Mark]:
    """Find lines like "Chapter 3: Cells", ignoring contents pages, page headers and prose."""
    hits = []
    for m in HEADING.finditer(text):
        rest = m[3].strip(" \t:.-–—*")
        if m[3].strip() and rest[:1].islower():
            continue  # "Chapter 3 explains how..."
        title = f"{m[1].capitalize()} {m[2].upper() if m[2].lower() not in WORDS else m[2].capitalize()}"
        if not rest:  # the name is often on the next line
            after = text[m.end():].lstrip().split("\n", 1)[0].strip()
            rest = after if after and len(after.split()) < 9 and not after.endswith(".") else ""
        hits.append((title, Mark(f"{title}: {rest}" if rest else title, m.start())))

    ends = [h[1].start for h in hits[1:]] + [len(text)]
    hits = [h for h, end in zip(hits, ends) if end - h[1].start >= MIN_BODY]  # drops contents lines
    merged = [h for i, h in enumerate(hits) if i == 0 or h[0] != hits[i - 1][0]]  # drops page headers
    ends = [h[1].start for h in merged[1:]] + [len(text)]
    longest: dict[str, tuple[int, Mark]] = {}
    for (key, mark), end in zip(merged, ends):
        if end - mark.start > longest.get(key, (0, None))[0]:
            longest[key] = (end - mark.start, mark)
    return sorted((mark for _, mark in longest.values()), key=lambda m: m.start)


def cut(text: str, size: int) -> list[str]:
    """Split text into pieces of up to `size`, at line breaks where possible."""
    parts, current = [], ""
    for line in text.split("\n"):
        while len(line) > size:  # a PDF can come out as one giant line
            if current:
                parts.append(current)
            current, line = line[:size], line[size:]
        if current and len(current) + len(line) > size:
            parts.append(current)
            current = ""
        current += line + "\n"
    return [p for p in [*parts, current] if p.strip()]


def sections(text: str) -> list[Mark]:
    """Marks for a text with no chapters: a new section every SECTION characters or so."""
    marks, at = [], 0
    for i, piece in enumerate(cut(text, SECTION), 1):
        marks.append(Mark(f"Section {i}", at))
        at += len(piece)
    return marks


def split(text: str, marks: list[Mark]) -> list[dict]:
    """Cut a book at its marks. Returns chapters as {title, text, study}."""
    if marks and text[:marks[0].start].strip():
        marks = [Mark("Front matter", 0, study=False), *marks]
    chapters = []
    for mark, end in zip(marks, [m.start for m in marks[1:]] + [len(text)]):
        body = text[mark.start:end].strip()
        if len(body) < MIN_BODY and len(marks) > 1:
            continue
        parts = cut(body, MAX_CHAPTER)
        for i, part in enumerate(parts, 1):
            chapters.append({
                "title": mark.title + (f" (part {i} of {len(parts)})" if len(parts) > 1 else ""),
                "text": part, "study": mark.study})
    return chapters
