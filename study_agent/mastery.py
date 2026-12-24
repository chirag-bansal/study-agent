"""Scores and the rule for moving on. Plain Python, no model."""

PASS = 80  # percent needed on every topic
PRACTICE, FINAL, RETRY = 3, 3, 5  # questions per topic in each kind of quiz
GRADES = ((90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F"))


def percent(results: list[dict]) -> int:
    return round(100 * sum(r["score"] for r in results) / len(results)) if results else 0


def by_topic(results: list[dict]) -> dict[int, int]:
    return {t: percent([r for r in results if r["topic"] == t]) for t in {r["topic"] for r in results}}


def letter(score: int) -> str:
    return next(name for floor, name in GRADES if score >= floor)


def level(scores: list[int | None], practice: list[int | None]) -> int | None:
    """How well a whole chapter is known: the average over all its topics.

    A quiz score beats a practice score. An untested topic counts as zero.
    Returns None if nothing has been tested.
    """
    known = [p if s is None else s for s, p in zip(scores, practice)]
    if all(k is None for k in known):
        return None
    return round(sum(k or 0 for k in known) / len(known))


def weakest(scores: list[int | None]) -> int | None:
    """The lowest topic still under the pass mark, or None when the chapter is passed.

    A topic with no score yet counts as zero.
    """
    low = min(range(len(scores)), key=lambda i: scores[i] or 0)
    return low if (scores[low] or 0) < PASS else None
