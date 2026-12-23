"""Works out strong and weak topics from past answers. Plain Python, no model."""

WINDOW = 10  # answers per topic that count
DECAY = 0.8  # each older answer counts 20% less
WEAK, STRONG = 60, 80


def strength(scores: list[float]) -> dict:
    """`scores` runs oldest to newest, each 0, 0.5 or 1."""
    recent = scores[-WINDOW:][::-1]
    if not recent:
        return {"percent": 0, "answers": 0, "level": "new"}
    weights = [DECAY**i for i in range(len(recent))]
    percent = round(100 * sum(w * s for w, s in zip(weights, recent)) / sum(weights))
    if len(recent) < 2:
        level = "new"  # one answer is not evidence
    elif percent < WEAK:
        level = "weak"
    elif percent < STRONG:
        level = "mid"
    else:
        level = "strong"
    return {"percent": percent, "answers": len(recent), "level": level}


def plan_topics(strengths: list[dict], n: int, focus: str) -> list[int]:
    """Choose a topic for each of `n` questions.

    Every topic in scope gets a turn first. The rest go to the weakest topics.
    """
    order = sorted(
        range(len(strengths)),
        key=lambda i: 50 if strengths[i]["level"] == "new" else strengths[i]["percent"],
    )
    if focus == "weak":
        shaky = [i for i in order if strengths[i]["level"] in ("weak", "mid")]
        order = shaky or order[:2]
    need = {i: 1.0 if strengths[i]["level"] == "new" else 1.3 - strengths[i]["percent"] / 100 for i in order}
    plan = order[:n]
    while len(plan) < n:
        plan.append(max(order, key=lambda i: need[i] / (plan.count(i) + 1)))
    return sorted(plan)
