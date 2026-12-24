"""Re-explains a weak topic, using the student's own mistakes."""
from . import llm


def explain(chapter: dict, topic: int, mistakes: list[dict]) -> str:
    return llm.write(
        f"You are a patient tutor. Re-explain \"{chapter['topics'][topic]['name']}\" from this chapter to a student who "
        "is struggling with it, in under 220 words. Explain the core idea simply, give one everyday comparison or worked "
        f"example, and clear up what these wrong answers suggest they misunderstood: {mistakes}. "
        "End with one thing to remember. Speak to the student as 'you'. Stay true to the "
        "chapter and use its language. Plain text, short paragraphs, no markdown.\n\n" + llm.source(chapter["text"]))
