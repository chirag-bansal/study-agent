from study_agent.mastery import plan_topics, strength


def s(percent, level):
    return {"percent": percent, "answers": 5, "level": level}


def test_one_answer_is_not_a_verdict():
    assert strength([0])["level"] == "new"


def test_recent_answers_count_more():
    assert strength([0, 0, 1, 1])["percent"] > 50 > strength([1, 1, 0, 0])["percent"]


def test_plan_covers_every_topic_and_favours_weak_ones():
    plan = plan_topics([s(100, "strong"), s(10, "weak"), s(70, "mid")], 10, "all")
    assert len(plan) == 10 and set(plan) == {0, 1, 2}
    assert plan.count(1) > plan.count(2) > plan.count(0)


def test_weak_focus_skips_strong_topics():
    assert set(plan_topics([s(100, "strong"), s(10, "weak")], 5, "weak")) == {1}
