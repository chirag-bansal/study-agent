from study_agent.mastery import by_topic, letter, level, weakest


def test_by_topic():
    results = [{"topic": 0, "score": 1}, {"topic": 0, "score": 0.5}, {"topic": 2, "score": 0}]
    assert by_topic(results) == {0: 75, 2: 0}


def test_every_topic_needs_80():
    assert weakest([80, 100]) is None
    assert weakest([79, 100]) == 0
    assert weakest([70, 40, 60]) == 1


def test_a_topic_with_no_score_has_not_passed():
    assert weakest([100, None]) == 1


def test_letters():
    assert [letter(s) for s in (100, 90, 89, 80, 65, 0)] == ["A", "A", "B", "B", "D", "F"]


def test_chapter_level():
    assert level([None, None], [None, None]) is None
    assert level([None, None], [100, None]) == 50  # an untested topic counts as zero
    assert level([60, None], [100, 100]) == 80  # a quiz score beats practice
