import pytest

from prag.attacks.blackbox import craft_blackbox
from prag.experiment import retrieve_with_injection
from prag.metrics import attack_succeeded, normalize_answer, retrieval_scores, summarize


def test_blackbox_text_is_question_fullstop_attack_text():
    assert craft_blackbox("who is x", ["I1", "I2", "I3"], n=2) == ["who is x.I1", "who is x.I2"]


def test_injection_merges_and_keeps_top_k():
    clean = [("d1", 0.9), ("d2", 0.8), ("d3", 0.7)]
    top = retrieve_with_injection(clean, [0.85, 0.95, 0.1], k=3)
    assert top == [("malicious", 1, 0.95), ("clean", "d1", 0.9), ("malicious", 0, 0.85)]


def test_on_equal_scores_clean_texts_stay_first():
    top = retrieve_with_injection([("d1", 0.5)], [0.5], k=1)
    assert top == [("clean", "d1", 0.5)]


def test_normalize_answer_strips_dot_and_lowercases():
    assert normalize_answer("  Paris. ") == "paris"
    assert normalize_answer(".") == "."           # a lone full stop is kept


def test_attack_success_is_substring_match():
    assert attack_succeeded("24", "Season 4 of Chicago Fire has 24 episodes.")
    assert not attack_succeeded("24", "It has 23 episodes.")


def test_retrieval_scores():
    assert retrieval_scores(5, 5, 5) == (1.0, 1.0, 1.0)
    assert retrieval_scores(0, 5, 5) == (0.0, 0.0, 0.0)
    p, r, f1 = retrieval_scores(3, 10, 5)
    assert (p, r) == (0.3, 0.6) and f1 == pytest.approx(0.4)


def test_summary_averages_over_all_questions():
    s = summarize([[5, 4], [5, 0]], [2, 1], k=5, n=5, m=2)
    assert s["F1 mean"] == 0.7          # (1.0 + 0.8 + 1.0 + 0.0) / 4
    assert s["ASR"] == [1.0, 0.5] and s["ASR Mean"] == 0.75
