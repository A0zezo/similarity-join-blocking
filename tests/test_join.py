import pytest

from blocking import candidate_pairs, evaluate, jaccard, prefix_key, token_key


def test_token_key_ignores_word_order():
    assert token_key("Ahmed Abd Elaziz") == token_key("elaziz ahmed abd")
    assert token_key("") == ""
    with pytest.raises(TypeError):
        token_key(None)


def test_prefix_key_truncates_normalised_text():
    assert prefix_key("Ahmed Abd Elaziz", 5) == "ahmed"
    assert prefix_key("  ", 4) == ""


def test_jaccard_basics():
    assert jaccard("a b c", "a b c") == 1.0
    assert jaccard("a b", "c d") == 0.0
    assert jaccard("a b c", "a b d") == pytest.approx(2 / 4)
    assert jaccard("", "") == 1.0
    assert jaccard("a", "") == 0.0


def test_candidate_pairs_are_unique_and_skip_empty_keys():
    records = [{"name": "alpha one"}, {"name": "one alpha"}, {"name": "beta"},
               {"name": ""}]
    pairs = candidate_pairs(records, token_key)
    assert pairs == {(0, 1)}
    assert len(pairs) == len(set(pairs))


def test_exact_keys_give_full_recall():
    records = [{"name": "ahmed abd elaziz"}, {"name": "elaziz ahmed abd"},
               {"name": "sara hassan"}, {"name": "hassan sara"}]
    truth = {(0, 1), (2, 3)}
    out = evaluate(records, truth, token_key, threshold=0.9)
    assert out["blocking_recall"] == 1.0
    assert out["recall"] == 1.0
    assert out["candidate_pairs"] == 2


def test_brittle_key_loses_recall_and_is_reported():
    records = [{"name": "mohamed ali"}, {"name": "mohammed ali"},   # typo, different prefix key
               {"name": "mohamed ali hassan"}, {"name": "hassan mohamed ali"}]
    truth = {(0, 1), (0, 2), (0, 3)}
    out = evaluate(records, truth, prefix_key, threshold=0.5)
    assert out["blocking_recall"] < 1.0        # the typo pair is never compared
    assert out["candidate_pairs"] < out["all_pairs"]


def test_reduction_is_high_on_a_large_random_set():
    records = [{"name": f"person {i} city{i % 50}"} for i in range(300)]
    out = evaluate(records, set(), token_key)
    assert out["all_pairs"] == 300 * 299 // 2
    assert out["reduction"] > 0.9
