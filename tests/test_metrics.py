import math

from src.metrics import distinct_n, self_bleu, flesch, perplexity_from_stats


def test_distinct_1_all_unique():
    assert distinct_n(["a b c"], 1) == 1.0


def test_distinct_1_with_repeats():
    # tokens: a a b -> unique {a,b}=2, total=3
    assert distinct_n(["a a b"], 1) == 2 / 3


def test_self_bleu_identical_texts_is_high():
    score = self_bleu(["the cat sat", "the cat sat", "the cat sat"])
    assert score > 0.5


def test_self_bleu_disjoint_texts_is_low():
    score = self_bleu(["alpha beta gamma", "one two three", "red green blue"])
    assert score < 0.2


def test_flesch_returns_number():
    val = flesch(["The cat sat on the mat.", "A dog ran fast."])
    assert isinstance(val, float)


def test_perplexity_from_stats():
    assert perplexity_from_stats(4.0, 2) == math.exp(2.0)
