import pytest

from semcache.normalize import is_empty, normalize, words
from semcache.tokens import count_tokens, estimate_cost_usd


def test_normalize_case_punctuation_whitespace():
    assert normalize("  Explain PHOTOSYNTHESIS! ") == "explain photosynthesis"


def test_normalize_expands_contractions():
    assert normalize("Don't explain it") == "do not explain it"
    assert normalize("What's the capital?") == "what is the capital"


def test_normalize_non_string_raises():
    with pytest.raises(TypeError):
        normalize(42)


def test_words_and_empty():
    assert words("Hello,  world") == ["hello", "world"]
    assert is_empty("   !!!  ")
    assert not is_empty("hi")


def test_count_tokens_words_and_punctuation():
    assert count_tokens("hello world") == 2
    assert count_tokens("hello, world!") == 4
    assert count_tokens("") == 0
    assert count_tokens("a") == 1


def test_estimate_cost():
    assert estimate_cost_usd(1000, 0.002) == 0.002
    assert estimate_cost_usd(0, 0.002) == 0.0
    with pytest.raises(ValueError):
        estimate_cost_usd(-1, 0.002)
    with pytest.raises(ValueError):
        estimate_cost_usd(10, -0.5)
