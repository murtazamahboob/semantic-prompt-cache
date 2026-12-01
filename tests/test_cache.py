import pytest

from semcache.cache import PromptCache
from semcache.mock_backend import MockBackend


@pytest.fixture
def cache(tmp_path):
    c = PromptCache(path=tmp_path / "cache.db", backend=MockBackend())
    yield c
    c.close()


def test_first_ask_is_miss_then_exact_hit(cache):
    first = cache.ask("What is the capital of France?")
    assert not first.hit
    assert first.response == "The capital of France is Paris."
    second = cache.ask("what is the capital of france?")
    assert second.hit
    assert second.similarity == 1.0
    assert second.tokens_saved > 0
    assert second.usd_saved > 0


def test_paraphrase_is_a_hit(cache):
    cache.ask("Explain photosynthesis in simple terms")
    result = cache.ask("Explain photosynthesis simply")
    assert result.hit, result
    assert result.matched_prompt is not None


def test_unrelated_is_a_miss(cache):
    cache.ask("What is the capital of France?")
    result = cache.ask("How do I boil an egg?")
    assert not result.hit


def test_negation_is_a_miss(cache):
    cache.ask("How do I sort a list in Python?")
    result = cache.ask("How do I not sort a list in Python?")
    assert not result.hit


def test_empty_prompt_raises(cache):
    with pytest.raises(ValueError):
        cache.ask("   ")


def test_backend_called_once_for_repeated_prompts(cache):
    cache.ask("What is a Python list?")
    cache.ask("What is a Python list?")
    cache.ask("Can you describe Python lists for me?")
    assert cache.backend.calls == 1


def test_stats_report_savings(cache):
    cache.ask("What is the capital of France?")
    cache.ask("What is the capital of France?")
    cache.ask("Tell me the capital city of France")
    stats = cache.stats()
    assert stats.hits == 2
    assert stats.misses == 1
    assert stats.hit_rate == pytest.approx(2 / 3, abs=0.01)
    assert stats.tokens_saved > 0
    assert stats.usd_saved > 0


def test_ttl_expires_entries(tmp_path):
    c = PromptCache(path=tmp_path / "c.db", backend=MockBackend(), ttl_seconds=0.01)
    try:
        c.ask("What is the capital of France?")
        import time
        time.sleep(0.05)
        result = c.ask("What is the capital of France?")
        assert not result.hit
    finally:
        c.close()


def test_eviction_keeps_newest(tmp_path):
    c = PromptCache(path=tmp_path / "c.db", backend=MockBackend(), max_entries=2)
    try:
        c.ask("What is the capital of France?")
        c.ask("How do I boil an egg?")
        c.ask("What is a Python list?")
        assert c.store.count() == 2
        # The oldest entry was evicted, so it misses again.
        assert not c.ask("What is the capital of France?").hit
    finally:
        c.close()


def test_warm_preloads_without_backend_call(cache):
    cache.warm("What is the capital of France?", "Paris.")
    assert cache.backend.calls == 0
    result = cache.ask("What is the capital of France?")
    assert result.hit
    assert result.response == "Paris."


def test_clear_empties_cache(cache):
    cache.ask("What is the capital of France?")
    cache.clear()
    assert cache.store.count() == 0
    assert not cache.ask("What is the capital of France?").hit


def test_invalid_threshold_and_max_entries(tmp_path):
    with pytest.raises(ValueError):
        PromptCache(path=tmp_path / "c.db", threshold=2.0)
    with pytest.raises(ValueError):
        PromptCache(path=tmp_path / "c.db", max_entries=0)


def test_persistence_across_reopen(tmp_path):
    path = tmp_path / "c.db"
    c1 = PromptCache(path=path, backend=MockBackend())
    c1.ask("What is the capital of France?")
    c1.close()
    c2 = PromptCache(path=path, backend=MockBackend())
    try:
        assert c2.ask("What is the capital of France?").hit
    finally:
        c2.close()
