from semcache.benchmark import BENCHMARK_PROMPTS, run_benchmark
from semcache.cache import PromptCache
from semcache.cli import main
from semcache.mock_backend import MockBackend


def test_benchmark_hits_paraphrases_and_guards_negation(tmp_path):
    cache = PromptCache(path=tmp_path / "c.db", backend=MockBackend())
    try:
        report = run_benchmark(cache)
        assert report["prompts"] == len(BENCHMARK_PROMPTS) == 12
        # 6 paraphrases should hit; 6 originals are misses.
        assert report["hits"] == 6, report
        assert report["hit_rate"] == 0.5
        assert report["backend_calls"] == 7, report  # 6 originals + 1 negated
        assert report["negation_guard_passed"] is True
        assert report["tokens_saved"] > 0
    finally:
        cache.close()


def test_cli_ask_stats_clear(tmp_path, capsys):
    db = str(tmp_path / "c.db")
    assert main(["--db", db, "ask", "What is the capital of France?"]) == 0
    out = capsys.readouterr().out
    assert "Paris" in out
    assert "MISS" in out
    assert main(["--db", db, "ask", "What is the capital of France?"]) == 0
    assert "HIT" in capsys.readouterr().out
    assert main(["--db", db, "stats"]) == 0
    assert "hit rate" in capsys.readouterr().out
    assert main(["--db", db, "clear"]) == 0
    assert "cache cleared" in capsys.readouterr().out


def test_cli_benchmark_and_export(tmp_path, capsys):
    db = str(tmp_path / "c.db")
    assert main(["--db", db, "benchmark"]) == 0
    assert "hit rate: 50.0%" in capsys.readouterr().out
    out_path = tmp_path / "export.json"
    assert main(["--db", db, "export", "--out", str(out_path)]) == 0
    assert out_path.exists()
    assert "Paris" in out_path.read_text()


def test_mock_backend_is_deterministic():
    backend = MockBackend()
    assert backend("What is the capital of France?") == backend(
        "What is the capital of France?")
    assert backend.calls == 2
