"""Paraphrase benchmark: the same questions, reworded, should hit.

The benchmark asks 12 prompts — 6 originals and 6 paraphrases of them —
plus a negation pair that must NOT share an answer. A good cache serves
the paraphrases from cache (6 backend calls instead of 12) while the
negation pair still costs a fresh call.
"""

from __future__ import annotations

from .cache import PromptCache

BENCHMARK_PROMPTS = [
    "Explain photosynthesis in simple terms",
    "Explain photosynthesis simply",
    "What is a Python list?",
    "Can you describe Python lists for me?",
    "What is the capital of France?",
    "Tell me the capital city of France",
    "How do I boil an egg?",
    "How long do I boil an egg for?",
    "How do I sort a list in Python?",
    "Show me how to sort a list in Python",
    "Explain how to make a Python dictionary",
    "How do I make a dictionary in Python?",
]

NEGATION_PAIR = (
    "How do I sort a list in Python?",
    "How do I not sort a list in Python?",
)


def run_benchmark(cache: PromptCache) -> dict:
    """Run the benchmark against *cache* (fresh or existing) and report."""
    hits = 0
    tokens_saved = 0
    for prompt in BENCHMARK_PROMPTS:
        result = cache.ask(prompt)
        if result.hit:
            hits += 1
            tokens_saved += result.tokens_saved
    # Negation guard: the negated prompt must be a miss.
    negated = cache.ask(NEGATION_PAIR[1])
    guard_passed = not negated.hit
    stats = cache.stats()
    total = len(BENCHMARK_PROMPTS)
    return {
        "prompts": total,
        "hits": hits,
        "hit_rate": round(hits / total, 4),
        "backend_calls": stats.backend_calls,
        "tokens_saved": tokens_saved,
        "usd_saved": round(stats.usd_saved, 4),
        "negation_guard_passed": guard_passed,
    }
