"""Deterministic mock LLM backend for offline demos and tests.

A real deployment plugs in any callable ``prompt -> response`` (an
OpenAI-compatible client, a local model, ...). The mock answers from a
small intent bank so the cache can be demonstrated and benchmarked
with zero network and zero cost, and every run is reproducible.
"""

from __future__ import annotations

from .normalize import normalize

_INTENTS: list[tuple[tuple[str, ...], str]] = [
    (("photosynthesis",), "Photosynthesis is how green plants turn sunlight, water and carbon dioxide into glucose and oxygen, using chlorophyll in their leaves."),
    (("python", "list"), "In Python, a list is an ordered, mutable collection written with square brackets, e.g. fruits = ['apple', 'banana']. Use append() to add items and indexing to read them."),
    (("python", "dict", "dictionary"), "A Python dict maps keys to values, e.g. {'name': 'Ayesha', 'age': 22}. Look values up by key; use .get() to avoid KeyError on a missing key."),
    (("capital", "france"), "The capital of France is Paris."),
    (("boil", "water", "egg"), "To boil an egg, place it in cold water, bring it to a boil, then simmer for 6 minutes for a soft yolk or 10 minutes for a hard yolk, and cool it in cold water."),
    (("sort",), "Sorting orders items by a key. Python's sorted() uses Timsort, which runs in O(n log n) time and is stable, so equal items keep their original order."),
]


class MockBackend:
    """Callable backend with a call counter (so savings are measurable)."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        text = normalize(prompt)
        for keywords, answer in _INTENTS:
            if all(k in text for k in keywords):
                return answer
        topic = text.split()[0] if text else "that"
        return (
            f"Here is a short, general answer about {topic}: the key idea is "
            "to break the problem into small steps, check each one, and keep "
            "only what the evidence supports."
        )
