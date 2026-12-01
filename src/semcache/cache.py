"""The cache itself: exact match, then semantic match, then backend.

Lookup order, in full:
1. Normalised exact match (case / punctuation / contraction noise).
2. Best semantic match above ``threshold`` (embedding-free similarity).
3. Miss — call the backend, store the answer, count the cost.

A hit saves the whole backend call: prompt tokens + response tokens
that would have been spent, at the configured price. A negation
mismatch can never be a hit (see :mod:`semcache.similarity`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .mock_backend import MockBackend
from .normalize import is_empty, normalize
from .similarity import similarity
from .store import Entry, Store
from .tokens import count_tokens, estimate_cost_usd

DEFAULT_THRESHOLD = 0.55
DEFAULT_MAX_ENTRIES = 1000
DEFAULT_PRICE_PER_1K_USD = 0.002  # typical cheap-model input price


@dataclass
class CacheResult:
    response: str
    hit: bool
    matched_prompt: str | None
    similarity: float
    tokens_saved: int
    usd_saved: float
    backend_calls: int


@dataclass
class CacheStats:
    entries: int
    hits: int
    misses: int
    hit_rate: float
    backend_calls: int
    tokens_saved: int
    usd_saved: float
    avg_similarity_on_hit: float


class PromptCache:
    """Semantic prompt cache backed by SQLite, usable as a context manager."""

    def __init__(self, path: str | Path = "semcache.db",
                 backend=None, threshold: float = DEFAULT_THRESHOLD,
                 max_entries: int = DEFAULT_MAX_ENTRIES,
                 ttl_seconds: float | None = None,
                 price_per_1k_usd: float = DEFAULT_PRICE_PER_1K_USD):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.price_per_1k_usd = price_per_1k_usd
        self.backend = backend if backend is not None else MockBackend()
        self.store = Store(path)
        self._hits = 0
        self._hit_similarity_sum = 0.0

    def __enter__(self) -> "PromptCache":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.store.close()

    # -- core -----------------------------------------------------------
    def ask(self, prompt: str) -> CacheResult:
        if is_empty(prompt):
            raise ValueError("prompt must not be empty")
        now = time.time()
        self.store.delete_expired(now)
        norm = normalize(prompt)

        exact = self.store.get_by_normalized(norm)
        if exact is not None and not exact.expired(now):
            return self._hit(exact, 1.0, now)

        best: Entry | None = None
        best_score = 0.0
        for entry in self.store.all_entries():
            score = similarity(prompt, entry.prompt)
            if score > best_score:
                best, best_score = entry, score
        if best is not None and best_score >= self.threshold:
            return self._hit(best, best_score, now)

        response = self.backend(prompt)
        self.store.bump_counter("backend_calls")
        entry = self.store.put(prompt, response, ttl_seconds=self.ttl_seconds, now=now)
        self.store.evict_lru(self.max_entries)
        return CacheResult(
            response=response, hit=False, matched_prompt=None,
            similarity=0.0, tokens_saved=0, usd_saved=0.0,
            backend_calls=self.store.get_counter("backend_calls"),
        )

    def _hit(self, entry: Entry, score: float, now: float) -> CacheResult:
        self.store.record_hit(entry.id, now)
        self._hits += 1
        self._hit_similarity_sum += score
        saved = entry.prompt_tokens + entry.response_tokens
        return CacheResult(
            response=entry.response, hit=True, matched_prompt=entry.prompt,
            similarity=score, tokens_saved=saved,
            usd_saved=estimate_cost_usd(saved, self.price_per_1k_usd),
            backend_calls=self.store.get_counter("backend_calls"),
        )

    def warm(self, prompt: str, response: str) -> None:
        """Pre-load one prompt/response pair without calling the backend."""
        self.store.put(prompt, response, ttl_seconds=self.ttl_seconds)
        self.store.evict_lru(self.max_entries)

    def clear(self) -> None:
        for entry in self.store.all_entries():
            self.store.delete(entry.id)

    # -- reporting ------------------------------------------------------
    def stats(self) -> CacheStats:
        entries = self.store.all_entries()
        misses = self.store.get_counter("backend_calls")
        hits = self._hits
        # Hits from earlier sessions are recorded on entries themselves.
        stored_hits = sum(e.hits for e in entries)
        total_hits = max(hits, stored_hits)
        total = total_hits + misses
        tokens_saved = sum(
            (e.prompt_tokens + e.response_tokens) * e.hits for e in entries
        )
        return CacheStats(
            entries=len(entries), hits=total_hits, misses=misses,
            hit_rate=round(total_hits / total, 4) if total else 0.0,
            backend_calls=misses, tokens_saved=tokens_saved,
            usd_saved=estimate_cost_usd(tokens_saved, self.price_per_1k_usd),
            avg_similarity_on_hit=round(
                self._hit_similarity_sum / hits, 4) if hits else 0.0,
        )
