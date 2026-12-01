"""Minimal usage example: wrap any backend callable in the cache."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from semcache.cache import PromptCache
from semcache.mock_backend import MockBackend

if __name__ == "__main__":
    # Swap MockBackend() for your own callable, e.g. an OpenAI client:
    #   backend = lambda prompt: client.chat(prompt)
    with PromptCache(path="example-cache.db", backend=MockBackend()) as cache:
        print(cache.ask("What is the capital of France?").response)
        print(cache.ask("Tell me the capital city of France").response)  # HIT
        print(cache.stats())
