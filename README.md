# Semantic Prompt Cache

**Stop paying twice for the same question.** An offline, embedding-free semantic prompt cache for LLM apps: ask a question once, and reworded versions of it are answered from cache — no model call, no tokens, no cost. Pure Python standard library, no API key, no downloads.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-35%2F35-brightgreen)](#tests)

## Why this exists

LLM calls are billed per token, and users re-ask the same question in different words all day: *"What is a Python list?"*, *"Can you describe Python lists for me?"*, *"What are Python lists?"* A naive exact-match cache misses every rewording. An embedding-based cache needs a model, a download, and a vector store. This cache sits in between: **deterministic, embedding-free semantic matching** that runs anywhere Python runs, with zero dependencies.

## Demo results

```
Backend calls: 7 for 13 prompts (without cache: 13)
Hit rate: 46.2%  Tokens saved: 242 (estimate)  USD saved: $0.0005
Negation guard: PASS
```

The 12-prompt paraphrase benchmark: **6/6 paraphrases hit, 6/6 originals miss** (hit rate 50%), and the negation probe — *"How do I not sort a list in Python?"* — correctly misses instead of returning the opposite answer.

## How matching works

No embeddings, no model. Similarity combines four deterministic signals:

| Signal | Weight | What it catches |
|---|---|---|
| Word unigram cosine | 0.25 | Shared vocabulary |
| Word bigram cosine | 0.10 | Shared phrasing / word order |
| Character 3-gram cosine | 0.25 | Typos, spelling variants, morphology |
| Content-word Dice | 0.40 | Shared topic words, after stopword removal, synonym expansion and light stemming |

Two safety features make it trustworthy:

- **Negation guard** — if exactly one side negates (*not / no / never / without*), similarity is 0. Opposite questions never share an answer.
- **Synonym expansion** — a small bundled map (*explain ~ describe ~ tell*, *make ~ create ~ build*) so genuine rewordings match without an embedding model.

Default threshold is **0.55** (tunable with `--threshold`).

### Honest limitation

A *total* rewrite that shares only the topic word does not reach the threshold — e.g. *"Explain photosynthesis in simple terms"* vs *"How does photosynthesis work? Tell me simply"* scores 0.50 and misses. An embedding-free cache serves near-paraphrases, not full rewrites. That trade-off is tested (`test_full_rewrite_is_a_documented_miss`) and stated here on purpose.

## Features

- **Exact match first, semantic match second** — normalised exact matches (case, punctuation, contractions) always hit at similarity 1.0.
- **SQLite persistence** — cached answers survive restarts; stats are cumulative.
- **TTL per entry** — stale answers expire automatically.
- **LRU + LFU eviction** — `--max-entries` caps the cache (default 1000); least-recently-hit, least-used entries go first.
- **Token & cost accounting** — every hit reports the tokens and dollars it saved (deterministic token estimate, labelled as such).
- **Pluggable backend** — wrap any callable `prompt -> response` (an OpenAI client, a local model). A deterministic mock backend is bundled for offline demos and tests.
- **Warm-up** — pre-load prompt/response pairs without calling the backend.
- **CLI + library** — `semcache ask|stats|clear|benchmark|export`, or `PromptCache` in your own code.

## Quick start

```bash
pip install -e .
semcache ask "What is the capital of France?"
semcache ask "Tell me the capital city of France"   # HIT — no backend call
semcache stats
semcache benchmark
semcache export --out cache-export.json
```

```python
from semcache.cache import PromptCache
from semcache.mock_backend import MockBackend

# Swap MockBackend() for your own backend, e.g. an OpenAI client:
#   backend = lambda prompt: client.chat(prompt)
with PromptCache(path="cache.db", backend=MockBackend()) as cache:
    result = cache.ask("What is a Python list?")
    print(result.response, result.hit, result.tokens_saved)
    print(cache.stats())
```

## Project layout

```
src/semcache/
  normalize.py    prompt canonicalisation (case, punctuation, contractions)
  similarity.py   embedding-free similarity + synonym map + negation guard
  tokens.py       deterministic token estimator + cost math
  store.py        SQLite store (entries, TTL, LRU/LFU eviction, counters)
  cache.py        PromptCache: exact -> semantic -> backend
  mock_backend.py deterministic offline backend for demos/tests
  benchmark.py    12-prompt paraphrase benchmark + negation probe
  cli.py          semcache ask|stats|clear|benchmark|export
demo.py           scripted demo (13 prompts, prints hit/miss + savings)
examples/usage.py minimal library example
tests/            35 tests
```

## Tests

```bash
pip install -r requirements.txt
python -m pytest tests -q
# 35 passed
python demo.py
```

Verified twice, the second time in a fresh virtualenv, with identical demo output.

## Token-efficiency context

This is the second token-efficiency project in the series (T2), after the Token Squeezer (#6, prompt compression) and the Token-Efficient RAG Retriever (#7, retrieval-side savings). Where those two *spend fewer tokens per call*, this one *avoids the call entirely* — the three compose: compress the prompt, retrieve minimally, and cache the answer.

## License

MIT — see [LICENSE](LICENSE).
