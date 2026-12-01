"""Command-line interface: ``semcache ask|stats|clear|benchmark|export``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import BENCHMARK_PROMPTS, run_benchmark
from .cache import DEFAULT_PRICE_PER_1K_USD, DEFAULT_THRESHOLD, PromptCache
from .mock_backend import MockBackend

DEMO_IDEA = "semantic prompt cache demo"


def _cache(args: argparse.Namespace) -> PromptCache:
    return PromptCache(
        path=args.db, backend=MockBackend(), threshold=args.threshold,
        max_entries=args.max_entries,
        price_per_1k_usd=args.price,
    )


def _print_stats(cache: PromptCache) -> None:
    s = cache.stats()
    print(f"entries:        {s.entries}")
    print(f"hits:           {s.hits}")
    print(f"misses:         {s.misses}")
    print(f"hit rate:       {s.hit_rate:.1%}")
    print(f"backend calls:  {s.backend_calls}")
    print(f"tokens saved:   {s.tokens_saved} (estimate)")
    print(f"USD saved:      ${s.usd_saved:.4f}")
    print(f"avg similarity: {s.avg_similarity_on_hit:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="semcache",
        description="Offline, embedding-free semantic prompt cache.",
    )
    parser.add_argument("--db", default="semcache.db", help="SQLite cache file")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-entries", type=int, default=1000)
    parser.add_argument("--price", type=float, default=DEFAULT_PRICE_PER_1K_USD,
                        help="USD per 1k tokens for savings reports")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Ask a prompt (cached when possible)")
    p_ask.add_argument("prompt", help="The prompt to answer")
    sub.add_parser("stats", help="Show cache statistics")
    sub.add_parser("clear", help="Empty the cache")
    sub.add_parser("benchmark", help="Run the paraphrase benchmark")
    p_exp = sub.add_parser("export", help="Export cached entries as JSON")
    p_exp.add_argument("--out", default="cache-export.json")

    args = parser.parse_args(argv)
    cache = _cache(args)
    try:
        if args.command == "ask":
            result = cache.ask(args.prompt)
            print(result.response)
            print()
            tag = "HIT" if result.hit else "MISS"
            print(f"[{tag}] similarity={result.similarity:.3f} "
                  f"tokens_saved={result.tokens_saved} "
                  f"usd_saved=${result.usd_saved:.4f}")
            if result.matched_prompt:
                print(f"matched: {result.matched_prompt!r}")
            return 0
        if args.command == "stats":
            _print_stats(cache)
            return 0
        if args.command == "clear":
            cache.clear()
            print("cache cleared")
            return 0
        if args.command == "benchmark":
            report = run_benchmark(cache)
            print(f"prompts: {report['prompts']}  hits: {report['hits']} "
                  f"hit rate: {report['hit_rate']:.1%}")
            print(f"backend calls: {report['backend_calls']} "
                  f"(without cache: {report['prompts']})")
            print(f"tokens saved: {report['tokens_saved']} (estimate)  "
                  f"USD saved: ${report['usd_saved']:.4f}")
            print(f"negation guard: {report['negation_guard_passed']}")
            return 0
        if args.command == "export":
            entries = cache.store.all_entries()
            data = [{
                "prompt": e.prompt, "response": e.response,
                "hits": e.hits, "prompt_tokens": e.prompt_tokens,
                "response_tokens": e.response_tokens,
            } for e in entries]
            Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"exported {len(data)} entries to {args.out}")
            return 0
    finally:
        cache.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
