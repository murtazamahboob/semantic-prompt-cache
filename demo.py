"""Demo: ask 13 prompts — originals, paraphrases, an unrelated one and a negation.

Run:  python demo.py [--out outputs]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from semcache.benchmark import BENCHMARK_PROMPTS, NEGATION_PAIR
from semcache.cache import PromptCache
from semcache.mock_backend import MockBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo the Semantic Prompt Cache.")
    parser.add_argument("--out", default=None, help="Write a report to this directory.")
    args = parser.parse_args()

    cache = PromptCache(path=":memory:", backend=MockBackend())
    print("Semantic Prompt Cache — demo (offline, mock backend)\n")
    for prompt in BENCHMARK_PROMPTS:
        result = cache.ask(prompt)
        tag = "HIT " if result.hit else "MISS"
        print(f"[{tag}] sim={result.similarity:.3f} saved={result.tokens_saved:3d}  {prompt}")
    negated = cache.ask(NEGATION_PAIR[1])
    print(f"[{'HIT ' if negated.hit else 'MISS'}] sim={negated.similarity:.3f} saved={negated.tokens_saved:3d}  {NEGATION_PAIR[1]}  <- negation, must miss")
    print()
    stats = cache.stats()
    print(f"Backend calls: {stats.backend_calls} for {len(BENCHMARK_PROMPTS) + 1} prompts "
          f"(without cache: {len(BENCHMARK_PROMPTS) + 1})")
    print(f"Hit rate: {stats.hit_rate:.1%}  Tokens saved: {stats.tokens_saved} (estimate)  "
          f"USD saved: ${stats.usd_saved:.4f}")
    print(f"Negation guard: {'PASS' if not negated.hit else 'FAIL'}")
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "prompts": len(BENCHMARK_PROMPTS) + 1,
            "backend_calls": stats.backend_calls,
            "hit_rate": stats.hit_rate,
            "tokens_saved": stats.tokens_saved,
            "usd_saved": stats.usd_saved,
            "negation_guard_passed": not negated.hit,
        }
        (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nReport written to {out_dir}/summary.json")
    cache.close()


if __name__ == "__main__":
    main()
