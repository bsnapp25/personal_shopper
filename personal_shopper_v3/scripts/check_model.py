#!/usr/bin/env python3
"""Smoke-test the real model on your Mac and print numbers for the write-up.

    python scripts/check_model.py
    python scripts/check_model.py --model mlx-community/Qwen3.5-9B-4bit   # compare precisions

Reports: load time, peak memory, latency and tokens/sec for one agent-style
JSON request, and whether the reply parsed as a valid action.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from personal_shopper import config, prompts  # noqa: E402
from personal_shopper.agent import ActionParseError, parse_action  # noqa: E402
from personal_shopper.llm import MLXBackend, peak_memory_gb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODEL)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    backend = MLXBackend(args.model)
    print(f"loading {args.model} ...")
    info = backend.load()
    print(f"  loader={info['loader']}  load_time={info['load_s']} s  peak_mem_after_load={info['peak_mem_gb']} GB")

    payload = {"task": "deal", "approved_domains": ["target.com"], "product": {
        "title": "Ninja AF101 Air Fryer, 4 Qt, Grey", "brand": "Ninja", "price": 89.99, "rating": 4.7,
        "features": ["4-quart nonstick basket"]}}
    messages = [
        {"role": "system", "content": prompts.system_prompt("deal", ["target.com"], ["search_retailer", "get_listing"])},
        {"role": "user", "content": prompts.task_message(payload)},
    ]
    for i in range(1, args.runs + 1):
        t0 = time.perf_counter()
        r = backend.generate(messages)
        dt = time.perf_counter() - t0
        try:
            action, a = parse_action(r.text)
            parsed = f"OK -> {action} {a}"
        except ActionParseError as e:
            parsed = f"FAILED ({e})"
        tps = (r.completion_tokens or 0) / dt if dt else 0
        print(f"run {i}: {dt:.2f} s  prompt_tokens={r.prompt_tokens}  completion_tokens={r.completion_tokens}"
              f"  ~{tps:.1f} tok/s  peak_mem={peak_memory_gb()} GB")
        print(f"   reply: {r.text.strip()[:200]!r}")
        print(f"   parse: {parsed}")


if __name__ == "__main__":
    main()
