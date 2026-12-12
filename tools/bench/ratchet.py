#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Performance ratchet and regression checker for barygrad_bench JSON outputs.

Usage:
  # Record a new baseline (overwrites baseline):
  python3 tools/bench/ratchet.py record --input out/bench.json --baseline benchmarks/baselines/linux-cpu.json

  # Ratchet baseline (only tightens entries that improved by >= --min-improvement):
  python3 tools/bench/ratchet.py ratchet --input out/bench.json --baseline benchmarks/baselines/linux-cpu.json

  # Check current run against baseline (exits 1 if any benchmark regresses > --max-regression):
  python3 tools/bench/ratchet.py check --input out/bench.json --baseline benchmarks/baselines/linux-cpu.json --max-regression 0.15
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_benchmarks(path: Path) -> tuple[dict, dict[str, dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in data.get("benchmarks", [])}
    return data, by_name


def cmd_record(args: argparse.Namespace) -> int:
    src = Path(args.input)
    dst = Path(args.baseline)
    dst.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(src.read_text(encoding="utf-8"))
    dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded {len(data.get('benchmarks', []))} benchmarks to {dst}")
    return 0


def cmd_ratchet(args: argparse.Namespace) -> int:
    src = Path(args.input)
    dst = Path(args.baseline)
    if not dst.exists():
        return cmd_record(args)

    base_data, base_map = load_benchmarks(dst)
    _, cur_map = load_benchmarks(src)

    updated = 0
    added = 0
    new_list: list[dict] = []

    for name, base_entry in base_map.items():
        if name in cur_map:
            cur_ms = cur_map[name]["median_ms"]
            base_ms = base_entry["median_ms"]
            if base_ms > 0.0 and cur_ms <= base_ms * (1.0 - args.min_improvement):
                print(f"[RATCHET] {name}: {base_ms:.3f} ms -> {cur_ms:.3f} ms ({(cur_ms - base_ms) / base_ms * 100:+.1f}%)")
                new_list.append(cur_map[name])
                updated += 1
            else:
                new_list.append(base_entry)
        else:
            new_list.append(base_entry)

    for name, cur_entry in cur_map.items():
        if name not in base_map:
            print(f"[ADD]     {name}: {cur_entry['median_ms']:.3f} ms")
            new_list.append(cur_entry)
            added += 1

    base_data["benchmarks"] = new_list
    dst.write_text(json.dumps(base_data, indent=2) + "\n", encoding="utf-8")
    print(f"Ratchet complete: {updated} tightened, {added} added -> {dst}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    _, base_map = load_benchmarks(Path(args.baseline))
    _, cur_map = load_benchmarks(Path(args.input))

    regressions: list[str] = []
    candidates: list[str] = []

    header = f"{'Benchmark':<34} {'Baseline(ms)':>13} {'Current(ms)':>13} {'Delta':>9}  {'Status'}"
    print(header)
    print("-" * len(header))

    for name, cur in cur_map.items():
        cur_ms = cur["median_ms"]
        if name not in base_map:
            print(f"{name:<34} {'(new)':>13} {cur_ms:>13.3f} {'n/a':>9}  NEW")
            continue
        base_ms = base_map[name]["median_ms"]
        delta = (cur_ms - base_ms) / base_ms if base_ms > 0.0 else 0.0
        if delta > args.max_regression:
            status = "REGRESSION"
            regressions.append(f"{name} ({delta * 100:+.1f}%)")
        elif delta <= -0.10:
            status = "IMPROVED (ratchet candidate)"
            candidates.append(name)
        else:
            status = "OK"
        print(f"{name:<34} {base_ms:>13.3f} {cur_ms:>13.3f} {delta * 100:>+8.1f}%  {status}")

    if candidates:
        print(f"\nRatchet candidates (>=10% faster): {', '.join(candidates)}")
        print("Run `python3 tools/bench/ratchet.py ratchet ...` to lock in these gains.")

    if regressions:
        print(f"\nFAIL: Performance regression > {args.max_regression * 100:.0f}% detected: {', '.join(regressions)}", file=sys.stderr)
        return 1

    print("\nPASS: All benchmarks within ratchet tolerance.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Barygrad performance ratchet tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record a fresh baseline JSON")
    p_rec.add_argument("--input", required=True)
    p_rec.add_argument("--baseline", required=True)
    p_rec.set_defaults(func=cmd_record)

    p_rat = sub.add_parser("ratchet", help="Tighten baseline entries that improved")
    p_rat.add_argument("--input", required=True)
    p_rat.add_argument("--baseline", required=True)
    p_rat.add_argument("--min-improvement", type=float, default=0.05)
    p_rat.set_defaults(func=cmd_ratchet)

    p_chk = sub.add_parser("check", help="Check current results against baseline")
    p_chk.add_argument("--input", required=True)
    p_chk.add_argument("--baseline", required=True)
    p_chk.add_argument("--max-regression", type=float, default=0.15)
    p_chk.set_defaults(func=cmd_check)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
