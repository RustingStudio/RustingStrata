"""Recheck saved responses and print median [min, max] across controlled trials."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from check_code import check
from workload import check_reuse, check_tool, make_request


def records(path):
    if path.is_dir():
        for file in sorted(path.glob("*k-r*.json")):
            yield json.loads(file.read_text(encoding="utf8"))
    else:
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                yield json.loads(line)


def describe(values):
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]" if values else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Runner output directory or published JSONL")
    parser.add_argument("--require-all-pass", action="store_true", help="Also fail on a recorded model-answer failure")
    args = parser.parse_args()
    groups = defaultdict(list)
    failures = 0
    verdict_changes = 0
    for r in records(args.input):
        if r.get("kind", "controlled") != "controlled":
            continue
        depth, rep = r["depth_k"], r["rep"]
        try:
            check_tool(r["tool_turn"], depth, make_request(depth)[1])
            check_reuse(r["tool_turn"], r["code_turn"])
            check(r["code_turn"])
            correct = True
        except (KeyError, ValueError, TypeError, SyntaxError, IndexError) as exc:
            print(f"{depth}K rep {rep}: {r.get('error') or exc}")
            failures += 1
            correct = False
        if r.get("passed") is not correct:
            verdict_changes += 1
            print(f"{depth}K rep {rep}: saved verdict {r.get('passed')} differs from replay {correct}")
        groups[depth, r["chunk"]].append((r, correct))
    print("window / chunk | passes/runs | cold TTFT (s) | prefill (tok/s) | warm TTFT (s) | valid code (tok/s)")
    for (depth, chunk), rows in sorted(groups.items()):
        cold = [r["tool_turn"] for r, _ in rows if r.get("tool_turn")]
        warm = [r["code_turn"] for r, ok in rows if ok]
        print(f"{depth}K / {chunk} | {len(warm)}/{len(rows)} |", " | ".join((
            describe([t["ttft_seconds"] for t in cold]),
            describe([t["timings"]["prompt_per_second"] for t in cold]),
            describe([t["ttft_seconds"] for t in warm]),
            describe([t["timings"]["predicted_per_second"] for t in warm]),
        )))
    return int(not groups or verdict_changes > 0 or (args.require_all_pass and failures > 0))


if __name__ == "__main__":
    raise SystemExit(main())
