"""legato-compare: the paper's per-case table from legato-bench and
legato-baseline records (JSON files, or directories of them).

    legato-compare results/

A row per case (model, L, O, B): Legato's launch and marginal ms per step,
each engine's mean step, and each engine's mean / Legato's launch (the
paper's speedup: above 1, Legato is faster). Then per model and engine the
geometric mean of the speedups. Records with problems are marked; the
newest record of a case and engine counts.
"""

import argparse
import json
import math
import os
import sys

ENGINES = ("sglang", "vllm", "trtllm")
NAMES = {"sglang": "SGLang", "vllm": "vLLM", "trtllm": "TRT-LLM"}


def records(paths):
    for p in paths:
        files = ([os.path.join(r, f) for r, _, fs in os.walk(p) for f in sorted(fs)]
                 if os.path.isdir(p) else [p])
        for f in files:
            if not f.endswith(".json"):
                continue
            try:
                with open(f) as fh:
                    r = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(r, dict) and r.get("engine") and "ms_per_step" in r:
                yield os.path.getmtime(f), r


def table(paths):
    cases = {}
    for mtime, r in sorted(records(paths), key=lambda x: x[0]):
        key = (r["model"], r["length"], r["output"], r["batch"])
        cases.setdefault(key, {})[r["engine"]] = r
    engines = [e for e in ENGINES if any(e in c for c in cases.values())]
    head = (["model", "L", "O", "B", "Legato launch", "Legato marginal"]
            + [NAMES[e] for e in engines] + [f"speedup vs {NAMES[e]}" for e in engines])
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    speedups = {}
    for key in sorted(cases):
        c = cases[key]
        a = c.get("legato")
        row = [key[0].split("/")[-1], *map(str, key[1:])]
        mark = " (!)" if a and a.get("problems") else ""
        row += [f"{a['launch_ms']:.3f}{mark}", f"{a['marginal_ms']:.3f}"] if a else ["-", "-"]
        row += [f"{c[e]['ms_per_step']:.3f}" if e in c else "-" for e in engines]
        for e in engines:
            if a and e in c:
                s = c[e]["ms_per_step"] / a["launch_ms"]
                speedups.setdefault((key[0], e), []).append(s)
                row.append(f"{s:.2f}")
            else:
                row.append("-")
        out.append("| " + " | ".join(row) + " |")
    if speedups:
        out += ["", "| model | engine | cases | speedup (geomean, min - max) |",
                "|---|---|---|---|"]
        for (model, e), s in sorted(speedups.items()):
            g = math.exp(sum(map(math.log, s)) / len(s))
            out.append(f"| {model.split('/')[-1]} | {NAMES[e]} | {len(s)} | {g:.2f} "
                       f"({min(s):.2f} - {max(s):.2f}) |")
    return "\n".join(out), len(cases)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="legato-compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="JSON records or directories of them")
    ap.add_argument("--out", default=None, help="also write the table (Markdown) here")
    args = ap.parse_args(argv)
    text, n = table(args.paths)
    if not n:
        print("legato-compare: no legato-bench or legato-baseline records", file=sys.stderr)
        sys.exit(2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
