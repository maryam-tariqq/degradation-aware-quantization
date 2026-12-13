#!/usr/bin/env python3
"""Counts the answers in board_log.csv (made by laptop_demo.py, key t).

Shows, for every kind of picture (clear, dark, blur, ...):
  - how many pictures each model got right
and then for the whole log:
  - the "quality rule" (the board's if/else on brightness and sharpness)
  - the "confidence rule" (use INT8; if it is unsure, also use FP32)
with their accuracy and average time.

Usage:  python summarize_log.py board_log.csv
Change the numbers below to try other rules (no need to touch the board).
"""
import csv
import sys
from collections import defaultdict

# The same rule as in the board program. Change to test other numbers.
DARK_BELOW = 60
BLURRY_BELOW = 40
SLIGHT_BELOW = 120
# The confidence rule: INT8's "person" chance between these two numbers counts as "unsure".
UNSURE_LOW = 0.35
UNSURE_HIGH = 0.65


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def get(row, model):
    ans = row.get(model + "_answer", "")
    if not ans:
        return None
    return {"answer": ans, "conf": num(row.get(model + "_conf")), "ms": num(row.get(model + "_ms"))}


def quality_rule(row):
    b, s = num(row["bright"]), num(row["sharp"])
    if b is None or s is None:
        return "int8"
    if b < DARK_BELOW or s < BLURRY_BELOW:
        return "fp32"
    if s < SLIGHT_BELOW:
        return "int16"
    return "int8"


def main(path):
    rows = [r for r in csv.DictReader(open(path)) if r.get("truth")]
    if not rows:
        sys.exit("No rows with a truth label in " + path)
    print("%d labelled pictures\n" % len(rows))

    models = ["fp32", "int16", "int8"]
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)

    print("%-14s %5s  %-9s %-9s %-9s" % ("picture", "n", "FP32", "INT16", "INT8"))
    totals = {m: [0, 0] for m in models}
    for scene, rs in sorted(by_scene.items()):
        cells = []
        for m in models:
            n = ok = 0
            for r in rs:
                g = get(r, m)
                if g:
                    n += 1
                    ok += g["answer"] == r["truth"]
            totals[m][0] += ok
            totals[m][1] += n
            cells.append("%d/%d" % (ok, n) if n else "-")
        print("%-14s %5d  %-9s %-9s %-9s" % (scene, len(rs), *cells))
    print("%-14s %5d  %-9s %-9s %-9s" % ("ALL", len(rows), *["%d/%d" % tuple(totals[m]) if totals[m][1] else "-" for m in models]))

    # Rules, worked out from the logged answers (no board needed).
    q_ok = q_n = q_ms = 0
    c_ok = c_n = c_ms = c_triggered = 0
    for r in rows:
        g = {m: get(r, m) for m in models}
        choice = quality_rule(r)
        if g[choice]:
            q_n += 1
            q_ok += g[choice]["answer"] == r["truth"]
            q_ms += g[choice]["ms"] or 0
        if g["int8"] and g["fp32"]:
            c_n += 1
            conf = g["int8"]["conf"]
            unsure = conf is not None and UNSURE_LOW <= conf <= UNSURE_HIGH
            final = g["fp32"] if unsure else g["int8"]
            c_triggered += unsure
            c_ok += final["answer"] == r["truth"]
            c_ms += (g["int8"]["ms"] or 0) + ((g["fp32"]["ms"] or 0) if unsure else 0)

    print("\nRules (worked out from the log):")
    if q_n:
        print("  quality rule (bright < %g or sharp < %g -> FP32, sharp < %g -> INT16, else INT8):"
              % (DARK_BELOW, BLURRY_BELOW, SLIGHT_BELOW))
        print("      right %d of %d (%.0f%%), average time %.0f ms" % (q_ok, q_n, 100 * q_ok / q_n, q_ms / q_n))
    if c_n:
        print("  confidence rule (INT8 unsure when its chance is %.2f to %.2f -> also run FP32):"
              % (UNSURE_LOW, UNSURE_HIGH))
        print("      right %d of %d (%.0f%%), average time %.0f ms, FP32 needed for %d of %d pictures"
              % (c_ok, c_n, 100 * c_ok / c_n, c_ms / c_n, c_triggered, c_n))
    print("\nA handful of pictures is NOT proof. Differences of a few pictures are noise;"
          " use 20+ per kind of picture.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
