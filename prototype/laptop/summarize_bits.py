"""
Counts a board_bits_log.csv made by laptop_demo.py (every picture sent to the board).

For every bit size it prints: how many pictures, how many answered right,
and the average time the BOARD needed to quantize the picture and to do all its work.

Run:
    python3 summarize_bits.py board_bits_log.csv
"""
import csv
import sys
from collections import defaultdict


def avg(values):
    values = [float(v) for v in values if v not in ("", None)]
    return sum(values) / len(values) if values else float("nan")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "board_bits_log.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("The log is empty.")
    by_bits = defaultdict(list)
    for r in rows:
        by_bits[int(r["bits"])].append(r)
    print(f"{len(rows)} pictures in {path}\n")
    print(f"{'bits':>4} {'pictures':>9} {'right':>10} {'quantize (us)':>14} {'model (ms)':>11} {'all work (ms)':>14}")
    for b in sorted(by_bits, reverse=True):
        g = by_bits[b]
        graded = [r for r in g if r["correct"] != ""]
        right = f"{sum(int(r['correct']) for r in graded)}/{len(graded)}" if graded else "-"
        print(f"{b:>4} {len(g):>9} {right:>10} {avg(r['quant_us'] for r in g):>14.0f} "
              f"{avg(r['model_ms'] for r in g):>11.0f} {avg(r['proc_ms'] for r in g):>14.0f}")
    print("\nBy scene:")
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)
    for sc, g in by_scene.items():
        graded = [r for r in g if r["correct"] != ""]
        right = f"{sum(int(r['correct']) for r in graded)}/{len(graded)}" if graded else "-"
        print(f"  {sc:<14} {len(g):>3} pictures, right {right}")
    print("\nNote: with few pictures, differences of a few answers are just luck.")


if __name__ == "__main__":
    main()
