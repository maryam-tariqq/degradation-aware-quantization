"""
IMAGE QUANTIZATION TEST: how many bits does each PIXEL really need?

Normal picture pixel = 8 bits = 256 levels. We round every pixel to fewer levels
(6 bits = 64 levels, 4 bits = 16, 2 bits = 4, 1 bit = 2) and see how many answers stay right.

Order of work for every picture (this is the same order as on the board):
    1. take the picture, 2. damage it (blur / dark / noise / jpeg) or keep it clear,
    3. round the pixels to fewer levels (SAME rule as the board's quantizeImage),
    4. FP32 / INT16 / INT8 model answers.
Every model sees exactly the same pictures.

Run (same folders as compare_formats.py, on Kaggle or on a laptop):
    python image_bits_test.py --pics eval_pictures --models robust_models --csv image_bits.csv

Quick try first (a few minutes):
    python image_bits_test.py --pics eval_pictures --models robust_models --limit 200 --few
"""
import argparse
import csv
import math
import os

import numpy as np

from compare_formats import FILES, FORMATS, LEVELS, Runner, degrade, load_pictures

BITS = [8, 6, 5, 4, 3, 2, 1]
FEW_LEVELS = ["clear", "blur 2.0", "dark x0.3", "noise 20", "jpeg q30"]


def make_table(bits):
    """Answer for every possible pixel value 0..255. EXACT copy of the board's rule (integer maths)."""
    if bits >= 8:
        return np.arange(256, dtype=np.uint8)
    top = (1 << bits) - 1
    table = np.empty(256, dtype=np.uint8)
    for v in range(256):
        level = (v * top + 127) // 255                  # which of the 2**bits levels is closest
        table[v] = (level * 255 + top // 2) // top      # back to 0..255
    return table


def quantize_pixels(img, table):
    return table[img]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pics", required=True)
    ap.add_argument("--models", required=True, help="folder with model_fp32/int16/int8.tflite")
    ap.add_argument("--limit", type=int, default=0, help="use at most this many pictures")
    ap.add_argument("--few", action="store_true", help="only 5 damage levels (much faster)")
    ap.add_argument("--csv", default="image_bits.csv")
    args = ap.parse_args()

    runners = {f: Runner(os.path.join(args.models, FILES[f])) for f in FORMATS}
    pics, labels = load_pictures(args.pics, args.limit)
    n = len(pics)
    truth = labels.astype(bool)
    wobble = 196.0 * math.sqrt(0.8 * 0.2 / n)
    print(f"{n} pictures ({int(labels.sum())} person, {int((1 - labels).sum())} non-person).")
    print(f"Differences smaller than about {wobble:.1f} points are normal wobble.\n")

    tables = {b: make_table(b) for b in BITS}
    levels = [l for l in LEVELS if (not args.few or l[0] in FEW_LEVELS)]

    print(f"{'damage':<11}{'pixel bits':>11}{'FP32':>8}{'INT16':>8}{'INT8':>8}")
    rows, acc_table = [], {}
    for dname, kind, s in levels:
        damaged = [degrade(p, kind, s, i) for i, p in enumerate(pics)]
        for bits in BITS:
            small = [quantize_pixels(p, tables[bits]) for p in damaged]
            acc = {f: 100.0 * float(((runners[f].person_scores(small, 1) > 0.5) == truth).mean()) for f in FORMATS}
            acc_table[(dname, bits)] = acc
            print(f"{dname:<11}{bits:>11}{acc['FP32']:8.1f}{acc['INT16']:8.1f}{acc['INT8']:8.1f}", flush=True)
            rows.append([dname, bits] + [round(acc[f], 2) for f in FORMATS])

    # ---- the answer we need for the board's rule ----
    print("\nFEWEST BITS that stay within normal wobble of the 8-bit answer (INT8 model):")
    print(f"{'damage':<11}{'8-bit result':>13}{'fewest bits':>13}")
    for dname, _, _ in levels:
        base = acc_table[(dname, 8)]["INT8"]
        ok = [b for b in BITS if acc_table[(dname, b)]["INT8"] >= base - wobble]
        # fewest bits such that this bit size AND every larger one are still fine
        fewest = 8
        for b in sorted(BITS, reverse=True):
            if acc_table[(dname, b)]["INT8"] >= base - wobble:
                fewest = b
            else:
                break
        print(f"{dname:<11}{base:13.1f}{fewest:13d}")

    print("\nAVERAGE over all DAMAGED levels, per bit size:")
    damaged_levels = [l[0] for l in levels if l[1] is not None]
    for bits in BITS:
        avg = {f: np.mean([acc_table[(d, bits)][f] for d in damaged_levels]) for f in FORMATS} if damaged_levels else {}
        if avg:
            print(f"  {bits} bits   FP32 {avg['FP32']:.1f}%   INT16 {avg['INT16']:.1f}%   INT8 {avg['INT8']:.1f}%")

    with open(args.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["damage", "pixel_bits", "FP32", "INT16", "INT8"])
        w.writerows(rows)
    print(f"\nSaved to {args.csv}")
    print("CHECK: the 8-bit rows must match your earlier 1,000-picture results "
          "(clear about 87%). If not, something is wrong.")


if __name__ == "__main__":
    main()
