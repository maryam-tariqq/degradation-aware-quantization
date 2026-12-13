"""
Compares FP32 / INT16 / INT8 on a big set of fresh pictures, for one or more
model sets (for example the ORIGINAL models and the ROBUST models).

For each level of blur, darkness, noise and JPEG squashing it prints:
   - % answered correctly by each format
   - how many pictures INT16 / INT8 answered DIFFERENTLY from FP32 ("flips")
Every model sees the exact same damaged copy of every picture.

Run:
    python compare_formats.py --pics eval_pictures \
        --models original=models robust=robust_models --csv results.csv
"""
import argparse
import csv
import math
import os

import cv2
import numpy as np

SIZE = 96
FORMATS = ["FP32", "INT16", "INT8"]
FILES = {"FP32": "model_fp32.tflite", "INT16": "model_int16.tflite", "INT8": "model_int8.tflite"}

# (label, kind, strength)
LEVELS = [("clear", None, 0)]
LEVELS += [(f"blur {s}", "blur", s) for s in (1.0, 1.5, 2.0, 3.0)]
LEVELS += [(f"dark x{s}", "dark", s) for s in (0.5, 0.3, 0.2)]
LEVELS += [(f"noise {s}", "noise", s) for s in (10, 20, 30, 40)]
LEVELS += [(f"jpeg q{s}", "jpeg", s) for s in (50, 30, 15)]


def degrade(img, kind, s, idx):
    if kind is None:
        return img
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), float(s))
    if kind == "dark":
        return (img.astype(np.float32) * s).astype(np.uint8)
    if kind == "noise":
        rng = np.random.default_rng(idx)
        return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(s)])
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if ok else img
    return img


class Runner:
    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        self.it = Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]

    def person_scores(self, imgs, person_index):
        scores = np.empty(len(imgs), dtype=np.float32)
        dt = self.inp["dtype"]
        for i, img in enumerate(imgs):
            x = img.astype(np.float32)[np.newaxis, ...] / 255.0
            if dt != np.float32:
                scale, zero = self.inp["quantization"]
                info = np.iinfo(dt)
                x = np.clip(np.round(x / scale + zero), info.min, info.max).astype(dt)
            self.it.set_tensor(self.inp["index"], x)
            self.it.invoke()
            y = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
            if self.out["dtype"] != np.float32:
                scale, zero = self.out["quantization"]
                y = (y - zero) * scale
            scores[i] = y[person_index]
        return scores


def load_pictures(folder, limit):
    pics, labels = [], []
    for n in sorted(os.listdir(folder)):
        if not n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        if n.startswith("person_"):
            lab = 1
        elif n.startswith("nonperson_"):
            lab = 0
        else:
            continue
        img = cv2.imread(os.path.join(folder, n))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (SIZE, SIZE):
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        pics.append(img)
        labels.append(lab)
    labels = np.array(labels)
    if limit and len(pics) > limit:           # keep both classes in balance
        keep = np.concatenate([np.where(labels == 1)[0][:limit // 2], np.where(labels == 0)[0][:limit // 2]])
        keep.sort()
        pics = [pics[i] for i in keep]
        labels = labels[keep]
    return pics, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pics", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="name=folder, e.g. original=models robust=robust_models")
    ap.add_argument("--person-index", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="use at most this many pictures (faster test)")
    ap.add_argument("--csv", default="results.csv")
    args = ap.parse_args()

    sets = {}
    for item in args.models:
        name, folder = item.split("=", 1)
        runners = {}
        for fmt in FORMATS:
            path = os.path.join(folder, FILES[fmt])
            if not os.path.exists(path):
                raise SystemExit(f"Missing {path}")
            runners[fmt] = Runner(path)
        sets[name] = runners

    pics, labels = load_pictures(args.pics, args.limit)
    n = len(pics)
    if n == 0:
        raise SystemExit("No pictures named person_*/nonperson_* found.")
    ci = 196.0 * math.sqrt(0.8 * 0.2 / n)       # rough +/- in percentage points at ~80% accuracy
    print(f"{n} pictures ({int(labels.sum())} person, {int((1 - labels).sum())} non-person).")
    print(f"With this many pictures, differences smaller than about {ci:.1f} points are within noise.")
    print(f"'person' = output number {args.person_index}\n")

    rows = []                                    # for the CSV
    totals = {(s, f): [] for s in sets for f in FORMATS}   # accuracy over damaged levels (not clear)
    printed_header = False
    for label, kind, strength in LEVELS:
        damaged = [degrade(p, kind, strength, i) for i, p in enumerate(pics)]
        for sname, runners in sets.items():
            preds = {f: runners[f].person_scores(damaged, args.person_index) > 0.5 for f in FORMATS}
            acc = {f: 100.0 * float((preds[f] == labels.astype(bool)).mean()) for f in FORMATS}
            flips = {f: int((preds[f] != preds["FP32"]).sum()) for f in ("INT16", "INT8")}
            if not printed_header:
                print(f"{'level':<11}{'set':<10}{'FP32':>7}{'INT16':>8}{'INT8':>7}   differs from FP32: INT16  INT8")
                printed_header = True
            print(f"{label:<11}{sname:<10}{acc['FP32']:7.1f}{acc['INT16']:8.1f}{acc['INT8']:7.1f}"
                  f"   {'':>19}{flips['INT16']:5d}{flips['INT8']:6d}")
            for f in FORMATS:
                rows.append([sname, label, f, round(acc[f], 2), flips.get(f, 0)])
                if kind is not None:
                    totals[(sname, f)].append(acc[f])

    print("\nAVERAGE over all damaged levels (not counting 'clear'):")
    for sname in sets:
        print(f"  {sname:<10}" + "   ".join(f"{f} {np.mean(totals[(sname, f)]):.1f}%" for f in FORMATS))

    with open(args.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_set", "level", "format", "accuracy_percent", "answers_differing_from_fp32"])
        w.writerows(rows)
    print(f"\nSaved all numbers to {args.csv}")


if __name__ == "__main__":
    main()
