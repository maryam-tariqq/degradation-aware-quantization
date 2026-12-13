"""
Measures REAL accuracy (right/wrong) of the three models at several strengths
of blur, darkness and noise. Needs test pictures whose file names start with
"person_" or "nonperson_" (make_picture_sets.py already does this).

Run:
    python compare_accuracy.py --models models --pics test_pictures
"""
import argparse
import os

import cv2
import numpy as np
import tensorflow as tf

SIZE = 96
FILES = {"FP32": "model_fp32.tflite", "INT16": "model_int16.tflite", "INT8": "model_int8.tflite"}

# (name, list of strengths). First strength of each = "no change".
LEVELS = {
    "blur (strength)":  [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
    "dark (brightness)": [1.0, 0.7, 0.5, 0.3, 0.2],
    "noise (strength)": [0, 10, 20, 30, 40],
}


def degrade(img_u8, kind, s):
    if kind.startswith("blur"):
        return img_u8 if s == 0 else cv2.GaussianBlur(img_u8, (0, 0), s)
    if kind.startswith("dark"):
        return (img_u8.astype(np.float32) * s).astype(np.uint8)
    if kind.startswith("noise"):
        if s == 0:
            return img_u8
        rng = np.random.default_rng(0)
        return np.clip(img_u8.astype(np.float32) + rng.normal(0, s, img_u8.shape), 0, 255).astype(np.uint8)
    return img_u8


def load_u8(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class Runner:
    def __init__(self, path):
        self.it = tf.lite.Interpreter(model_path=path)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]

    def person_score(self, img_u8, person_index):
        x = img_u8.astype(np.float32)[np.newaxis, ...] / 255.0
        dt = self.inp["dtype"]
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
        return float(y[person_index])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--pics", required=True)
    ap.add_argument("--person-index", type=int, default=1)
    args = ap.parse_args()

    runners = {}
    for name, f in FILES.items():
        p = os.path.join(args.models, f)
        if os.path.exists(p):
            runners[name] = Runner(p)

    pics, labels = [], []
    for n in sorted(os.listdir(args.pics)):
        if not n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        if n.startswith("person_"):
            lab = 1
        elif n.startswith("nonperson_"):
            lab = 0
        else:
            continue
        img = load_u8(os.path.join(args.pics, n))
        if img is not None:
            pics.append(img)
            labels.append(lab)
    labels = np.array(labels)
    print(f"{len(pics)} pictures ({int(labels.sum())} person, {int((1 - labels).sum())} non-person).")
    print(f"'person' = output number {args.person_index}. Numbers below = % answered correctly.\n")

    clear_acc = None
    for kind, strengths in LEVELS.items():
        print(kind)
        for s in strengths:
            row = []
            for name, r in runners.items():
                pred = np.array([r.person_score(degrade(p, kind, s), args.person_index) > 0.5 for p in pics])
                acc = 100.0 * float((pred == labels.astype(bool)).mean())
                row.append(f"{name} {acc:5.1f}%")
                if clear_acc is None and name == "FP32":
                    clear_acc = acc
            print(f"   {s:>4}  |  " + "   ".join(row))
        print()

    if clear_acc is not None and clear_acc < 50:
        print("WARNING: FP32 is below 50% on clear pictures. 'person' is probably the OTHER output.")
        print("Run again with --person-index 0")
    print("Reminder: with few pictures, one picture = a few percentage points. Small differences are noise.")


if __name__ == "__main__":
    main()
