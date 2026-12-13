"""
Checks that the three versions behave like the original.

For every test picture (clear, then blurry / dark / noisy) it asks all three
models "person or not?" and counts how often INT16 and INT8 AGREE with FP32.

Run:
    python compare_models.py --models models --pics test_pictures

Use DIFFERENT pictures from the ones you used for converting.
"""
import argparse
import os

import cv2
import numpy as np
import tensorflow as tf

SIZE = 96
FILES = {"FP32": "model_fp32.tflite", "INT16": "model_int16.tflite", "INT8": "model_int8.tflite"}


def make_worse(img_u8, mode):
    if mode == "blur":
        return cv2.GaussianBlur(img_u8, (0, 0), 3)
    if mode == "dark":
        return (img_u8.astype(np.float32) * 0.2).astype(np.uint8)
    if mode == "noise":
        rng = np.random.default_rng(0)
        return np.clip(img_u8.astype(np.float32) + rng.normal(0, 30, img_u8.shape), 0, 255).astype(np.uint8)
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
    ap.add_argument("--person-index", type=int, default=1,
                    help="which of the 2 outputs means 'person' (try 1; if wrong, use 0)")
    args = ap.parse_args()

    runners = {}
    for name, f in FILES.items():
        p = os.path.join(args.models, f)
        if os.path.exists(p):
            runners[name] = Runner(p)
        else:
            print(f"(skipping {name}: {p} not found)")
    if "FP32" not in runners:
        raise SystemExit("Need model_fp32.tflite to compare against.")

    names = sorted(f for f in os.listdir(args.pics)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    pics = [load_u8(os.path.join(args.pics, n)) for n in names]
    pics = [p for p in pics if p is not None]
    print(f"{len(pics)} test pictures.  'person' = output number {args.person_index}\n")

    for mode in ["clear", "blur", "dark", "noise"]:
        agree = {n: 0 for n in runners if n != "FP32"}
        sums = {n: 0.0 for n in runners}
        for p in pics:
            q = make_worse(p, mode)
            scores = {n: r.person_score(q, args.person_index) for n, r in runners.items()}
            for n in runners:
                sums[n] += scores[n]
            ref = scores["FP32"] > 0.5
            for n in agree:
                agree[n] += int((scores[n] > 0.5) == ref)
        line = f"{mode:6s} | " + " | ".join(
            f"{n} agrees with FP32: {100 * agree[n] / len(pics):5.1f}%" for n in agree)
        print(line)
        print("        average 'person' score: " +
              "  ".join(f"{n}={sums[n] / len(pics):.2f}" for n in runners))


if __name__ == "__main__":
    main()
