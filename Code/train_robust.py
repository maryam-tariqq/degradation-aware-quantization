"""
DEGRADATION-AWARE FINE-TUNING.

Takes the original person-detection model (.h5) and trains it a little more
on pictures that are randomly made worse (blurry, dark, noisy, JPEG-squashed),
so it learns to cope with them. Then it makes the three versions
(FP32, INT16, INT8) of the NEW model, the same way convert_models.py did.

Pictures used for calibration or testing are automatically kept OUT of training.

Run on Kaggle (CPU is fine):
    python train_robust.py --h5 vww_96.h5 --data train_subset \
        --calib calib_pictures --test test_pictures --out robust_models
"""
import argparse
import hashlib
import os
import random

import cv2
import numpy as np

SIZE = 96
EXT = (".jpg", ".jpeg", ".png", ".bmp")
ORDER = ["blur", "dark", "noise", "jpeg"]


# ----------------------------------------------------------------------
# Making pictures worse (this is the "degradation" part)
# ----------------------------------------------------------------------
def augment(img_u8, rng, p_clean=0.25):
    """Return a randomly degraded copy. p_clean = chance to leave it untouched."""
    if rng.random() < p_clean:
        return img_u8
    n_ops = int(rng.integers(1, 3))                       # 1 or 2 kinds of damage
    chosen = set(rng.choice(ORDER, size=n_ops, replace=False).tolist())
    out = img_u8
    if "blur" in chosen:
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.3, 3.0)))
    if "dark" in chosen:
        out = (out.astype(np.float32) * float(rng.uniform(0.2, 0.9))).astype(np.uint8)
    if "noise" in chosen:
        sigma = float(rng.uniform(5, 40))
        out = np.clip(out.astype(np.float32) + rng.normal(0, sigma, out.shape), 0, 255).astype(np.uint8)
    if "jpeg" in chosen:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(15, 80))])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


# ----------------------------------------------------------------------
# Loading pictures
# ----------------------------------------------------------------------
def md5_of(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def hashes_in(folder):
    if not folder or not os.path.isdir(folder):
        return set()
    return {md5_of(os.path.join(folder, n)) for n in os.listdir(folder) if n.lower().endswith(EXT)}


def load_class(folder, cap, banned, seed):
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(EXT))
    random.Random(seed).shuffle(names)
    imgs, skipped = [], 0
    for n in names:
        p = os.path.join(folder, n)
        with open(p, "rb") as f:
            data = f.read()
        if hashlib.md5(data).hexdigest() in banned:
            skipped += 1
            continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (SIZE, SIZE):
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        imgs.append(img)
        if len(imgs) >= cap:
            break
    return imgs, skipped


# ----------------------------------------------------------------------
# Model helpers (TensorFlow is imported only here so the parts above can be tested alone)
# ----------------------------------------------------------------------
def load_model_safely(path):
    import tensorflow as tf
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as first_error:  # noqa: BLE001
        print("Normal loading failed:", repr(first_error)[:150])
        print("Trying the fix for old model files ...")
        base = tf.keras.layers.DepthwiseConv2D

        class FixedDepthwiseConv2D(base):
            def __init__(self, *args, **kwargs):
                kwargs.pop("groups", None)
                super().__init__(*args, **kwargs)

        return tf.keras.models.load_model(
            path, compile=False, custom_objects={"DepthwiseConv2D": FixedDepthwiseConv2D})


def accuracy(model, x_u8, y):
    pred = model.predict(x_u8.astype(np.float32) / 255.0, batch_size=128, verbose=0)
    return 100.0 * float((np.argmax(pred, axis=1) == y).mean())


def make_dataset(x, y, batch, rng):
    import tensorflow as tf
    n = len(x)

    def gen():
        for i in rng.permutation(n):
            img = augment(x[i], rng)
            yield img.astype(np.float32) / 255.0, np.eye(2, dtype=np.float32)[y[i]]

    spec = (tf.TensorSpec((SIZE, SIZE, 3), tf.float32), tf.TensorSpec((2,), tf.float32))
    return tf.data.Dataset.from_generator(gen, output_signature=spec).batch(batch).prefetch(2)


def convert_all(model, calib_dir, out_dir):
    import tensorflow as tf
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(calib_dir) if n.lower().endswith(EXT))[:300]
    calib = []
    for n in names:
        img = cv2.imread(os.path.join(calib_dir, n))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        calib.append(img.astype(np.float32) / 255.0)

    def sample_pictures():
        for c in calib:
            yield [c[np.newaxis, ...]]

    saved_dir = os.path.join(out_dir, "_saved_model")
    use_saved = hasattr(model, "export")
    if use_saved:
        model.export(saved_dir)

    def new_converter():
        if use_saved:
            return tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        return tf.lite.TFLiteConverter.from_keras_model(model)

    def save(name, blob):
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(blob)
        print(f"  saved {os.path.join(out_dir, name)}  ({len(blob) / 1024:.0f} KB)")

    print("Making FP32 ...")
    save("model_fp32.tflite", new_converter().convert())

    print("Making INT8 ...")
    c = new_converter()
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = sample_pictures
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    save("model_int8.tflite", c.convert())

    print("Making INT16 ...")
    try:
        c = new_converter()
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = sample_pictures
        c.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        c.inference_input_type = tf.int16
        c.inference_output_type = tf.int16
        save("model_int16.tflite", c.convert())
    except Exception as e:  # noqa: BLE001
        print("  INT16 FAILED. Copy the message below and send it to Claude:")
        print("  ", repr(e)[:600])


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="the original .h5 model")
    ap.add_argument("--data", required=True, help="folder that contains person/ and non_person/")
    ap.add_argument("--calib", required=True, help="calib_pictures folder (also used for shrinking)")
    ap.add_argument("--test", default=None, help="test_pictures folder (kept out of training)")
    ap.add_argument("--out", default="robust_models")
    ap.add_argument("--per-class", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    # 1. pictures (keeping calibration and test pictures OUT of training)
    banned = hashes_in(args.calib) | hashes_in(args.test)
    print(f"Keeping {len(banned)} calibration/test pictures out of training.")
    n_each = args.per_class
    p_imgs, p_skip = load_class(os.path.join(args.data, "person"), n_each, banned, 1)
    n_imgs, n_skip = load_class(os.path.join(args.data, "non_person"), n_each, banned, 2)
    print(f"Loaded {len(p_imgs)} person and {len(n_imgs)} non-person pictures "
          f"(skipped {p_skip + n_skip} that matched calibration/test).")
    k = min(len(p_imgs), len(n_imgs))
    if k < 200:
        raise SystemExit("Need at least 200 pictures per class. Upload more.")
    p_imgs, n_imgs = p_imgs[:k], n_imgs[:k]
    n_val = max(50, k // 10)

    x_train = np.array(p_imgs[:-n_val] + n_imgs[:-n_val], dtype=np.uint8)
    y_train = np.array([1] * (k - n_val) + [0] * (k - n_val))
    x_val = np.array(p_imgs[-n_val:] + n_imgs[-n_val:], dtype=np.uint8)
    y_val = np.array([1] * n_val + [0] * n_val)

    rng_val = np.random.default_rng(123)
    x_val_bad = np.array([augment(im, rng_val, p_clean=0.0) for im in x_val], dtype=np.uint8)
    print(f"Training pictures: {len(x_train)}   Held-out check pictures: {len(x_val)} (clean + degraded copy)")

    # 2. model
    import tensorflow as tf
    model = load_model_safely(args.h5)
    for layer in model.layers:                       # keep batch-norm steady while fine-tuning
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    c0, d0 = accuracy(model, x_val, y_val), accuracy(model, x_val_bad, y_val)
    print(f"\nBEFORE fine-tuning:  clean {c0:.1f}%   degraded {d0:.1f}%")

    # 3. train, keeping the best epoch (average of clean and degraded accuracy)
    state = {"best": -1.0, "weights": None}

    class KeepBest(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            c, d = accuracy(self.model, x_val, y_val), accuracy(self.model, x_val_bad, y_val)
            print(f"   epoch {epoch + 1}: clean {c:.1f}%   degraded {d:.1f}%")
            if (c + d) / 2 > state["best"]:
                state["best"] = (c + d) / 2
                state["weights"] = self.model.get_weights()

    rng_train = np.random.default_rng(1)
    ds = make_dataset(x_train, y_train, args.batch, rng_train)
    model.fit(ds, epochs=args.epochs, callbacks=[KeepBest()], verbose=2)
    if state["weights"] is not None:
        model.set_weights(state["weights"])

    c1, d1 = accuracy(model, x_val, y_val), accuracy(model, x_val_bad, y_val)
    print(f"\nAFTER fine-tuning:   clean {c1:.1f}%   degraded {d1:.1f}%")
    print(f"BEFORE was:          clean {c0:.1f}%   degraded {d0:.1f}%")

    # 4. make the three versions of the NEW model
    print("\nConverting the new model ...")
    convert_all(model, args.calib, args.out)
    print(f"\nDone. Now run compare_accuracy.py with --models {args.out}")


if __name__ == "__main__":
    main()
