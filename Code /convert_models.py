"""
Makes the THREE versions of the SAME person-detection model:
    model_fp32.tflite   (precise, nothing shrunk)
    model_int16.tflite  (medium)
    model_int8.tflite   (fast, smallest)

All three come from ONE starting file (the .h5), and the two shrunk versions
are calibrated with the SAME pictures. No training happens here.

Run:
    python convert_models.py --h5 vww_96.h5 --pics calib_pictures --out models
"""
import argparse
import os

import cv2
import numpy as np
import tensorflow as tf

SIZE = 96
MAX_PICS = 300


def load_picture(path):
    """Read a picture -> 96x96 colour (RGB), numbers scaled to 0..1."""
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def list_pictures(folder):
    names = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    return [os.path.join(folder, n) for n in names][:MAX_PICS]


def load_model_safely(path):
    """Open the .h5 file. Old .h5 files can upset newer Keras versions
    (error: 'Unrecognized keyword arguments ... groups'), so on failure we
    retry with a small fix that ignores that old setting."""
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as first_error:  # noqa: BLE001
        print("Normal loading failed:", repr(first_error)[:200])
        print("Trying the fix for old model files ...")

        base = tf.keras.layers.DepthwiseConv2D

        class FixedDepthwiseConv2D(base):
            def __init__(self, *args, **kwargs):
                kwargs.pop("groups", None)   # the old setting newer Keras rejects
                super().__init__(*args, **kwargs)

        return tf.keras.models.load_model(
            path, compile=False,
            custom_objects={"DepthwiseConv2D": FixedDepthwiseConv2D})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="the downloaded .h5 model file")
    ap.add_argument("--pics", required=True, help="folder with ~200 sample pictures")
    ap.add_argument("--out", default="models", help="folder for the 3 new model files")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = list_pictures(args.pics)
    if len(paths) < 50:
        raise SystemExit(f"Only {len(paths)} pictures found in {args.pics}. Put at least 100 there.")
    print(f"Using {len(paths)} sample pictures (same ones for INT16 and INT8).")

    model = load_model_safely(args.h5)
    print("Model loaded. Input shape:", model.input_shape, " Output shape:", model.output_shape)

    # Newer Keras converts best through a "saved model" folder; older Keras can
    # be converted directly. Pick whichever this computer supports.
    saved_dir = os.path.join(args.out, "_saved_model")
    use_saved = hasattr(model, "export")
    if use_saved:
        print("Exporting a temporary saved model ...")
        model.export(saved_dir)

    def new_converter():
        if use_saved:
            return tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        return tf.lite.TFLiteConverter.from_keras_model(model)

    def sample_pictures():
        for p in paths:
            pic = load_picture(p)
            if pic is not None:
                yield [pic[np.newaxis, ...]]

    def save(name, tflite_bytes):
        path = os.path.join(args.out, name)
        with open(path, "wb") as f:
            f.write(tflite_bytes)
        print(f"  saved {path}  ({len(tflite_bytes) / 1024:.0f} KB)")

    # ---- FP32: nothing shrunk ----
    print("Making FP32 ...")
    conv = new_converter()
    save("model_fp32.tflite", conv.convert())

    # ---- INT8: everything as 8-bit whole numbers ----
    print("Making INT8 ...")
    conv = new_converter()
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = sample_pictures
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    save("model_int8.tflite", conv.convert())

    # ---- INT16: 16-bit activations with 8-bit weights ("16x8") ----
    print("Making INT16 ...")
    try:
        conv = new_converter()
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = sample_pictures
        conv.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        conv.inference_input_type = tf.int16
        conv.inference_output_type = tf.int16
        save("model_int16.tflite", conv.convert())
    except Exception as e:  # noqa: BLE001
        print("  INT16 FAILED. Copy the message below and send it to Claude:")
        print("  ", repr(e)[:600])

    print("Done.")


if __name__ == "__main__":
    main()
