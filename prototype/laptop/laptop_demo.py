#!/usr/bin/env python3
"""Laptop side of the prototype.

What it does:
  1. Takes a picture from the webcam (or from an image file with --image).
  2. Makes it 96 x 96 and, if you ask, damages it on purpose (blur, dark, noise).
  3. Sends it over the USB cable to the ESP32-S3.
  4. Shows the board's answer on the laptop: person / no person, which model the board chose,
     how long it took, and how bright and sharp the board found the picture.

Keys in the window:
  SPACE  send one picture (the board's if/else rules choose, unless you forced a model)
  t      TEST ALL: send the SAME picture to FP32, INT16 and INT8 and write the answers to
         the log file (you must tell it first whether a person is in the picture: p or o)
  p      the picture HAS a person      o   the picture has NO person
  a      automatic sending on / off
  b      blur on / off      d  dark on / off      n  noise on / off      c  clear all damage
  0      let the board's if/else rules choose the model (normal)
  1 / 2 / 3   force FP32 / INT16 / INT8
  q      quit

Run (close the idf.py monitor first, only one program can use the port):
  python laptop_demo.py --port /dev/cu.usbmodem5A470138081
Faster comparison test without the slow INT16 model:
  python laptop_demo.py --port ... --skip-int16
Then count the results:
  python summarize_log.py board_log.csv
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import serial

SIZE = 96  # the models take 96 x 96 colour pictures

# How strong each damage is. These match the damage used when the model was fine-tuned.
BLUR_SIGMA = 2.0
DARK_FACTOR = 0.3
NOISE_SIGMA = 25.0

MODE_NAMES = {0: "AUTO (if/else)", 1: "FP32", 2: "INT16", 3: "INT8"}
MODEL_OF_MODE = {1: "FP32", 2: "INT16", 3: "INT8"}
LOG_COLUMNS = ["time", "scene", "note", "truth", "bright", "sharp",
               "fp32_answer", "fp32_conf", "fp32_ms",
               "int16_answer", "int16_conf", "int16_ms",
               "int8_answer", "int8_conf", "int8_ms"]


def to_96(frame_bgr):
    """Crop the middle square of the frame and shrink it to 96 x 96."""
    h, w = frame_bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(frame_bgr[y0:y0 + s, x0:x0 + s], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def degrade(img_bgr, blur, dark, noise, rng=None):
    """Damage a 96 x 96 picture on purpose. Order: blur, then darker, then noise."""
    out = img_bgr.astype(np.float32)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), BLUR_SIGMA)
    if dark:
        out = out * DARK_FACTOR
    if noise:
        rng = rng or np.random.default_rng()
        out = out + rng.normal(0.0, NOISE_SIGMA, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def picture_bytes(img_bgr):
    """96 x 96 x 3 bytes in R, G, B order, row by row (what the board expects)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return rgb.tobytes()


def open_port(port, baud):
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.timeout = 0.2
    ser.dtr = False  # try not to reset the board when the port opens
    ser.rts = False
    ser.open()
    return ser


def wait_ready(ser, seconds):
    """Read the board's start-up lines until it says READY."""
    end = time.time() + seconds
    while time.time() < end:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line:
            print("board:", line)
        if line == "READY":
            return True
    return False


def parse_result(line):
    fields = {}
    for part in line.split()[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            fields[k] = v
    return fields


def ask_board(ser, img_bgr, mode, timeout=40.0):
    """Send one picture and wait for the board's answer. Returns a dict or None."""
    ser.reset_input_buffer()
    ser.write(bytes([0xAA, 0x55, mode]) + picture_bytes(img_bgr))
    ser.flush()
    end = time.time() + timeout
    while time.time() < end:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line.startswith("RESULT"):
            return parse_result(line)
        if line.startswith("ERROR"):
            print("board:", line)
            return None
    print("No answer from the board (timeout).")
    return None


def scene_name(flags):
    names = [n for n, on in zip(("blur", "dark", "noise"), flags) if on]
    return "+".join(names) if names else "clear"


def log_row(scene, note, truth, results):
    """Build one CSV row from the three models' answers (results = {'FP32': dict or None, ...})."""
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "scene": scene, "note": note,
           "truth": truth, "bright": "", "sharp": ""}
    for model in ("FP32", "INT16", "INT8"):
        key = model.lower()
        r = results.get(model)
        if r:
            row[key + "_answer"] = r.get("answer", "")
            row[key + "_conf"] = r.get("conf", "")
            row[key + "_ms"] = r.get("time_ms", "")
            row["bright"] = r.get("bright", row["bright"])
            row["sharp"] = r.get("sharp", row["sharp"])
        else:
            row[key + "_answer"] = row[key + "_conf"] = row[key + "_ms"] = ""
    return row


def append_log(path, row):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def test_all(ser, img, scene, note, truth, log_path, skip_int16):
    """Send the SAME picture to every model and log the answers."""
    results = {}
    for mode in (1, 2, 3):
        if mode == 2 and skip_int16:
            continue
        name = MODEL_OF_MODE[mode]
        time.sleep(1.0)  # give the board a moment to get ready for the next picture
        res = ask_board(ser, img, mode)
        if res is None:  # try once more before giving up
            print("%s gave no answer, trying once more..." % name)
            time.sleep(2.0)
            res = ask_board(ser, img, mode)
        if res is None:
            print("WARNING: %s gave NO answer for this picture." % name)
        elif res.get("model") != name:
            print("WARNING: asked for %s but the board answered with %s." % (name, res.get("model")))
        results[name] = res
    append_log(log_path, log_row(scene, note, truth, results))
    return results


def draw(img_bgr, result, flags, mode, truth, multi=None, waiting=False):
    big = cv2.resize(img_bgr, (384, 384), interpolation=cv2.INTER_NEAREST)
    panel = np.full((180, 384, 3), 30, np.uint8)
    lines = ["Damage: %s   Mode: %s" % (scene_name(flags), MODE_NAMES[mode]),
             "Truth: %s" % (truth if truth else "not set (press p or o)")]
    color = (255, 255, 255)
    if waiting:
        lines.append("Waiting for the board...")
    elif multi:
        for model in ("FP32", "INT16", "INT8"):
            r = multi.get(model)
            if r:
                ok = ""
                if truth:
                    ok = "  RIGHT" if r.get("answer") == truth else "  WRONG"
                lines.append("%s: %s (%s)  %s ms%s" % (model, r.get("answer"), r.get("conf"),
                                                      r.get("time_ms"), ok))
    elif result:
        person = result.get("answer") == "person"
        color = (80, 220, 80) if person else (80, 160, 255)
        lines.append("ANSWER: %s  (conf %s)" % ("PERSON" if person else "NO PERSON", result.get("conf")))
        lines.append("Model chosen: %s  (%s)" % (result.get("model"), result.get("why")))
        lines.append("Time: %s ms   bright %s  sharp %s" % (result.get("time_ms"), result.get("bright"), result.get("sharp")))
    else:
        lines.append("SPACE = send, t = test all three models")
    for i, t in enumerate(lines):
        cv2.putText(panel, t, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    color if (i == 2 and result and not multi) else (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([big, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. /dev/cu.usbmodem5A470138081")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--image", help="use this picture file instead of the webcam")
    ap.add_argument("--once", action="store_true", help="send one picture, print the answer, quit (no window)")
    ap.add_argument("--blur", action="store_true")
    ap.add_argument("--dark", action="store_true")
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--mode", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--log", default="board_log.csv", help="file for the 'test all' answers")
    ap.add_argument("--note", default="", help="free text saved in the log, e.g. real_dark")
    ap.add_argument("--skip-int16", action="store_true", help="in 'test all', skip the slow INT16 model")
    ap.add_argument("--truth", choices=["person", "no_person"], help="the true answer (for --once --all)")
    ap.add_argument("--all", action="store_true", help="with --once: test all three models and log")
    args = ap.parse_args()

    ser = open_port(args.port, args.baud)
    print("Waiting for the board (up to 20 seconds)...")
    if not wait_ready(ser, 20):
        print("No READY seen. Carrying on anyway (the board may already be running).")

    cap = None
    still = None
    if args.image:
        still = cv2.imread(args.image)
        if still is None:
            sys.exit("Could not read the image file: " + args.image)
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            sys.exit("Could not open the webcam. On a Mac, allow Terminal to use the camera "
                     "(System Settings > Privacy & Security > Camera), or use --image.")

    flags = [args.blur, args.dark, args.noise]
    mode = args.mode

    def current_picture():
        if still is not None:
            frame = still
        else:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Webcam gave no picture.")
        return degrade(to_96(frame), *flags)

    if args.once:
        img = current_picture()
        if args.all:
            res = test_all(ser, img, scene_name(flags), args.note, args.truth or "", args.log, args.skip_int16)
            print(res)
        else:
            res = ask_board(ser, img, mode)
            print(res if res else "no answer")
        return

    auto, result, multi, truth = False, None, None, None
    window = "Camera-aware quantization demo"
    cv2.namedWindow(window)
    while True:
        img = current_picture()
        cv2.imshow(window, draw(img, result, flags, mode, truth, multi))
        key = cv2.waitKey(30) & 0xFF
        send = auto
        test = False
        if key == ord("q"):
            break
        elif key == ord(" "):
            send = True
        elif key == ord("t"):
            test = True
        elif key == ord("p"):
            truth = "person"
        elif key == ord("o"):
            truth = "no_person"
        elif key == ord("a"):
            auto = not auto
        elif key == ord("b"):
            flags[0] = not flags[0]
        elif key == ord("d"):
            flags[1] = not flags[1]
        elif key == ord("n"):
            flags[2] = not flags[2]
        elif key == ord("c"):
            flags = [False, False, False]
        elif key in (ord("0"), ord("1"), ord("2"), ord("3")):
            mode = int(chr(key))
        if test:
            if not truth:
                print("Press p (a person is in the picture) or o (no person) first.")
                continue
            cv2.imshow(window, draw(img, result, flags, mode, truth, waiting=True))
            cv2.waitKey(1)
            multi = test_all(ser, img, scene_name(flags), args.note, truth, args.log, args.skip_int16)
            result = None
            print({m: (r or {}).get("answer") for m, r in multi.items()}, "truth:", truth)
        elif send:
            cv2.imshow(window, draw(img, result, flags, mode, truth, waiting=True))
            cv2.waitKey(1)
            result = ask_board(ser, img, mode)
            multi = None
            if result:
                print(result)
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    ser.close()


if __name__ == "__main__":
    main()
