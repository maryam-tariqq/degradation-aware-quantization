# Camera-Aware Quantization for Robust TinyML Vision

Person / no-person detection (Visual Wake Words, MobileNetV1 0.25, 96x96 colour) aimed at
low-cost microcontroller cameras. We study how blur, low light, noise and JPEG artefacts
interact with quantization (FP32 / INT16 / INT8), and whether **degradation-aware
fine-tuning** makes the model robust.

| Phase | What | Status |
|---|---|---|
| 1 | Fine-tuning, quantization and large evaluation (laptop / Kaggle) | **Done** (this repo) |
| 2a | First test of the models on the ESP32-S3 (does it run, speed, memory) | **Done** for FP32 / INT8 / INT16 with the Arduino library (section 6). Speed still to be re-tested with Espressif's tools |
| 2b | Firmware with if/else model choice and live webcam demo | **Next** (separate work, not in this repo yet) |

---

## 1. What has been done

1. **Found the problem.** The original model collapses on damaged pictures. On a 40-picture test,
   accuracy fell to about 50% (guessing) at heavy blur, darkness and noise, and FP32, INT16 and
   INT8 all failed together. The weakness is the model never having seen damaged pictures, not
   number precision.
2. **Fixed most of it with degradation-aware fine-tuning.** The FP32 model was fine-tuned on a mix
   of clean and randomly damaged pictures (blur, darkness, noise, JPEG). On 798 held-out pictures:

   | | Before | After |
   |---|---|---|
   | Clean pictures | 85.1% | 86.0% |
   | Damaged pictures | 68.4% | 79.3% |

3. **Quantized the fine-tuned model** to INT16 and INT8 (post-training quantization, calibrated on
   200 pictures). All three models come from the same fine-tuned FP32 model.

   | Model | Size |
   |---|---|
   | FP32 | 854 KB |
   | INT16 (16x8) | 344 KB |
   | INT8 | 311 KB |

4. **Compared the three formats on 1,000 fresh pictures** at 15 levels of blur, darkness, noise and
   JPEG squashing. Average accuracy over the damaged levels: FP32 78.6%, INT16 78.4%, INT8 78.5%
   (differences under about 2.5 points are noise). Shrinking costs almost no accuracy.
5. **INT8 disagrees with FP32 more on dark pictures** (22 / 47 / 67 pictures out of 1,000 at
   brightness x0.5 / x0.3 / x0.2, against 10 to 15 for INT16), but the disagreements cancel out,
   so accuracy does not change.

Full table: [`results/results_robust_1000pictures.txt`](results/results_robust_1000pictures.txt)

## 2. How the pictures are divided

Source: the 96x96 colour COCO 2014 "Visual Wake Words" reference set from Silicon Labs
(`vw_coco2014_96`), already sorted into `person/` and `non_person/` folders.
The pictures are **not** in this repo (COCO images have their own licences). Each set below is
cut from those two folders, and the scripts keep them from overlapping.

| Set | Size | Made by | Used for | Never used for |
|---|---|---|---|---|
| `calib_pictures` | 200 (100 + 100) | `make_picture_sets.py` | **Calibration**: the converter looks at these to choose the INT8 / INT16 number ranges (no learning happens) | Training, testing |
| `test_pictures` | 40 (20 + 20) | `make_picture_sets.py` | Small first check (`compare_models.py`, `compare_accuracy.py`) | Training, calibration |
| `train_subset` | 8,000 (4,000 + 4,000) | `make_train_subset.py` | **Fine-tuning** source. `train_robust.py` removes any picture that is also in calibration or test, then holds back 399 per class for checking (about 7,188 train / 798 held-out) | Final evaluation |
| held-out check set | 798 (inside the training run) | `train_robust.py` | Choosing the best training round and the before/after numbers | Training |
| `eval_pictures` | 1,000 (500 + 500) | `make_eval_subset.py` | **Final comparison** of FP32 / INT16 / INT8. Fresh pictures, checked by file content so none appear in training, calibration or test | Training, calibration |

Why so many sets: the model must be **trained** on one set, **shrunk** using a second, and
**judged** on a third it has never seen, otherwise the numbers would be flattering and
untrustworthy.

Caveat: the Silicon Labs set combines the original training and validation pictures, so the
original model has probably seen many of these pictures. Do not quote 86 to 87% as a final benchmark.
The before / after and format comparisons are the meaningful results.

## 3. Pipeline (in order)

| Step | Command (run from the folder with `person` and `non_person`) | Where |
|---|---|---|
| 1. Calibration + test pictures | `python3 make_picture_sets.py --person person --nonperson non_person --out kaggle_upload` | laptop |
| 2. Baseline conversion (original model) | `python convert_models.py --h5 vww_96.h5 --pics calib_pictures --out models` | Kaggle |
| 3. Baseline check | `python compare_models.py` / `compare_accuracy.py --models models --pics test_pictures` | Kaggle |
| 4. Training pictures | `python3 make_train_subset.py --person person --nonperson non_person --per-class 4000 --out train_subset` | laptop |
| 5. Fine-tune and convert | `python train_robust.py --h5 vww_96.h5 --data train_subset --calib calib_pictures --test test_pictures --out robust_models` | Kaggle (CPU, about 5 min) |
| 6. Fresh evaluation pictures | `python3 make_eval_subset.py --person person --nonperson non_person --exclude train_subset kaggle_upload/calib_pictures kaggle_upload/test_pictures --per-class 500 --out kaggle_compare/eval_pictures` | laptop |
| 7. Final comparison | `python compare_formats.py --pics eval_pictures --models robust=robust_models --csv results.csv` | Kaggle |

## 4. Files in this repo

| File | What it does |
|---|---|
| `make_picture_sets.py` | Builds `calib_pictures` and `test_pictures` |
| `convert_models.py` | `.h5` model to FP32 / INT16 / INT8 `.tflite` (includes a fix for old `.h5` files in new Keras) |
| `compare_models.py` | Quick check: do INT16 / INT8 agree with FP32? |
| `compare_accuracy.py` | Real accuracy at several strengths of blur, darkness and noise (small test) |
| `make_train_subset.py` | Copies a random subset of pictures for training |
| `train_robust.py` | Degradation-aware fine-tuning of FP32, then converts to FP32 / INT16 / INT8 |
| `make_eval_subset.py` | Builds the fresh 1,000-picture evaluation set |
| `compare_formats.py` | Final comparison: 15 damage levels, accuracy and disagreements with FP32 |
| `models/robust/*.tflite` | The final three models |
| `vww_96.h5` | Original FP32 model (MLPerf Tiny Visual Wake Words reference; check its licence) |
| `results/` | Printed results |

## 5. Things to be honest about

- `model_int16.tflite` is TensorFlow's "16x8" mode (16-bit activations, **8-bit** weights).
  Espressif's ESP-DL / ESP-PPQ INT16 uses 16-bit weights, which is a different thing.
- Damaged pictures in all tests are made in software, with the same recipe used in training.
  Real camera pictures are still needed to confirm the robustness carries over.
- INT8 / INT16 were calibrated on clean pictures only.
- The 40-picture tests are very noisy (one picture is 2.5 points).
- Only FP32, INT16 (16x8) and INT8 were tested. FP16 and INT4 were not.
- Because accuracy is the same across formats, any reason to switch formats per picture would have
  to come from speed, memory or energy. Memory and a first speed test are in section 6. Energy has
  not been measured.

## 6. Results on the ESP32-S3 board (first test, Arduino IDE)

**Setup.** ESP32-S3 board "N16R8" (16 MB flash, 8 MB octal PSRAM), running at 240 MHz.
Arduino IDE with the Espressif `esp32` board package 2.0.17 and the `TensorFlowLite_ESP32`
library. The three models in `models/robust/` were turned into C arrays and stored in flash. For
each model, a plain grey 96x96 colour picture was run 5 times, and the working memory ("arena")
was reserved in PSRAM. The input was refilled before every run.

| | FP32 | INT8 | INT16 (16x8) |
|---|---|---|---|
| Runs on the board? | Yes | Yes | **No** |
| Time for one picture | 4,569 ms | 4,332 ms | n/a |
| Working memory needed | 322,488 bytes (315 KB) | 101,340 bytes (99 KB) | n/a |
| Model file | 874,196 bytes (854 KB) | 317,984 bytes (311 KB) | 352,112 bytes (344 KB) |

INT8 against FP32: file about 64% smaller, working memory about 69% lower, time about 5% shorter.

**INT16 failed with:** `Type INT16 (7) not supported. Node DEPTHWISE_CONV_2D (number 1) failed to
invoke with status 1`. That library version has no 16-bit depthwise convolution. It is a library
limit, not a board or model fault.

**Read these numbers carefully.**

- The time is almost the same for FP32 and INT8. A likely cause is that this Arduino library has
  no board-specific speed-up code (Espressif's ESP-NN), but this has **not been confirmed**.
  Espressif's own page reports 2300 ms without ESP-NN and 54 ms with it for a different,
  quantized model. Do not conclude that INT8 is not faster on the ESP32-S3. The speed test needs to
  be repeated with Espressif's ESP-IDF tools.
- The test picture was plain grey, so these runs say nothing about accuracy. Accuracy comes from the
  laptop evaluation in section 1.
- Each run takes exactly the same time, so five runs are enough for a timing, but the speed was
  measured on one board only.
- Memory: all three formats fit easily in the 8 MB of PSRAM. INT8 needs about a third of the
  working memory FP32 does, which is the clearest gain so far.

## 7. Next phase: firmware and webcam demo (not started in this repo)

The board firmware and the laptop webcam demo will be written separately for this phase.
It will use the models in `models/robust/`. Things to know before starting:

- Speed should be re-measured with ESP-IDF and `esp-tflite-micro` (which includes ESP-NN). That
  route may also run INT16, but this is **untested**.
- The ESP32-S3 has no native FP16 or INT4 hardware.
- FP32 probably needs TensorFlow Lite Micro. INT8 / INT16 could use ESP-DL, but ESP-DL's own
  quantizer (ESP-PPQ) takes an **ONNX** model, and its 16-bit mode differs from the 16x8 model here.
- The fine-tuned FP32 weights are currently saved only as `model_fp32.tflite`, so an ONNX version
  would have to be converted from that file (or training re-run to also save the Keras model).
