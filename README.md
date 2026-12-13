# Camera-Aware Quantization for Robust TinyML Vision

Person / no-person detection (Visual Wake Words, MobileNetV1 0.25, 96x96 colour) aimed at
low-cost microcontroller cameras. We study how blur, low light, noise and JPEG artefacts
interact with quantization (FP32 / INT16 / INT8), and whether **degradation-aware
fine-tuning** makes the model robust.

| Phase | What | Status |
|---|---|---|
| 1 | Fine-tuning, quantization and large evaluation (laptop / Kaggle) | **Done** (this repo) |
| 2a | First test of the models on the ESP32-S3 (does it run, speed, memory) | **Done** with two software setups (section 6). All three models run with Espressif ESP-IDF; INT8 is about 33x faster than FP32 |
| 2b | Prototype: board program with if/else model choice + live webcam demo | **Done** (section 7). Works end to end; the brightness / sharpness thresholds still need better rules (section 6.3) |

Background reading and how it shaped the project: [`Documents/literature_review.md`](Documents/literature_review.md)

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

The scripts are in [`Code/`](Code/). Copy them next to your picture folders, or call them by path.
`train_robust.py` writes its three fine-tuned models to `robust_models/`; the copies of those final
models kept in this repo are in [`models/`](models/).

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

```
.
├── README.md
├── Code/                    scripts for pictures, conversion, training and comparison
├── models/                  the final three fine-tuned models (.tflite)
├── results/                 printed results and the raw board log
├── prototype/
│   ├── board/               ESP32-S3 program
│   └── laptop/              webcam demo and log summary
└── Documents/               literature review
```

| Path | What it does |
|---|---|
| `Code/make_picture_sets.py` | Builds `calib_pictures` and `test_pictures` |
| `Code/convert_models.py` | `.h5` model to FP32 / INT16 / INT8 `.tflite` (includes a fix for old `.h5` files in new Keras) |
| `Code/compare_models.py` | Quick check: do INT16 / INT8 agree with FP32? |
| `Code/compare_accuracy.py` | Real accuracy at several strengths of blur, darkness and noise (small test) |
| `Code/make_train_subset.py` | Copies a random subset of pictures for training |
| `Code/train_robust.py` | Degradation-aware fine-tuning of FP32, then converts to FP32 / INT16 / INT8 |
| `Code/make_eval_subset.py` | Builds the fresh 1,000-picture evaluation set |
| `Code/compare_formats.py` | Final comparison: 15 damage levels, accuracy and disagreements with FP32 |
| `models/model_fp32.tflite`, `models/model_int16.tflite`, `models/model_int8.tflite` | The final three models (854 KB, 344 KB, 311 KB), all made from the same fine-tuned FP32 model |
| `results/results_robust_1000pictures.txt` | The 1,000-picture comparison table (15 damage levels) |
| `results/board_test_17pictures_all_three_models.csv` | Raw log of the live webcam test on the board (section 6.3) |
| `prototype/board/` | ESP32-S3 program (`main_functions.cc`) and its build settings (`CMakeLists.txt`, `sdkconfig.defaults`, `partitions.csv`) |
| `prototype/laptop/laptop_demo.py` | Webcam, damage on purpose, send to the board, show the answer; key `t` tests all three models on the same picture |
| `prototype/laptop/summarize_log.py` | Counts a `board_log.csv` made by `laptop_demo.py` |
| `Documents/literature_review.md` | Review of the four papers we read and how they relate to this project |

**Not in this repo:** the original FP32 model `vww_96.h5` (the MLPerf Tiny Visual Wake Words reference
model; check its licence) and the pictures. Download the model from the
[MLPerf Tiny repository](https://github.com/mlcommons/tiny/tree/master/benchmark/training/visual_wake_words/trained_models)
and the pictures as described in section 2.

## 5. Things to be honest about

- `model_int16.tflite` is TensorFlow's "16x8" mode (16-bit activations, **8-bit** weights).
  Espressif's ESP-DL / ESP-PPQ INT16 uses 16-bit weights, which is a different thing.
- Damaged pictures in all tests are made in software, with the same recipe used in training.
  Real camera pictures are still needed to confirm the robustness carries over.
- INT8 / INT16 were calibrated on clean pictures only.
- The 40-picture tests are very noisy (one picture is 2.5 points).
- Only FP32, INT16 (16x8) and INT8 were tested. FP16 and INT4 were not.
- The method is degradation-aware **fine-tuning followed by post-training quantization**. Full
  degradation-aware quantization-aware training (QAT), where the rounding is simulated during
  training, was not done (see section 8).
- Because accuracy is the same across formats, any reason to switch formats per picture has to come from
  speed, memory or energy. Speed and memory are measured in section 6. Energy has not been measured.

## 6. Results on the ESP32-S3 board

Board: ESP32-S3 "N16R8" (16 MB flash, 8 MB octal PSRAM) at 240 MHz. The three models in
[`models/`](models/) were turned into C arrays and stored in flash. Each model was run 5 times on a plain
grey 96x96 colour picture, with the working memory ("arena", 3 MB reserved) in PSRAM and the input
refilled before every run. Two software setups were tried.

### 6.1 Espressif ESP-IDF v6.0.3 with `esp-tflite-micro` (main result)

| | FP32 | INT8 | INT16 (16x8) |
|---|---|---|---|
| Runs on the board? | Yes | Yes | **Yes** |
| Time for one picture | 1,738 ms (average) | **53 ms** | 4,994 ms |
| Working memory needed | 322,112 bytes (315 KB) | **101,284 bytes (99 KB)** | 176,804 bytes (173 KB) |
| Model file | 874,196 bytes (854 KB) | 317,984 bytes (311 KB) | 352,112 bytes (344 KB) |

- INT8 is about **33x faster** than FP32 and about **94x faster** than INT16 here. Its working memory is
  about 69% lower than FP32 (INT16: about 45% lower).
- INT8's speed is most likely from Espressif's ESP-NN speed-up code, which is part of this package
  (Espressif's page reports 54 ms for a different INT8 model). This was **not** isolated by building
  without ESP-NN.
- INT16 runs here (it did not run in the Arduino library). It is slow because the log shows it falling
  back to a plain "reference" kernel with no board-specific speed-up.
- The log shows task-watchdog warnings during the FP32 and INT16 runs. The long inference starves the
  idle task. They are warnings only: all runs finished and the timings were kept. Not fixed in this test.
- Build settings that may change FP32 / INT16 times: this build used Espressif's default debug
  optimisation (`-Og`), and the arena is in PSRAM, which is slower than internal RAM. Neither was
  varied. INT8 should be less affected by the first, but this was not tested.
- The picture was plain grey, so these runs say nothing about accuracy. Accuracy comes from the laptop
  evaluation in section 1.

### 6.2 Arduino IDE (first test)

`esp32` board package 2.0.17 with the `TensorFlowLite_ESP32` library.

| | FP32 | INT8 | INT16 (16x8) |
|---|---|---|---|
| Runs on the board? | Yes | Yes | **No** |
| Time for one picture | 4,569 ms | 4,332 ms | n/a |
| Working memory needed | 322,488 bytes | 101,340 bytes | n/a |

INT16 failed with: `Type INT16 (7) not supported. Node DEPTHWISE_CONV_2D (number 1) failed to invoke
with status 1`. That library version has no 16-bit depthwise convolution. INT8 was only about 5% faster
than FP32 there, which fits that library having no board-specific speed-up code. The ESP-IDF setup
in 6.1 is the one to use.

### 6.3 Live test through the laptop webcam (17 pictures, all three models on the same picture)

Setup: webcam picture, cut to 96x96 on the laptop, damaged in software (blur, darkness, noise), sent over
USB to the board. Each picture was sent to FP32, INT16 and INT8 in turn. The person labels were entered
by hand. One webcam, one scene, one person. **17 pictures is a very small test.**
Raw log: [`results/board_test_17pictures_all_three_models.csv`](results/board_test_17pictures_all_three_models.csv).

| Model | Right | Time per picture |
|---|---|---|
| FP32 | 12 of 17 | 1,731 ms |
| INT16 (16x8) | 11 of 17 | 4,955 ms |
| INT8 | 11 of 17 | **42 ms** (working memory in internal RAM) |

- **The three models gave the same answer on 16 of 17 pictures**, and their confidence numbers were very
  close (for example 0.985 / 0.979 / 0.984 on a clear picture). The one disagreement was a coin-flip
  (0.500 / 0.504 / 0.508). The one-picture difference in the table is that coin-flip, not a real gap.
- **Noise was the hard case for every model.** Four of the five pictures all three got wrong had noise added
  (blur+noise, dark+noise, blur+dark+noise twice); the fifth was an undamaged ("clear") picture where all three
  said no person (about 0.4); the reason is unknown (its sharpness reading, 449, was far below the other clear
  person picture, 4,467, so the picture itself may have been different). Plain blur and plain darkness were handled well (all right).
- **INT8 took 42 ms here against 53 ms in the earlier grey-picture test.** A likely reason is that its working
  memory was moved from PSRAM to the board's internal RAM, but this was not tested on its own.
- **The brightness / sharpness rule did not work as written.** Brightness separates clear (about 140 to 180)
  from dark (about 40 to 55) pictures well. Sharpness does not: clear pictures scored 450 to 4,600, blurry
  ones 180 to 2,100, noisy ones about 5,500 to 9,300 (noise looks like detail), and darkness lowers it too. The
  starting thresholds (40 / 120) were far too low, so the rule always chose INT8.
- **No rule beat "always INT8" on this data.** A rule using the picture quality, and a "run FP32 when INT8
  is unsure" rule, both scored 12 of 17, but only because of the single coin-flip picture. Because the
  formats agree almost everywhere, there is no accuracy reason to switch formats per picture. Any switching
  rule has to be justified by time or memory, and INT8 is already about 40x faster than FP32.
- Not tested: more than one person or scene, real (not simulated) low-light pictures, and a larger
  number of pictures per kind of damage (20+ would be needed to rank the formats).

## 7. The prototype: board program and webcam demo

What it does:

1. `laptop_demo.py` takes a webcam picture, cuts it to 96x96 colour, optionally blurs / darkens / adds noise
   on purpose (keys `b`, `d`, `n`), and sends it over the USB cable.
2. The board measures **brightness** and **sharpness** and uses **if / else rules** to pick FP32, INT16 or
   INT8 (rule and thresholds at the top of `prototype/board/main_functions.cc`).
3. The board runs the chosen model and sends back one line: model, answer, confidence, brightness, sharpness,
   time. The laptop shows it in a window.
4. Key `t` instead sends the same picture to all three models and writes the answers to `board_log.csv`
   (`p` / `o` first to say whether a person is in the picture). `summarize_log.py` counts them.

Message format (laptop to board): `0xAA 0x55`, one mode byte (0 = if/else rules, 1 = FP32, 2 = INT16,
3 = INT8), then 27,648 picture bytes (96 x 96 x 3, R, G, B). 115200 baud, so one picture takes about 2.4 s to send.

How it was built (ESP-IDF v6.0.3 installed with Espressif's EIM installer):

1. `idf.py create-project-from-example "espressif/esp-tflite-micro:hello_world"`, then
   `idf.py set-target esp32s3`.
2. Turn each model into a C array that stays in flash (the `const` matters), and copy the three files into `main/`:
   `xxd -i model_fp32.tflite | sed 's/unsigned char/alignas(16) const unsigned char/' > model_fp32.h`
   (same for `model_int8` and `model_int16`). These `.h` files are large and are not in the repo.
3. Copy the four files from `prototype/board/` over the project's (`main/main_functions.cc`,
   `main/CMakeLists.txt`, and `sdkconfig.defaults` and `partitions.csv` in the project root), then
   `rm -f sdkconfig`, `idf.py set-target esp32s3`, `idf.py build`.
4. Upload through the board's native **USB** socket (`idf.py -p <port> flash`; hold BOOT and tap RESET first
   if it fails). Uploads through the **COM** socket failed with checksum errors. The program's text and the
   picture transfer use the **COM / UART** socket, so use that one for the demo.
5. On the laptop (separate Python environment): `pip install pyserial opencv-python numpy`, then
   `python laptop_demo.py --port <COM socket port>`. Close any `idf.py monitor` first.

Things to know:

- The operations list in `main_functions.cc` needs `SHAPE`, `STRIDED_SLICE` and `PACK` besides the usual
  convolution, pooling, reshape, fully-connected and softmax operations.
- The thresholds in the if/else rule are **placeholders**. Brightness works as a "too dark" test; the
  sharpness number does not separate blur from noise (section 6.3), so it needs a better measure or should
  be dropped.
- With these numbers INT8 beats FP32 and INT16 on speed and memory while accuracy is about equal, so a
  "pick a format per picture" rule needs a reason beyond accuracy. An idea not yet tested properly: run
  INT8 first and run FP32 only when INT8 is unsure (`summarize_log.py` can score this from a log).
- The ESP32-S3 has no native FP16 or INT4 hardware.
- For a fair 16-bit speed number, Espressif's ESP-DL could be tried, but its quantizer (ESP-PPQ) takes an ONNX
  model, and its 16-bit mode differs from the 16x8 model here. The fine-tuned FP32 weights are currently saved
  only as `model_fp32.tflite`, so an ONNX file would have to be converted from that (or training re-run to
  also save the Keras model).
- Not done: more pictures and scenes, real low-light camera pictures (or pictures from the board's own
  camera), and energy measurements.

## 8. Future work

Collected from the sections above, roughly in order of value:

1. **Degradation-aware QAT.** Simulate the rounding during training on damaged pictures, instead of
   fine-tuning in FP32 and quantizing afterwards (see the literature review, section 3).
2. **Real camera pictures.** Test with the board's own camera and with real low-light and blurred
   pictures, and with damage types that were not used in training, so the robustness figures are not
   flattered by using one recipe for both (section 5).
3. **Calibrate INT8 / INT16 on damaged pictures** and check whether the dark-picture disagreements
   with FP32 shrink (section 1, point 5).
4. **A better selection rule.** The sharpness measure does not separate blur from noise (section 6.3).
   Replace it, or test "run INT8 first, run FP32 only when INT8 is unsure" with `summarize_log.py`.
5. **A larger board test.** More pictures, scenes and people; 20 or more pictures per kind of damage
   are needed to rank the formats (section 6.3).
6. **Energy per picture.** Accuracy is equal across formats, so any case for switching rests on speed,
   memory or energy; energy has not been measured.
7. **Isolate the speed-up.** Build with and without ESP-NN, vary the optimisation level, and compare
   the working memory in PSRAM against internal RAM (sections 6.1 and 6.3).
8. **FP16 and INT4.** The ESP32-S3 has no native hardware for either, so compare them offline, or
   try Espressif's ESP-DL (needs an ONNX model; the fine-tuned weights are currently saved only as
   `model_fp32.tflite`, so convert from that or re-run training and also save the Keras model).
