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
| 2c | **Image quantization on the board**: the board rounds each picture's pixels to fewer bits, and reports how long it took | **Done and first-tested on the board** (section 8): 1,000-picture accuracy-versus-bits on the laptop with the board's rule, plus a 12-picture run on the board itself. The board run is small; a larger one is still to do |

---

## Summary of findings (so far)

1. **The weakness is the damage, not the number format.** The original model fell to about 50% (guessing)
   on heavy blur, darkness and noise in all three formats alike (40-picture test).
2. **Degradation-aware fine-tuning fixes most of it.** FP32 fine-tuned on clean plus randomly damaged
   pictures: damaged-picture accuracy 68.4% to 79.3%, clean 85.1% to 86.0% (798 held-out pictures).
3. **After fine-tuning, plain post-training quantization costs almost nothing.** On 1,000 fresh pictures at
   15 damage levels (differences under about 2.5 points are noise):

   | | FP32 | INT16 (16x8) | INT8 |
   |---|---|---|---|
   | Clear pictures | 87.0% | 86.7% | 86.6% |
   | Average over damaged levels | 78.6% | 78.4% | 78.5% |
   | Robustness gap (clear minus damaged) | 8.4 points | 8.3 points | 8.1 points |
   | Model file | 854 KB | 344 KB | 311 KB |

   INT8 disagrees with FP32 on more dark pictures (22 / 47 / 67 of 1,000 at brightness x0.5 / x0.3 / x0.2),
   but the disagreements cancel out. Quantization did not visibly amplify the damage in this setup.
4. **On the ESP32-S3 all three formats run, but the software decides the speed** (section 6):

   | | FP32 | INT16 (16x8) | INT8 |
   |---|---|---|---|
   | Time per picture (ESP-IDF, `esp-tflite-micro`) | 1.7 s | 5 s | **42 to 53 ms** |
   | Working memory | 315 KB | 173 KB | 99 KB |

   INT8 is about 40x faster than FP32 because Espressif's speed-up code covers INT8; FP32 and INT16 run on
   plain code. In the Arduino library INT8 was no faster than FP32 (4.3 s against 4.6 s) and INT16 did not
   run at all. The speed ranking comes from the software available, not only from the number format.
5. **Live webcam test (17 pictures, section 6.3):** the three formats gave the same answer on 16 of 17
   pictures. Noise was the hardest damage for every format. Brightness works as a "too dark" detector; the
   sharpness measure cannot tell blur from noise.
6. **A camera-aware format switch has no accuracy argument.** The formats agree almost everywhere, so no rule
   (picture quality, or "run FP32 when INT8 is unsure") beat always using INT8. Any switching rule would have
   to be justified by time or memory.

7. **Image quantization (fewer bits per pixel), 1,000 pictures, section 8:** rounding the picture's pixels to
   fewer levels costs almost nothing down to 4 bits (damaged-picture average 78.5% at 8 bits, 77.6% at 4 bits
   for INT8), loses about 2.5 points at 3 bits, about 8 points at 2 bits and about 18 points at 1 bit. FP32,
   INT16 and INT8 react the same way. Dark and blurry pictures need more bits (4 to 5) than noisy ones (3).
   On the board the rounding takes about 1.2 ms for a whole picture at any bit size. A first run on the board
   itself (12 webcam pictures, 7 bit sizes each, INT8) agrees: the board's answer stayed the same as at 8 bits
   for all 12 pictures at 6 bits, 11 of 12 at 5 and 4 bits, 8 of 12 at 3 bits and 7 of 12 at 2 and 1 bits.

Limits on all of the above: 17 live pictures, one webcam and one person; damage is made in software;
speed was measured on a plain grey picture; the original model has probably seen many of the COCO pictures
(do not quote 86 to 87% as a benchmark); INT8 / INT16 were calibrated on clean pictures only; INT16 here
is the 16x8 mode (8-bit weights); only FP32, INT16 and INT8 were tested.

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
| `results/` | Printed results (`image_bits_1000pictures.txt`: accuracy against pixel bits, laptop; `board_bits_log_12pictures.csv`: the 12-picture run on the board, corrected label; `board_bits_log_raw_as_logged.csv`: the same as logged; `board_bits_first_runs.csv`: first board timings) |
| `prototype/board/` | ESP32-S3 program (`main_functions.cc`) and its build settings (`CMakeLists.txt`, `sdkconfig.defaults`, `partitions.csv`) |
| `prototype/laptop/laptop_demo.py` | Webcam, damage on purpose, send to the board, show the answer; key `t` tests all three models on the same picture |
| `image_bits_test.py` | Kaggle test: accuracy of FP32 / INT16 / INT8 when pixels are rounded to 8, 6, 5, 4, 3, 2, 1 bits (same rule as the board) |
| `prototype/laptop/summarize_bits.py` | Counts a `board_bits_log.csv` (bits, answers, quantize and processing time) |
| `prototype/laptop/summarize_log.py` | Counts a `board_log.csv` made by `laptop_demo.py` |

## 5. Things to be honest about

- `model_int16.tflite` is TensorFlow's "16x8" mode (16-bit activations, **8-bit** weights).
  Espressif's ESP-DL / ESP-PPQ INT16 uses 16-bit weights, which is a different thing.
- Damaged pictures in all tests are made in software, with the same recipe used in training.
  Real camera pictures are still needed to confirm the robustness carries over.
- INT8 / INT16 were calibrated on clean pictures only.
- The 40-picture tests are very noisy (one picture is 2.5 points).
- Only FP32, INT16 (16x8) and INT8 were tested. FP16 and INT4 were not.
- The board's image-quantization rule uses laptop results; the run on the board itself has only 12 pictures and INT8 (section 8).
- Because accuracy is the same across formats, any reason to switch formats per picture has to come from
  speed, memory or energy. Speed and memory are measured in section 6. Energy has not been measured.

## 6. Results on the ESP32-S3 board

Board: ESP32-S3 "N16R8" (16 MB flash, 8 MB octal PSRAM) at 240 MHz. The three models in
`models/robust/` were turned into C arrays and stored in flash. Each model was run 5 times on a plain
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
- Everything not yet done is listed under Future work (section 9).

## 8. Image quantization on the board (pixels to fewer bits)

**What it is.** A camera gives each colour of each pixel as 8 bits (256 levels). Image quantization rounds
every pixel to fewer levels: 6 bits = 64 levels, 4 bits = 16, 2 bits = 4, 1 bit = 2. This is a different step
from shrinking the model's numbers (FP32 / INT16 / INT8). The model still needs its own input conversion
(decimal numbers for FP32, whole numbers for INT8 and INT16), which the board also does.

**Where it runs.** On the ESP32-S3, in `quantizeImage()` in `prototype/board/main_functions.cc`. The laptop
only sends the normal 8-bit picture. In normal use the board decides the number of bits itself (no laptop
instruction), because the aim is a board on a drone with no laptop. Rule (starting values, tune on real
brightness readings): brightness 110 or more gives 4 bits, 35 to 109 gives 5 bits, below 35 gives 8 bits.
`bits_by=board_rule` in the answer line shows that the board chose; `laptop_test` means the demo forced a
number for an experiment (key `f`, or `--bits`).

**Rounding rule** (the same code on the board and in `image_bits_test.py`): level = (v x top + 127) / 255,
value = (level x 255 + top / 2) / top, with top = 2^bits - 1, whole-number maths.

**Accuracy against bits** (`image_bits_test.py`, 1,000 pictures, 15 damage levels, fine-tuned models; the
8-bit rows match the earlier results; differences under about 2.5 points are noise;
full table in `results/image_bits_1000pictures.txt`). Average over the damaged levels:

| Pixel bits | FP32 | INT16 | INT8 |
|---|---|---|---|
| 8 | 78.6% | 78.4% | 78.5% |
| 6 | 78.3% | 78.3% | 78.3% |
| 5 | 78.4% | 78.3% | 78.2% |
| 4 | 78.1% | 77.8% | 77.6% |
| 3 | 76.3% | 76.2% | 76.0% |
| 2 | 70.1% | 69.9% | 69.8% |
| 1 | 60.1% | 60.3% | 60.4% |

Fewest bits that lose under 1 point against 8 bits (INT8): clear 4; slight blur 4; strong blur 5; slightly
dark 5; dark 5; very dark 8 (5 if 2.5 points of loss is acceptable); noise 3 to 5; JPEG 3 to 5.
FP32, INT16 and INT8 need the same bits, so the bit choice depends on the picture and not on the model.
Single cells jump by 2 to 3 points, so read the pattern, not one number.

**Time on the board** (86 runs of INT8 on the board, `results/board_bits_log_12pictures.csv`):

| What | Time |
|---|---|
| Quantizing one 96x96x3 picture, 6 to 1 bits | about 1.19 ms (1,185 to 1,195 microseconds, average 1,188) |
| At 8 bits (nothing to round) | 1 microsecond |
| INT8 model alone | 42 ms (every run) |
| All the board's work on one picture | 72 to 76 ms (average 74) |
| FP32 model alone / all work (one dark picture, earlier run) | 1,731 ms / 1,753 ms |

The rounding time does not depend on the bit size, and it is small next to the model. Fewer bits therefore
do not make the model faster here. The gain would be in picture size (memory, radio) on the device.

**Accuracy on the board (12 webcam pictures, INT8, `results/board_bits_log_12pictures.csv`).** Each picture
was sent to the board at 8, 6, 5, 4, 3, 2 and 1 bits (key `s`), so 84 board answers. Scenes: clear 5
pictures, dark 4, noise 3. The two columns are: how many answers equal the answer at 8 bits, and how many
answers are right.

| Pixel bits | Same answer as at 8 bits | Right (of 12) |
|---|---|---|
| 8 | 12 of 12 | 6 |
| 6 | 12 of 12 | 6 |
| 5 | 11 of 12 | 7 |
| 4 | 11 of 12 | 5 |
| 3 | 8 of 12 | 4 |
| 2 | 7 of 12 | 5 |
| 1 | 7 of 12 | 7 |

How to read it: the best measure of the effect of fewer bits is "same answer as at 8 bits". It follows the
laptop result: little change down to 4 bits, a real change from 3 bits down. The "right" column is
**not** a good measure here. Only 6 of 12 pictures are right even at 8 bits (the 6 wrong ones are 2 clear
person pictures, 2 dark pictures and 2 noisy person pictures), so the webcam pictures are hard for this
model and the reason has not been investigated. At 2 and 1 bits the board mostly says "no person",
which gets a no-person picture right by luck, so those cells mean nothing. In the dark pictures, 3 and 2 bits
turned two "no person" pictures into "person" with confidence 0.5 to 0.66.

Board rule check: two pictures sent without forcing the bits (key SPACE): brightness 123 got 4 bits and
brightness 104 got 5 bits, as the rule says.

Data note: the sweep logged at 21:02:47 was labelled `no_person`, but a person was in that picture (the
user confirmed). It is corrected to `person` in `board_bits_log_12pictures.csv`; the file as logged is kept as
`board_bits_log_raw_as_logged.csv`.

**How to log it.** `laptop_demo.py` now saves every picture sent to the board in `board_bits_log.csv`
(columns: scene, truth, model, answer, correct, brightness, bits, who chose the bits, quantize time, model
time, all-work time). Key `s` sends the same picture at 8, 6, 5, 4, 3, 2 and 1 bits and logs each one
(press `p` or `o` first). `summarize_bits.py board_bits_log.csv` counts the log by bit size and by scene.
Chip temperature is printed in the answer line but is not logged: the sensor is inside the chip, follows
changes well but is not accurate in absolute terms. Power cannot be measured by the chip (`power=na`);
it needs an outside meter (USB power meter, or an INA219 / INA226 sensor).

**What is and is not shown.**

- Accuracy against bits comes from the laptop (1,000 pictures), with exactly the board's rounding rule.
  The board run has only 12 pictures, one INT8 model and one webcam, so it shows the same trend but cannot give
  percentages. A larger board run (20+ labelled pictures per scene, also FP32 and INT16) is still to do.
- The webcam already gives 8-bit pixels, so this is a second, coarser quantization. A real ESP32-S3 camera
  module also quantizes inside its sensor chip and may output RGB565 (5, 6 and 5 bits) or JPEG.
- The brightness limits of the bit rule are guesses from a few webcam readings (clear 140 to 180, dark
  40 to 55). The bit rule depends on the 1,000-picture table above, not on the board.

## 9. Future work (still needed for the full research)

Ordered by how much each adds to the research question. Items 1 and 2 are the parts of the proposal
that are not done yet.

0. **Finish the board-side image quantization study.** Repeat the board run with 20+ labelled pictures per
   scene (the first run had 12), for FP32 and INT16 as well as INT8, and compare with the laptop table; tune the brightness limits of the bit rule; add an outside power meter
   (or INA219 sensor) and a long run to see how the chip temperature climbs; capture the picture on the board
   from the ESP32-S3 camera module and quantize it there (the laptop is only a stand-in for the drone's camera).
1. **Quantization-aware training (QAT).** Train a standard QAT model and a **degradation-aware QAT** model
   (damaged pictures during QAT), then compare both with the PTQ and FP32 results above (accuracy under each
   damage, robustness gap, size). Some damaged pictures with a person are still answered wrongly; QAT might help, but that is not shown. Our fine-tuning plus PTQ already closes most of the gap, so this must show
   what QAT adds on top; it may be small at 8 bits and larger at fewer bits.
2. **Validation on real ESP32-S3 camera images.** Capture and label pictures with an ESP32-S3 camera module
   (including its own JPEG output and real low light), run them on the board, and check that the robustness
   seen on software-damaged pictures carries over. This needs the camera hardware.
3. **Lower-bit models.** INT4 and mixed precision (for example 4-bit weights with 8-bit activations). The
   ESP32-S3 has no native INT4 or FP16, so accuracy can be simulated on the laptop; board speed and energy
   cannot be claimed. A true 16-bit-weights version through ESP-DL / ESP-PPQ (ONNX route) would give a fairer
   INT16 speed number.
4. **Better damage models.** A real motion-blur kernel instead of Gaussian blur; JPEG at the camera's
   actual quality; a sensor-noise model fitted to measured camera noise; combined damages.
5. **Calibrate PTQ on damaged pictures** (this work used clean pictures only), especially for INT8 on dark
   pictures, where it disagreed with FP32 most.
6. **A stronger evaluation.** More pictures per damage level (20+ live pictures per kind, thousands offline),
   more than one scene and person, repeated runs or confidence intervals, and a benchmark set the starting
   model has not seen.
7. **Deployment measurements.** Build with performance optimisation (`-O2`) and compare internal RAM and
   PSRAM working memory for each model; measure energy per picture; raise the serial speed above 115200 baud
   for faster picture transfer; test the board's own camera instead of sending pictures from a laptop.
8. **A switching rule that earns its place (optional).** Only worth building if it saves measured time or
   memory. Needs a quality measure that separates blur from noise (for example, sharpness divided by
   brightness, plus a noise estimate) and a proper test of the "INT8 first, FP32 only when unsure" idea
   on 20+ pictures per kind (`summarize_log.py` can score it from a log).
