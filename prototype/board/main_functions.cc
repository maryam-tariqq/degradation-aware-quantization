// Prototype program for the ESP32-S3 (ESP-IDF + esp-tflite-micro).
//
// What it does, in simple words:
//   1. Waits for a picture from the laptop (96 x 96 colour, sent over the USB cable).
//   2. Measures how bright and how sharp the picture is.
//   3. Uses simple if / else rules to pick a model: FP32, INT16 or INT8.
//   4. Runs that model and sends the answer back to the laptop.
//
// Messages from the laptop:  0xAA 0x55  <mode byte>  <27648 picture bytes (R,G,B order)>
//   mode byte, low part  : 0 = let the if/else rules choose, 1 = force FP32, 2 = force INT16, 3 = force INT8
//   mode byte, high part : picture bits. 0 = THE BOARD DECIDES (normal use, e.g. on a drone); 8 = keep the picture as it is (test only). 1 to 7 = the BOARD makes
//                          the picture coarser first (image quantization): only 2^bits brightness levels.
//                          Example: 0x43 = INT8 model, picture reduced to 4 bits per colour.
// Message back (one line):
//   RESULT model=INT8 answer=person conf=0.930 bright=123 sharp=88.0 time_ms=53 why=good_picture bits=4 quant_us=900 proc_ms=60 temp_before_c=38.2 temp_after_c=38.9 power=na

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "driver/temperature_sensor.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "main_functions.h"
#include "model_fp32.h"
#include "model_int16.h"
#include "model_int8.h"

#ifndef TFLITE_SCHEMA_VERSION
#define TFLITE_SCHEMA_VERSION 3
#endif

// ======================= THE SIMPLE RULES (change these numbers) =======================
// brightness is 0 (black) to 255 (white). sharpness is a number: bigger = sharper picture.
// These are STARTING GUESSES. Watch the "bright=" and "sharp=" numbers the board prints for
// clear, blurry and dark pictures from your own webcam, then change the three numbers below.
#define DARK_BELOW 60     // darker than this        -> bad picture
#define BLURRY_BELOW 40   // less sharp than this    -> bad picture
#define SLIGHT_BELOW 120  // less sharp than this    -> slightly soft picture

// IMAGE QUANTIZATION RULE (decided ON THE BOARD, no laptop needed).
// The board looks at how bright the picture is and picks how many bits per colour to keep.
// The numbers come from the 1,000-picture Kaggle test (image_bits_test.py):
//   normal / bright picture -> 4 bits is safe (no loss)
//   dark picture            -> 5 bits (4 bits starts to lose answers)
//   very dark picture       -> 8 bits (keep everything)
// The two brightness limits are STARTING GUESSES for the webcam (clear pictures read about 140-180,
// dark ones about 40-55). Change them after watching the "bright=" numbers the board prints.
#define VERY_DARK_BELOW 35       // brightness below this  -> very dark picture
#define DARK_BITS_BELOW 110      // brightness below this  -> dark picture
#define BITS_FOR_VERY_DARK 8
#define BITS_FOR_DARK 5
#define BITS_FOR_NORMAL 4
// =======================================================================================

namespace {

constexpr int kWidth = 96;
constexpr int kHeight = 96;
constexpr size_t kPictureBytes = kWidth * kHeight * 3;

enum Which { M_FP32 = 0, M_INT16 = 1, M_INT8 = 2 };

// ---- IMAGE QUANTIZATION (runs on the board) ------------------------------------------
// Makes the picture coarser: every colour value (0 to 255) is rounded to the nearest of
// 2^bits levels, then stored back as 0 to 255. bits 8 (or more) = no change.
// Example, 4 bits = 16 levels: 137 -> 136, 20 -> 17, 250 -> 255.
void quantizeImage(uint8_t* rgb, size_t count, int bits) {
  if (bits >= 8 || bits < 1) return;
  const int top = (1 << bits) - 1;      // highest level number
  uint8_t table[256];                   // answer for every possible pixel value, made once
  for (int v = 0; v < 256; v++) {
    int level = (v * top + 127) / 255;             // which level is closest
    table[v] = (uint8_t)((level * 255 + top / 2) / top);  // back to 0..255
  }
  for (size_t i = 0; i < count; i++) rgb[i] = table[rgb[i]];
}

// ---- BEGIN_PURE (tested on a laptop) -------------------------------------------------
void measureQuality(const uint8_t* rgb, int* bright, float* sharp) {
  static uint8_t gray[kWidth * kHeight];
  long sum = 0;
  for (int i = 0; i < kWidth * kHeight; i++) {
    int r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
    int v = (77 * r + 150 * g + 29 * b) >> 8;
    gray[i] = (uint8_t)v;
    sum += v;
  }
  *bright = (int)(sum / (kWidth * kHeight));

  double s1 = 0, s2 = 0;
  long n = 0;
  for (int y = 1; y < kHeight - 1; y++) {
    for (int x = 1; x < kWidth - 1; x++) {
      int c = gray[y * kWidth + x];
      int lap = gray[(y - 1) * kWidth + x] + gray[(y + 1) * kWidth + x] +
                gray[y * kWidth + x - 1] + gray[y * kWidth + x + 1] - 4 * c;
      s1 += lap;
      s2 += (double)lap * lap;
      n++;
    }
  }
  double mean = s1 / n;
  *sharp = (float)(s2 / n - mean * mean);
}

// Picks the picture bits from the brightness of the ORIGINAL picture.
int chooseBits(int bright) {
  if (bright < VERY_DARK_BELOW) return BITS_FOR_VERY_DARK;
  if (bright < DARK_BITS_BELOW) return BITS_FOR_DARK;
  return BITS_FOR_NORMAL;
}

// THE IF / ELSE LOGIC: picks the model from how good the picture is.
Which chooseModel(int bright, float sharp, const char** why) {
  if (bright < DARK_BELOW || sharp < BLURRY_BELOW) {
    *why = "bad_picture";
    return M_FP32;  // worst pictures: the careful, slow model
  } else if (sharp < SLIGHT_BELOW) {
    *why = "slightly_soft";
    return M_INT16;  // in between
  } else {
    *why = "good_picture";
    return M_INT8;  // clear pictures: the fast, small model
  }
}
// ---- END_PURE ------------------------------------------------------------------------

struct Net {
  const char* name = "";
  tflite::MicroInterpreter* interp = nullptr;
  TfLiteTensor* in = nullptr;
  TfLiteTensor* out = nullptr;
  bool ok = false;
};

Net nets[3];
tflite::MicroMutableOpResolver<24>* resolver = nullptr;
uint8_t picture[kPictureBytes];

void addOps() {
  resolver = new tflite::MicroMutableOpResolver<24>();
  resolver->AddConv2D();
  resolver->AddDepthwiseConv2D();
  resolver->AddAveragePool2D();
  resolver->AddReshape();
  resolver->AddFullyConnected();
  resolver->AddSoftmax();
  resolver->AddPad();
  resolver->AddMean();
  resolver->AddQuantize();
  resolver->AddDequantize();
  resolver->AddShape();
  resolver->AddStridedSlice();
  resolver->AddPack();
  resolver->AddRelu();
  resolver->AddRelu6();
  resolver->AddAdd();
  resolver->AddMul();
  resolver->AddConcatenation();
  resolver->AddLogistic();
  resolver->AddTranspose();
}

// Builds one model. If prefer_internal is true, we first try the board's fast internal
// memory for its working space and fall back to the big extra memory (PSRAM) if that fails.
bool initNet(Net& n, const char* name, const unsigned char* data, size_t internal_bytes,
             bool prefer_internal) {
  n.name = name;
  const tflite::Model* model = tflite::GetModel(data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("%s: model version not supported\n", name);
    return false;
  }
  for (int attempt = 0; attempt < 2; attempt++) {
    bool internal = prefer_internal && attempt == 0;
    size_t size = internal ? internal_bytes : (size_t)(1024 * 1024);
    uint32_t caps = internal ? (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
                             : (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    uint8_t* arena = (uint8_t*)heap_caps_malloc(size, caps);
    if (arena == nullptr) continue;
    // If something fails below we simply leave the memory unused (no clean-up on purpose:
    // clean-up of a half-built interpreter crashed the board in an earlier test).
    tflite::MicroInterpreter* it = new tflite::MicroInterpreter(model, *resolver, arena, size);
    if (it->AllocateTensors() == kTfLiteOk) {
      n.interp = it;
      n.in = it->input(0);
      n.out = it->output(0);
      n.ok = true;
      printf("%s ready (working memory in %s, uses %u bytes)\n", name,
             internal ? "internal RAM" : "PSRAM", (unsigned)it->arena_used_bytes());
      return true;
    }
  }
  printf("%s FAILED to start\n", name);
  return false;
}

void setInput(Net& n, const uint8_t* rgb) {
  TfLiteTensor* in = n.in;
  const size_t count = kPictureBytes;
  if (in->type == kTfLiteFloat32) {
    for (size_t i = 0; i < count; i++) in->data.f[i] = rgb[i] / 255.0f;
  } else if (in->type == kTfLiteInt8) {
    const float scale = in->params.scale;
    const int zp = in->params.zero_point;
    for (size_t i = 0; i < count; i++) {
      int q = (int)lroundf((rgb[i] / 255.0f) / scale) + zp;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      in->data.int8[i] = (int8_t)q;
    }
  } else if (in->type == kTfLiteInt16) {
    const float scale = in->params.scale;
    const int zp = in->params.zero_point;
    for (size_t i = 0; i < count; i++) {
      int q = (int)lroundf((rgb[i] / 255.0f) / scale) + zp;
      if (q < -32768) q = -32768;
      if (q > 32767) q = 32767;
      in->data.i16[i] = (int16_t)q;
    }
  }
}

float readOut(TfLiteTensor* o, int i) {
  if (o->type == kTfLiteFloat32) return o->data.f[i];
  if (o->type == kTfLiteInt8) return (o->data.int8[i] - o->params.zero_point) * o->params.scale;
  if (o->type == kTfLiteInt16) return (o->data.i16[i] - o->params.zero_point) * o->params.scale;
  return -1.0f;
}

bool runNet(Net& n, const uint8_t* rgb, float* p0, float* p1, long* ms) {
  setInput(n, rgb);
  int64_t t0 = esp_timer_get_time();
  TfLiteStatus st = n.interp->Invoke();
  int64_t t1 = esp_timer_get_time();
  if (st != kTfLiteOk) return false;
  *p0 = readOut(n.out, 0);
  *p1 = readOut(n.out, 1);  // output 1 = "person"
  *ms = (long)((t1 - t0) / 1000);
  return true;
}

bool readExact(uint8_t* buf, size_t len, int timeout_ms) {
  size_t got = 0;
  int64_t start = esp_timer_get_time();
  while (got < len) {
    int r = uart_read_bytes(UART_NUM_0, buf + got, len - got, pdMS_TO_TICKS(100));
    if (r > 0) {
      got += (size_t)r;
    } else if ((esp_timer_get_time() - start) / 1000 > timeout_ms) {
      return false;
    }
  }
  return true;
}

// ---- chip temperature (the ESP32-S3's own sensor inside the chip) ----
temperature_sensor_handle_t g_temp = nullptr;

void initTemperature() {
  // -10 to 80 degrees C is one of the chip's built-in ranges, good for normal use.
  temperature_sensor_config_t cfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(-10, 80);
  if (temperature_sensor_install(&cfg, &g_temp) != ESP_OK || temperature_sensor_enable(g_temp) != ESP_OK) {
    g_temp = nullptr;
    printf("Temperature sensor could not start (temperatures will show -999)\n");
  }
}

// Returns the chip temperature in degrees C, or -999 if the sensor is not working.
float readChipTemp() {
  float c = -999.0f;
  if (g_temp && temperature_sensor_get_celsius(g_temp, &c) != ESP_OK) c = -999.0f;
  return c;
}

void initAll() {
  initTemperature();
  uart_driver_install(UART_NUM_0, 4096, 0, 0, NULL, 0);
  printf("\nStarting. Free PSRAM: %u bytes\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  addOps();
  // INT8 is small, so its working space goes in the fast internal memory first.
  initNet(nets[M_INT8], "INT8", model_int8_tflite, 160 * 1024, true);
  initNet(nets[M_FP32], "FP32", model_fp32_tflite, 0, false);
  initNet(nets[M_INT16], "INT16", model_int16_tflite, 0, false);
}

}  // namespace

void setup() {}

void loop() {
  static bool started = false;
  if (!started) {
    started = true;
    initAll();
    printf("READY\n");
    fflush(stdout);
  }

  // Wait for the two start bytes 0xAA 0x55.
  uint8_t b = 0;
  if (uart_read_bytes(UART_NUM_0, &b, 1, pdMS_TO_TICKS(1000)) != 1 || b != 0xAA) return;
  if (uart_read_bytes(UART_NUM_0, &b, 1, pdMS_TO_TICKS(200)) != 1 || b != 0x55) return;

  uint8_t mode_byte = 0;
  if (!readExact(&mode_byte, 1, 1000)) return;
  const uint8_t mode = mode_byte & 0x0F;       // which model
  int forced_bits = (mode_byte >> 4) & 0x0F;   // only used for experiments (0 = board decides)
  if (forced_bits > 8) forced_bits = 8;
  if (!readExact(picture, kPictureBytes, 15000)) {
    printf("ERROR picture was not complete\n");
    fflush(stdout);
    uart_flush_input(UART_NUM_0);
    return;
  }

  // Everything from here to the answer is the BOARD's own processing time.
  const int64_t proc_start = esp_timer_get_time();
  const float temp_before = readChipTemp();

  // 1. Look at the ORIGINAL picture.
  int bright = 0;
  float sharp = 0;
  measureQuality(picture, &bright, &sharp);

  // 2. The board decides how many bits to keep (unless an experiment forces a number).
  const int bits = (forced_bits != 0) ? forced_bits : chooseBits(bright);

  // 3. IMAGE QUANTIZATION on the board: make the picture coarser, then the model uses it.
  const int64_t q_start = esp_timer_get_time();
  quantizeImage(picture, kPictureBytes, bits);
  const long quant_us = (long)(esp_timer_get_time() - q_start);

  // Pick the model: either forced by the laptop, or by the if/else rules.
  const char* why = "forced_by_laptop";
  Which which;
  if (mode == 1) {
    which = M_FP32;
  } else if (mode == 2) {
    which = M_INT16;
  } else if (mode == 3) {
    which = M_INT8;
  } else {
    which = chooseModel(bright, sharp, &why);
  }
  if (!nets[which].ok) {  // chosen model did not start: fall back to INT8
    which = M_INT8;
    why = "fallback_to_int8";
  }

  float p0 = 0, p1 = 0;
  long ms = 0;
  if (!runNet(nets[which], picture, &p0, &p1, &ms)) {
    printf("ERROR model %s failed to run\n", nets[which].name);
    fflush(stdout);
    return;
  }
  const float temp_after = readChipTemp();
  const long proc_ms = (long)((esp_timer_get_time() - proc_start) / 1000);
  // time_ms   = the model alone.  quant_us = the picture quantization alone (microseconds).
  // proc_ms   = ALL the board's work on this picture (quantize + quality check + model).
  // temp_*    = chip temperature before the work and right after it.
  // power     = the chip cannot measure its own power: needs an outside meter (shown as na).
  printf("RESULT model=%s answer=%s conf=%.3f bright=%d sharp=%.1f time_ms=%ld why=%s bits=%d quant_us=%ld "
         "proc_ms=%ld temp_before_c=%.1f temp_after_c=%.1f bits_by=%s power=na\n",
         nets[which].name, (p1 > p0) ? "person" : "no_person", p1, bright, sharp, ms, why, bits, quant_us,
         proc_ms, temp_before, temp_after, (forced_bits != 0) ? "laptop_test" : "board_rule");
  fflush(stdout);
}
