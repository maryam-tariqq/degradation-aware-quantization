# Literature Review: Camera-Aware Quantization for Robust TinyML Vision

## 1. Purpose of this review

Our project builds a person / no-person detector for a low-cost microcontroller camera (ESP32-S3).
It asks two connected questions:

1. What happens to a compressed (quantized) model when the camera gives bad pictures: blur, low light, noise, JPEG artefacts?
2. Can we make the model more robust by training it on damaged pictures?

We read four papers: one on the task and dataset, one on benchmarking tiny models, one on quantization, and one on robustness to image corruptions. This review summarises each in our own words and explains how they shape the project.

---

## 2. TinyML and the Visual Wake Words task

**TinyML** means running a neural network on a tiny, low-power device. Microcontrollers have very little memory: typically about 100 to 320 KB of on-chip RAM and 256 KB to 1 MB of flash storage <!-- TODO: confirm which paper states these figures before citing them -->. A model for such a device must therefore be small and cheap to run.

**Visual Wake Words (Chowdhery et al., 2019).** This paper introduced a dataset for exactly this setting. The task is to decide whether a person is present in a picture, which works like a "wake word" for vision (similar to "Hey Google" for audio). The images come from COCO and are labelled person / not person. The authors treat memory as a hard limit: within a footprint of about 250 KB, several mobile models reach 85 to 90% accuracy, and they chart the best trade-off between accuracy and memory. The design choices they vary are the input image resolution, the number of channels and the depth of the model. The lesson for us is that on a microcontroller, accuracy cannot be judged alone; it has to be weighed against memory.

**MLPerf Tiny (Banbury et al., 2021).** This is the first industry-standard benchmark suite for ultra-low-power machine learning, built by more than 50 organisations. It has four benchmarks: keyword spotting, visual wake words, image classification and anomaly detection. It measures accuracy, latency and energy, not accuracy alone. Its modular design lets different hardware and software stacks be compared fairly, and each benchmark ships with a dataset, a reference model, a quality target, training scripts and pretrained models.

**Why it matters to us.** Our base model is the MLPerf Tiny visual wake words reference model: a MobileNetV1 with width 0.25, 96x96 colour input and two outputs (person and no person). Using it gives us a recognised starting point and a published accuracy (about 85%) to compare against.

---

## 3. Quantization

**What it is.** Quantization stores each number of the model with fewer bits, so the model becomes smaller and faster.

**Jacob et al. (2018).** The authors propose a quantization scheme that lets inference run using integer arithmetic only, which is more efficient than floating-point arithmetic on common hardware. They pair it with a training procedure designed for it: during training, the rounding that will happen at inference is simulated, so the model learns to cope with it. The result is accuracy close to the floating-point model, and a better trade-off between accuracy and on-device speed. This holds even for MobileNets, which are already designed to be efficient. They show it on ImageNet classification and COCO detection on ARM CPUs.

The paper also contrasts its approach with earlier work on binary and ternary networks (BNN, TWN, XNOR-Net), which push weights and activations down to one or two bits. The authors point out that many quantization approaches do not deliver efficiency gains that are verified on real hardware, so they focus on 8-bit integers that ordinary CPUs can use well.

**Two ways to quantize.**

| Method | How it works | Strength | Weakness |
|---|---|---|---|
| Post-training quantization (PTQ) | Train normally in FP32, then shrink the model at the end using a small calibration set to choose the number ranges | Fast and easy | The model never learned to work despite the rounding |
| Quantization-aware training (QAT) | Simulate the rounding during training | The model adapts, usually giving better accuracy | More work, needs retraining |

**Why it matters to us.** 8-bit integer is the format that runs fast on the ESP32-S3. In our board tests (README, section 6.1), INT8 took about 53 ms per picture against about 1,738 ms for FP32, roughly 33 times faster, with about 69% less working memory.

---

## 4. Robustness to image corruptions

**Hendrycks and Dietterich (2019).** Classifiers are usually judged on clean test pictures, but real inputs are often corrupted. The authors built **ImageNet-C**: 15 types of corruption in four groups (noise, blur, weather, digital), each at five severity levels, giving 75 corruptions in total. Several are directly relevant to a cheap camera: Gaussian noise (which can appear in low light), defocus and motion blur, brightness changes and JPEG compression.

They measure robustness with the **mean Corruption Error (mCE)**, which normalises each model's errors by those of AlexNet, and a **Relative mCE**, which measures how much accuracy drops compared with clean pictures.

Their main findings:

- From AlexNet to ResNet, clean accuracy improved a lot, but robustness relative to clean accuracy barely changed.
- Robustness improved with some preprocessing (histogram equalisation), multi-scale architectures and larger networks.
- Work they cite found that fine-tuning on one type of blur does not carry over to other blurs, and that fine-tuning on noisy images can cause underfitting.
- Smaller models built for mobile devices were not more robust.
- Networks should not be trained on the benchmark's own corruptions, because that makes robustness look better than it is. The authors provide extra held-out corruption types for validation.

**Limit of this paper for our purposes.** It studies full-size ImageNet models and does not look at quantization.

---

## 5. How the papers connect to our project

| Topic | Covered by |
|---|---|
| Tiny person detection under strict memory limits | Chowdhery et al.; Banbury et al. |
| 8-bit quantization and training for it | Jacob et al. |
| Robustness to noise, blur, brightness and compression | Hendrycks and Dietterich |

None of the four papers studies the combination: how different quantized formats behave on degraded pictures from a low-cost microcontroller camera, and whether training on damaged pictures helps. This is the gap our project addresses. (This is based on the papers we read; we have not done an exhaustive search of the field.)

**What we did, in relation to the papers**

- **Base model:** the MLPerf Tiny visual wake words reference model.
- **Damage types:** noise, blur, low brightness and JPEG compression, each at several severity levels, following the categories used by Hendrycks and Dietterich.
- **Method:** we fine-tuned the FP32 model on a mix of clean and damaged pictures, then applied post-training quantization to INT8 and INT16 (16x8). We did not do full degradation-aware quantization-aware training, which Jacob et al.'s training idea would suggest. This remains future work.
- **What we expected, and what we found.** We expected that quantization would make bad pictures hurt even more. Our results did not support this as the main effect. Before fine-tuning, FP32, INT16 and INT8 all failed together on damaged pictures, and after fine-tuning they performed almost the same. The main weakness was that the model had never seen damaged pictures, not the number precision. INT8 did disagree with FP32 more on dark pictures, but this did not change accuracy.
- **Speed and memory.** Because accuracy is about equal across formats, any reason to choose a format has to come from speed, memory or energy, which is where INT8 clearly wins on the ESP32-S3.

**Cautions that come from the papers**

- Hendrycks and Dietterich warn against training on the same corruptions used for testing. Our training damage and test damage use the same software recipe, so our robustness figures may be too optimistic. Real camera pictures and held-out damage types are needed to confirm them.
- Their finding that small mobile-style models are not automatically robust fits our observation that the original model collapsed on damaged pictures.
- Jacob et al.'s emphasis on real hardware matches our board measurements: the speed gain showed up on the ESP32-S3 with the right software setup, not in the first Arduino test.

---

## 6. Summary of papers

| Paper | Main idea | What we take from it |
|---|---|---|
| Chowdhery et al. (2019), *Visual Wake Words Dataset* | Person / not-person dataset for microcontrollers; accuracy must be weighed against memory (about 250 KB, 85 to 90% accuracy) | The task and data source |
| Banbury et al. (2021), *MLPerf Tiny Benchmark* | Standard benchmark suite measuring accuracy, latency and energy for tiny devices | Our reference model and its published accuracy |
| Jacob et al. (2018), *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* | Integer-only inference and training that simulates quantization (QAT) | The meaning of PTQ and QAT; why 8-bit integers are the practical format |
| Hendrycks and Dietterich (2019), *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* | ImageNet-C: 15 corruption types at 5 severities; mCE metric | Our damage types and severity levels; the warning about testing on the training recipe |

---

## 7. References

1. A. Chowdhery, P. Warden, J. Shlens, A. Howard, R. Rhodes. *Visual Wake Words Dataset.* arXiv:1906.05721, 2019. https://arxiv.org/abs/1906.05721
2. C. Banbury et al. *MLPerf Tiny Benchmark.* NeurIPS Datasets and Benchmarks Track, 2021. arXiv:2106.07597. https://arxiv.org/abs/2106.07597
3. B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR, 2018, pp. 2704-2713. DOI 10.1109/CVPR.2018.00286. arXiv:1712.05877.
4. D. Hendrycks, T. Dietterich. *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.* ICLR, 2019. arXiv:1903.12261. https://arxiv.org/abs/1903.12261
