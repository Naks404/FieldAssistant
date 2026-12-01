# Field Assistant — On-Device Mobile Journalism (MoJo) Assistant

[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Source code, formative evaluation benchmarks, HPC dataset enrichment scripts, and neural network training pipeline for the ECE Diploma Thesis:

> **"Algorithmic Assistance in Capturing, Processing, and Managing Multimedia Content in Mobile Journalism (MoJo)"**  
> **Author:** Kyriazis Lialios — School of Electrical and Computer Engineering, Aristotle University of Thessaloniki (2026)  
> **Supervisor:** Prof. Charalampos Dimoulas

- **Enriched Speech DSP Dataset & Trained Model (Zenodo DOI):** [https://doi.org/10.5281/zenodo.24530146](https://doi.org/10.5281/zenodo.24530146)

---

## Repository Structure

```text
FieldAssistant/
├── app/                                            # Native Android application (Kotlin, Jetpack Compose, Camera2Interop)
│   └── src/main/
│       ├── java/.../                               # UI, CameraX/Camera2 manual controls, YuvConverter, Vosk ASR, PyTorch Lite
│       ├── python/                                 # Chaquopy Python kernels (CompositionAnalyzer, ExposureAnalyzer, AudioRenderer)
│       └── assets/                                 # Offline models (voxeffects_mobile.ptl, Vosk, SSD ResNet-10, SED)
├── python_scripts/
│   ├── hpc/                                        # Aristotle HPC cluster (SLURM) dataset enrichment & preprocessing
│   │   ├── alldaps.py                              # 6-level nested tree evaluation (2,520 VoxEffects chains × 1,300 DAPS files)
│   │   ├── audit_dataset.py                        # Completeness & integrity verification of raw JSONL outputs
│   │   ├── normalize_dataset.py                    # MAD outlier clipping & [0, 1] quality score normalization
│   │   ├── verify_bounds.py                        # Range & outlier distribution verification
│   │   ├── compare_rankings.py                     # Comparison of aggregation & ranking formulations (L1/L2/marginalized)
│   │   ├── diagnose_limiter.py                     # Limiter bias & zero-variance audit (justifying head pruning)
│   │   ├── extract_soft_targets.py                 # Module-specific marginalization & temperature-scaled Softmax targets
│   │   ├── prepare_ml_dataset.py                   # 80/20 speaker-independent split, 20 s slicing & HD linear STFT tensors
│   │   └── verify_dataset.py                       # Final target tensor & speaker-disjointness audit
│   ├── colab_test/                                 # Google Colab training & formative evaluation notebooks
│   │   ├── model_train.ipynb                       # KYROS-Net (ResNet-18, 5 output heads, SpecAugment, KLDivLoss) & .ptl export
│   │   ├── vosk_test.ipynb                         # Offline Vosk ASR Word Error Rate (WER) evaluation across 13 DAPS environments
│   │   ├── wb_benchmark.ipynb                      # 5 AWB methods & OLS calibration on SimpleCube++ (2,234 images)
│   │   └── exposure_benchmark_statistics_for_thresholds.ipynb  # IEA clipping percentile & threshold analysis
│   └── local_test/                                 # Local PC / Canon EOS 750D formative evaluation scripts
│       ├── benchmark_on_steroids.py                # 8 exposure metrics benchmark across 4,983 IEA bracketing groups
│       ├── exposure_stochastic_benchmark.xlsx      # Aggregated IEA hit-rate & stochastic offset error results
│       └── blur.py                                 # Real-time DSLR focus-operator contrast benchmark (LAP1/2/4, GRA6, MIS2)
├── LICENSE                                         # MIT License (source code)
└── README.md                                       # Documentation, build & reproduction instructions
```

---

## Build & Installation

### 1. Android Application (`Field Assistant`)

**Prerequisites:**
- **Android Studio** (with Kotlin & Android SDK support)
- **Python 3** installed locally (required by the Chaquopy Gradle plugin during compilation)
- An **Android device** supporting **Camera2 API** manual sensor controls (evaluated on Xiaomi Redmi Note 9 Pro, Android 12)

**Build Steps:**
1. Clone the repository:
   ```bash
   git clone https://github.com/Naks404/FieldAssistant.git
   cd FieldAssistant
   ```
2. Place/verify the required offline model assets inside `app/src/main/assets/`:
   - `voxeffects_mobile.ptl` and `speech_effect_chain_v2.json` — available from the [Zenodo archive](https://doi.org/10.5281/zenodo.24530146)
   - `model-en/` — Vosk offline ASR model (additional languages, including Greek, can be downloaded from [Vosk Models](https://alphacephei.com/vosk/models))
   - `deploy.prototxt`, `res10_300x300.caffemodel` (OpenCV SSD ResNet-10 face detector) and `model.yml.gz` (OpenCV SED / EdgeBoxes)
3. Open the project root in **Android Studio** and let **Gradle Sync** resolve the Kotlin, CameraX, Jetpack Compose, PyTorch Lite, Vosk, and Chaquopy Python dependencies (`opencv-python`, `numpy`, `scipy`).
4. Connect a physical Android device with **USB Debugging** enabled and click **Run** (or generate an APK via **Build → Build Bundle(s) / APK(s) → Build APK(s)**).
5. Grant **Camera**, **Microphone**, and **Storage/Media** permissions on first launch.

### 2. Reproducing KYROS-Net Training & Benchmarks (`python_scripts/`)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install numpy scipy opencv-contrib-python torch torchvision pedalboard vosk pandas matplotlib
```

- **KYROS-Net Training:** Download the raw [DAPS](https://ccrma.stanford.edu/~gautham/Site/daps.html) audio corpus (not redistributed for licensing reasons) along with the precomputed metrics from [Zenodo](https://doi.org/10.5281/zenodo.24530146) (bypassing the 3,276,000 HPC evaluations). Run `python_scripts/hpc/extract_soft_targets.py` and `prepare_ml_dataset.py` to generate the 80/20 speaker-independent split and 20 s linear STFT tensors, then run `python_scripts/colab_test/model_train.ipynb` in PyTorch (CUDA GPU recommended) to train the model and export `voxeffects_mobile.ptl`.
- **Vision & ASR Benchmarks:** Open the remaining notebooks in `python_scripts/colab_test/` (Vosk WER, SimpleCube++ AWB, IEA thresholds) or execute the scripts in `python_scripts/local_test/` (`benchmark_on_steroids.py` on IEA and `blur.py` on a live camera/DSLR stream).

---

## License

- **Source Code:** Licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details.
- **Dataset & Trained Model:** The enriched speech DSP dataset, preset configuration, and trained weights (`voxeffects_mobile.ptl`) archived on [Zenodo](https://doi.org/10.5281/zenodo.24530146) are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Third-Party Components:** External datasets, libraries, and pre-trained models (DAPS, VoxEffects, Vosk ASR, OpenCV SSD ResNet-10 / SED, PyTorch Lite) remain subject to their respective original licenses.
