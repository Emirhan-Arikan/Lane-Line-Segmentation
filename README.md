# Real-Time ADAS Lane Line Segmentation (`U-Net-small` vs. Classical CV)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Shadow-robust binary lane segmentation (`0: background`, `1: lane`) on the **TuSimple Lane Detection** benchmark (`5,580` cleaned and `1:1:1` lighting/shadow-balanced frames with zero sequence leakage), comparing two classical baselines (**HSV + Canny + HoughLinesP** and **HSV + Multi-Scale Uniform LBP + Random Forest**) against a lightweight **1.94M-parameter `U-Net-small`** (`7.46 MB` checkpoint, **~5–7 ms / 150+ FPS** on GPU) paired with an interactive **Streamlit** video demo.

---

## Key Highlights

- **Full Clean & Balanced TuSimple Curation:** Scanned all `6,408` labeled frames (`train_set` + `test_set`), removed `826` perceptual-hash (`pHash`, Hamming ≤ 4) near-duplicates, applied Haar Cascade face/plate privacy blurring, and balanced `5,580` frames `1:1:1` across **Shadowed / Partial Shadow** (`1,860`), **Normal Lighting** (`1,860`), and **High Brightness** (`1,860`).
- **Zero Data Leakage (`group_id` Split):** Bucketed 19-digit nanosecond timestamps into 60-second driving sequence blocks (`467` groups) and split `70%` Train (`3,908`) / `15%` Validation (`838`) / `15%` Locked Test (`834`) with verified zero overlap across sequences and clip folders.
- **Class-Imbalance-Aware Training:** Lanes occupy only `4.23%` of pixels (`22.64:1` background-to-lane ratio). `U-Net-small` is trained with `0.5 * WeightedBCE(pos_weight=4.0) + 0.5 * SoftDiceLoss`, `CosineAnnealingLR`, and `RandomShadow` augmentation, followed by validation threshold optimization (`0.70`) and probability calibration (`Brier = 0.0163`, `ECE = 0.0136`).
- **Strong Shadow Robustness & Real-Time Footprint:** `U-Net-small` achieves **`0.6476` IoU**, **`0.7861` Dice**, and **`0.8882` Macro-F1** on the locked test set while maintaining the lowest lighting-subgroup Recall variance (**`ΔRecall = 0.0353`**).

---

## Locked Test Set Results (`n = 834`)

| Method | IoU | Dice | Macro-F1 | Recall | Precision | Image IoU (Mean ± Std) | Latency (ms/frame) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline 1:** HSV + Canny + HoughLinesP | 0.2541 | 0.4053 | 0.6893 | 0.4170 | 0.3942 | 0.247 ± 0.096 | 5.8 |
| **Baseline 2:** HSV + LBP + Random Forest | 0.2845 | 0.4430 | 0.7078 | 0.4968 | 0.3997 | 0.288 ± 0.082 | 22.2 |
| **Proposed:** U-Net-small (`BCEDice`, 1.94M) | **0.6476** | **0.7861** | **0.8882** | **0.8177** | **0.7569** | **0.657 ± 0.100** | **6.7** |

### Lighting & Shadow Subgroup Performance

| Subgroup (`n`) | Method | IoU | Dice | Macro-F1 | Recall | FP Rate (%) |
|---|---|---:|---:|---:|---:|---:|
| **Shadowed / Partial Shadow** (`260`) | Baseline 1: HSV + Hough | 0.2290 | 0.3726 | 0.6727 | 0.3960 | 2.974 |
| **Shadowed / Partial Shadow** (`260`) | Baseline 2: HSV + LBP + ML | 0.2825 | 0.4406 | 0.7080 | 0.4728 | 2.745 |
| **Shadowed / Partial Shadow** (`260`) | **U-Net-small** | **0.6358** | **0.7773** | **0.8840** | **0.8010** | **1.060** |
| **Normal Lighting** (`272`) | Baseline 1: HSV + Hough | 0.2446 | 0.3931 | 0.6833 | 0.3773 | 2.465 |
| **Normal Lighting** (`272`) | Baseline 2: HSV + LBP + ML | 0.2872 | 0.4463 | 0.7101 | 0.4604 | 2.739 |
| **Normal Lighting** (`272`) | **U-Net-small** | **0.6416** | **0.7817** | **0.8857** | **0.8119** | **1.206** |
| **High Brightness** (`302`) | Baseline 1: HSV + Hough | 0.2831 | 0.4413 | 0.7074 | 0.4702 | 2.933 |
| **High Brightness** (`302`) | Baseline 2: HSV + LBP + ML | 0.2838 | 0.4422 | 0.7055 | 0.5493 | 4.150 |
| **High Brightness** (`302`) | **U-Net-small** | **0.6626** | **0.7970** | **0.8938** | **0.8363** | **1.164** |

---

## Visual Comparison & Error Analysis

![Locked Test Set Visual Comparison and Shadow Error Analysis](artifacts/shadow_error_analysis.png)

<p align="center">
  <img src="artifacts/test_metrics_comparison.png" width="49%" alt="Test Metrics Comparison"/>
  <img src="artifacts/subgroup_shadow_chart.png" width="49%" alt="Lighting and Shadow Subgroup Chart"/>
</p>

---

## Interactive Streamlit Video Demo

The repository includes an interactive Streamlit application ([app.py](app.py)) powered by [lane_engine.py](lane_engine.py) for real-time dashcam inference and side-by-side comparison:

- **Side-by-Side & Full-Screen Modes:** Compare any two methods (`U-Net-small`, `HSV + Hough`, `HSV + LBP + RF`, or `Original Video`) on the same video or two independent videos.
- **Custom Video Upload:** Auto-discovers local `.mp4/.avi/.mov/.mkv` files or accepts custom dashcam uploads via the sidebar.
- **Live Controls:** Decision threshold (`0.20–0.90`), temporal EMA smoothing (`0.00–0.80`), bottom hood crop (`0–20%`), render styles (`Lane Overlay`, `Binary Mask`, `Probability Heatmap`), frame scrubber, live latency/FPS telemetry, and **Backup MP4 Export**.

### Quick Start

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install -r requirements.txt
   ```
   *(For GPU acceleration, install the CUDA-enabled PyTorch wheel matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/).)*

2. **Launch the interactive demo** (`artifacts/best_unet_small.pt` is included):
   ```bash
   streamlit run app.py
   ```
   Or on Windows PowerShell:
   ```powershell
   .\run_demo.ps1
   ```
   You can test immediately using open-source dashcam videos such as Udacity's [`project_video.mp4` and `challenge_video.mp4`](https://github.com/udacity/CarND-Advanced-Lane-Lines), or upload your own highway driving video.

3. *(Optional)* **Re-train Baseline 2 (`HSV + LBP + Random Forest`) or the full notebook:**
   Place the TuSimple dataset (`train_set/` + `test_set/`) under `tusimple_labeled_compact/` and run:
   ```bash
   python lane_engine.py --train-baseline2
   ```
   Or open and execute [lane_line_segmentation.ipynb](lane_line_segmentation.ipynb).

---

## Project Structure

```text
Lane-Line-Segmentation/
├── app.py                          # Interactive Streamlit live video & metrics dashboard
├── lane_engine.py                  # Inference engine (U-Net-small, HSV+Hough, fast vectorized LBP+RF)
├── lane_line_segmentation.ipynb    # End-to-end training, calibration, and evaluation notebook
├── run_demo.ps1                    # Windows PowerShell launcher
├── requirements.txt                # Python dependencies
├── artifacts/
│   ├── best_unet_small.pt          # Trained U-Net-small weights (7.46 MB)
│   ├── dataset_split_registry.csv  # Reproducible group-safe split manifest (SHA-256: 626b332ac34eb190)
│   ├── experiment_record.json      # Full hyperparameters, environment, and test metrics
│   ├── metrics_comparison.csv      # Locked test set summary table
│   ├── subgroup_shadow_metrics.csv # Shadow/lighting subgroup metrics
│   └── *.png                       # EDA, Hough stages, calibration, and error analysis figures
└── reports/
    ├── data_card.md                # Dataset provenance, cleaning, and limitations
    ├── model_card.md               # Architecture, calibration, and intended/out-of-scope use
    └── risk_register.md            # Safety, privacy, leakage, and domain-drift mitigations
```

---

## Responsible CV Documentation

- [Data Card](reports/data_card.md)
- [Model Card](reports/model_card.md)
- [Risk Register](reports/risk_register.md)

## References

- **[1]** Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI, LNCS 9351, 234–241.
- **[2]** Pan, X., Shi, J., Luo, P., Wang, X., & Tang, X. (2018). *Spatial As Deep: Spatial CNN for Traffic Scene Understanding*. AAAI, 32(1).
- **[3]** Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns*. IEEE TPAMI, 24(7), 971–987.
