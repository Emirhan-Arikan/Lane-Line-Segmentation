# Model Card — Lightweight U-Net-Small Lane Segmentation

- **Model:** `UNetSmall` (PyTorch, `1,942,577` trainable parameters, `[16, 32, 64, 128, 256]` channels, `7.46 MB` checkpoint).
- **Intended Use:** Binary pixel-level lane segmentation (`0: background`, `1: lane`) on daytime highway dashcam frames for ADAS prototyping and benchmarking.
- **Out-of-Scope Use:** Direct autonomous steering control without safety certification; standalone decision-making in night, snow, or heavy rain conditions.
- **Loss & Optimization:** `BCEDiceLoss(pos_weight=4.0, bce_weight=0.5)`, `AdamW` (`lr=1.5e-3`, `weight_decay=1e-4`), `CosineAnnealingLR` (`25` epochs with CUDA AMP), and `RandomShadow` + brightness/flip augmentation.
- **Decision Threshold & Calibration:** Validation-optimized `threshold = 0.70`, Validation `Brier Score = 0.0163`, `ECE = 0.0136`. Driver-warning / fail-safe handover is recommended for low-confidence predictions.
- **Locked Test Set Results (`n = 834`):**
  - **Baseline 1 (HSV + Canny + HoughLinesP):** IoU=`0.2541`, Dice=`0.4053`, Macro-F1=`0.6893`, Recall=`0.4170`, Precision=`0.3942` (`5.8 ms/frame`)
  - **Baseline 2 (HSV + LBP + Random Forest):** IoU=`0.2845`, Dice=`0.4430`, Macro-F1=`0.7078`, Recall=`0.4968`, Precision=`0.3997` (`22.2 ms/frame`)
  - **U-Net-small (BCEDice):** IoU=`0.6476`, Dice=`0.7861`, Macro-F1=`0.8882`, Recall=`0.8177`, Precision=`0.7569` (`6.7 ms/frame` on GPU)
- **Production Monitoring Plan:** Monitor input brightness (`HSV-V`), Laplacian sharpness variance, predicted lane pixel ratio, and probability calibration drift.
