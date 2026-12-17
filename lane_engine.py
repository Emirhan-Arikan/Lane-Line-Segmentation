from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

W_TGT = 512
H_TGT = 256
PATCH_SZ = 4
GH = H_TGT // PATCH_SZ  # 64
GW = W_TGT // PATCH_SZ  # 128

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"

METHOD_LABELS: Dict[str, str] = {
    "unet": "U-Net-small (Deep Learning)",
    "hough": "Baseline 1: HSV + Hough",
    "lbp_rf": "Baseline 2: HSV + LBP + RF",
    "original": "Original Video",
}

METHOD_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "unet": (0, 230, 118),     # Emerald green
    "hough": (255, 82, 82),    # Coral red
    "lbp_rf": (255, 145, 0),   # Amber orange
    "original": (200, 200, 200),
}

BASE_FEATURE_NAMES: List[str] = (
    ["H_mean", "S_mean", "V_mean", "H_std", "S_std", "V_std", "white_idx", "yellow_idx", "tophat_mean"]
    + [f"LBP_R1_b{b}" for b in range(10)]
    + [f"LBP_R2_b{b}" for b in range(10)]
)
ALL_FEATURE_NAMES: List[str] = BASE_FEATURE_NAMES + [f"ctx_{n}" for n in BASE_FEATURE_NAMES]


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetSmall(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_ch: int = 16):
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(c4, c5, dropout=0.12)

        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_road_roi_mask(h: int = H_TGT, w: int = W_TGT) -> np.ndarray:
    """Create a perspective trapezoid road ROI mask covering the lane region."""
    roi = np.zeros((h, w), dtype=np.uint8)
    poly = np.array(
        [
            [
                (int(w * 0.00), h),
                (int(w * 0.00), int(h * 0.62)),
                (int(w * 0.30), int(h * 0.34)),
                (int(w * 0.70), int(h * 0.34)),
                (int(w * 1.00), int(h * 0.62)),
                (int(w * 1.00), h),
            ]
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(roi, poly, 1)
    return roi


ROAD_ROI = build_road_roi_mask(H_TGT, W_TGT)
ROI_PATCH_MASK = ROAD_ROI.reshape(GH, PATCH_SZ, GW, PATCH_SZ).mean(axis=(1, 3)) >= 0.5
ROI_PATCH_FLAT = ROI_PATCH_MASK.reshape(-1)


def compute_shadow_score(img_rgb: np.ndarray) -> Tuple[float, float]:
    """Compute mean road brightness (HSV-V) and cast-shadow score in the road ROI."""
    h, _ = img_rgb.shape[:2]
    road_rgb = img_rgb[int(h * 0.42) :, :]
    hsv = cv2.cvtColor(road_rgb, cv2.COLOR_RGB2HSV)
    v_ch = hsv[:, :, 2].astype(np.float32)
    road_v_mean = float(np.mean(v_ch))
    dark_ratio = float(np.mean(v_ch < 78.0))
    row_p90 = np.percentile(v_ch, 90, axis=1)
    row_p15 = np.percentile(v_ch, 15, axis=1)
    cast_shadow_span = float(np.mean(row_p90 - row_p15))
    shadow_score = 0.55 * (dark_ratio * 100.0) + 0.45 * (cast_shadow_span / 2.0)
    return shadow_score, road_v_mean


def predict_hsv_hough_single(
    img_rgb: np.ndarray,
    v_pct: float = 90.0,
    s_max: int = 60,
    hough_thresh: int = 16,
    min_line_len: int = 14,
    max_line_gap: int = 28,
    line_thickness: int = 6,
) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    road_v = hsv[:, :, 2][ROAD_ROI == 1]
    v_thr = max(145, int(np.percentile(road_v, v_pct)))

    white_mask = cv2.inRange(hsv, np.array([0, 0, v_thr]), np.array([180, s_max, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([14, 55, 95]), np.array([38, 255, 255]))

    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)
    th_thr = max(18, int(np.percentile(tophat[ROAD_ROI == 1], 93)))
    tophat_mask = (tophat >= th_thr).astype(np.uint8) * 255

    hsv_combined = cv2.bitwise_or(white_mask, yellow_mask)
    color_mask = cv2.bitwise_or(
        hsv_combined,
        cv2.bitwise_and(tophat_mask, cv2.dilate(hsv_combined, np.ones((7, 7), np.uint8))),
    )
    color_mask = cv2.bitwise_and(color_mask, ROAD_ROI * 255)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    color_clean = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, close_k)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges_raw = cv2.Canny(blur, 50, 140)
    dilated_cand = cv2.dilate(color_clean, np.ones((5, 5), np.uint8), iterations=1)
    edges_roi = cv2.bitwise_and(edges_raw, dilated_cand)

    lines = cv2.HoughLinesP(
        edges_roi,
        rho=1,
        theta=np.pi / 180.0,
        threshold=hough_thresh,
        minLineLength=min_line_len,
        maxLineGap=max_line_gap,
    )

    pred_mask = np.zeros((H_TGT, W_TGT), dtype=np.uint8)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            slope = dy / (dx + 1e-6)
            if 0.22 <= slope <= 4.5:
                cv2.line(pred_mask, (int(x1), int(y1)), (int(x2), int(y2)), color=1, thickness=line_thickness)
    return pred_mask


def _build_uniform_lbp_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.uint8)
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[v] = sum(bits) if trans <= 2 else 9
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


def _fast_uniform_lbp_r1(gray: np.ndarray) -> np.ndarray:
    """Vectorized P=8, R=1 bilinear Uniform LBP matching skimage."""
    f = np.pad(gray.astype(np.float32), 1, mode="constant", constant_values=0.0)
    h, w = gray.shape
    c = f[1 : 1 + h, 1 : 1 + w] - np.float32(1e-5)
    d = np.float32(np.sqrt(0.5))
    a = np.float32(1.0) - d
    w00, w01, w11 = a * a, a * d, d * d
    R = f[1 : 1 + h, 2 : 2 + w]
    L = f[1 : 1 + h, 0:w]
    U = f[0:h, 1 : 1 + w]
    D = f[2 : 2 + h, 1 : 1 + w]
    UR = w00 * c + w01 * (U + R) + w11 * f[0:h, 2 : 2 + w]
    UL = w00 * c + w01 * (U + L) + w11 * f[0:h, 0:w]
    DL = w00 * c + w01 * (D + L) + w11 * f[2 : 2 + h, 0:w]
    DR = w00 * c + w01 * (D + R) + w11 * f[2 : 2 + h, 2 : 2 + w]
    code = (
        (R >= c).astype(np.uint8)
        | ((UR >= c).astype(np.uint8) << 1)
        | ((U >= c).astype(np.uint8) << 2)
        | ((UL >= c).astype(np.uint8) << 3)
        | ((L >= c).astype(np.uint8) << 4)
        | ((DL >= c).astype(np.uint8) << 5)
        | ((D >= c).astype(np.uint8) << 6)
        | ((DR >= c).astype(np.uint8) << 7)
    )
    return _UNIFORM_LBP_LUT[code]


def _fast_uniform_lbp_r2(gray: np.ndarray) -> np.ndarray:
    """Vectorized P=8, R=2 bilinear Uniform LBP matching skimage."""
    f = np.pad(gray.astype(np.float32), 2, mode="constant", constant_values=0.0)
    h, w = gray.shape
    c = f[2 : 2 + h, 2 : 2 + w] - np.float32(1e-5)
    frac = np.float32(np.sqrt(2.0) - 1.0)
    a = np.float32(1.0) - frac
    w00, w01, w11 = a * a, a * frac, frac * frac
    R = f[2 : 2 + h, 4 : 4 + w]
    L = f[2 : 2 + h, 0:w]
    U = f[0:h, 2 : 2 + w]
    D = f[4 : 4 + h, 2 : 2 + w]
    UR = w00 * f[1 : 1 + h, 3 : 3 + w] + w01 * (f[0:h, 3 : 3 + w] + f[1 : 1 + h, 4 : 4 + w]) + w11 * f[0:h, 4 : 4 + w]
    UL = w00 * f[1 : 1 + h, 1 : 1 + w] + w01 * (f[0:h, 1 : 1 + w] + f[1 : 1 + h, 0:w]) + w11 * f[0:h, 0:w]
    DL = w00 * f[3 : 3 + h, 1 : 1 + w] + w01 * (f[4 : 4 + h, 1 : 1 + w] + f[3 : 3 + h, 0:w]) + w11 * f[4 : 4 + h, 0:w]
    DR = w00 * f[3 : 3 + h, 3 : 3 + w] + w01 * (f[4 : 4 + h, 3 : 3 + w] + f[3 : 3 + h, 4 : 4 + w]) + w11 * f[4 : 4 + h, 4 : 4 + w]
    code = (
        (R >= c).astype(np.uint8)
        | ((UR >= c).astype(np.uint8) << 1)
        | ((U >= c).astype(np.uint8) << 2)
        | ((UL >= c).astype(np.uint8) << 3)
        | ((L >= c).astype(np.uint8) << 4)
        | ((DL >= c).astype(np.uint8) << 5)
        | ((D >= c).astype(np.uint8) << 6)
        | ((DR >= c).astype(np.uint8) << 7)
    )
    return _UNIFORM_LBP_LUT[code]


def _extract_hsv_lbp_slice(img_rgb_slice: np.ndarray, gh_slice: int) -> np.ndarray:
    """Compute 58-channel HSV + multi-scale Uniform LBP features on an image slice."""
    hsv = cv2.cvtColor(img_rgb_slice, cv2.COLOR_RGB2HSV).astype(np.float32)
    h_n = hsv[:, :, 0] / 180.0
    s_n = hsv[:, :, 1] / 255.0
    v_n = hsv[:, :, 2] / 255.0

    gray = cv2.cvtColor(img_rgb_slice, cv2.COLOR_RGB2GRAY)
    th_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, th_k).astype(np.float32) / 255.0

    white_idx = v_n * (1.0 - s_n)
    yellow_idx = ((hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38)).astype(np.float32) * s_n * v_n

    def block_mean(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(gh_slice, PATCH_SZ, GW, PATCH_SZ).mean(axis=(1, 3))

    def block_std(arr: np.ndarray) -> np.ndarray:
        return arr.reshape(gh_slice, PATCH_SZ, GW, PATCH_SZ).std(axis=(1, 3))

    hsv_feats = np.stack(
        [
            block_mean(h_n),
            block_mean(s_n),
            block_mean(v_n),
            block_std(h_n),
            block_std(s_n),
            block_std(v_n),
            block_mean(white_idx),
            block_mean(yellow_idx),
            block_mean(tophat),
        ],
        axis=-1,
    )

    lbp_r1 = _fast_uniform_lbp_r1(gray).reshape(gh_slice, PATCH_SZ, GW, PATCH_SZ)
    lbp_r2 = _fast_uniform_lbp_r2(gray).reshape(gh_slice, PATCH_SZ, GW, PATCH_SZ)

    inv_patch = np.float32(1.0 / (PATCH_SZ * PATCH_SZ))
    hist_r1 = np.stack([(lbp_r1 == b).sum(axis=(1, 3)) for b in range(10)], axis=-1).astype(np.float32) * inv_patch
    hist_r2 = np.stack([(lbp_r2 == b).sum(axis=(1, 3)) for b in range(10)], axis=-1).astype(np.float32) * inv_patch

    base_grid = np.concatenate([hsv_feats, hist_r1, hist_r2], axis=-1).astype(np.float32)
    ctx_grid = cv2.GaussianBlur(base_grid, (3, 3), 0).astype(np.float32)
    return np.concatenate([base_grid, ctx_grid], axis=-1)


def extract_hsv_lbp_patch_grid(img_rgb: np.ndarray) -> np.ndarray:
    """Extract vectorized 4x4 patch HSV + multi-scale Uniform LBP feature grid (64, 128, 58)."""
    return _extract_hsv_lbp_slice(img_rgb, GH)


def extract_hsv_lbp_roi_features(img_rgb: np.ndarray) -> np.ndarray:
    """Compute HSV+LBP features only on road ROI rows (y >= 76) and return ROI patch matrix."""
    y0 = 76  # ROAD_ROI starts at y >= 87; leaves margin for R=2 and 3x3 context blur
    pr0 = y0 // PATCH_SZ
    gh_sub = GH - pr0
    sub_feats = _extract_hsv_lbp_slice(img_rgb[y0:, :], gh_sub)
    full_grid = np.zeros((GH, GW, len(ALL_FEATURE_NAMES)), dtype=np.float32)
    full_grid[pr0:, :, :] = sub_feats
    return full_grid.reshape(-1, len(ALL_FEATURE_NAMES))[ROI_PATCH_FLAT]


def load_experiment_record(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    rec_path = artifacts_dir / "experiment_record.json"
    if rec_path.exists():
        return json.loads(rec_path.read_text(encoding="utf-8"))
    return {}


class LaneInferenceEngine:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        self.exp_record = load_experiment_record(self.artifacts_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = torch.cuda.is_available()

        default_hough = {
            "v_pct": 90.0,
            "s_max": 60,
            "hough_thresh": 16,
            "min_line_len": 14,
            "max_line_gap": 28,
            "line_thickness": 6,
        }
        self.hough_params = (
            self.exp_record.get("models", {})
            .get("baseline_1_hsv_hough", {})
            .get("params", default_hough)
        )
        self.default_unet_thr = float(
            self.exp_record.get("models", {})
            .get("advanced_unet_small", {})
            .get("selected_threshold", 0.70)
        )
        self.default_lbp_thr = float(
            self.exp_record.get("models", {})
            .get("baseline_2_hsv_lbp_ml", {})
            .get("threshold", 0.70)
        )

        # Load U-Net-small and warm up CUDA kernels
        self.unet_model: Optional[UNetSmall] = None
        ckpt_path = self.artifacts_dir / "best_unet_small.pt"
        if ckpt_path.exists():
            model = UNetSmall(in_channels=3, out_channels=1, base_ch=16).to(self.device)
            state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                dummy = torch.zeros(1, 3, H_TGT, W_TGT, device=self.device)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    _ = model(dummy)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            self.unet_model = model

        # Load Baseline 2 Random Forest if available
        self.rf_model = None
        rf_path = self.artifacts_dir / "baseline2_rf.joblib"
        if rf_path.exists():
            bundle = joblib.load(rf_path)
            rf_clf = bundle["model"] if isinstance(bundle, dict) else bundle
            if hasattr(rf_clf, "n_jobs"):
                rf_clf.n_jobs = min(8, os.cpu_count() or 4)
            self.rf_model = rf_clf

    @property
    def has_unet(self) -> bool:
        return self.unet_model is not None

    @property
    def has_baseline2(self) -> bool:
        return self.rf_model is not None

    def available_methods(self) -> List[str]:
        keys = ["unet", "hough"]
        if self.has_baseline2:
            keys.append("lbp_rf")
        keys.append("original")
        return keys

    def _prepare_roi_input(self, frame_bgr: np.ndarray, hood_crop_pct: int = 0) -> Tuple[np.ndarray, int, int]:
        """Crop optional bottom hood percentage and resize to 512x256 RGB."""
        orig_h, _ = frame_bgr.shape[:2]
        crop_pct = max(0, min(25, int(hood_crop_pct)))
        eff_h = int(round(orig_h * (100 - crop_pct) / 100.0))
        eff_h = max(32, eff_h)
        cropped = frame_bgr[:eff_h, :]
        small_bgr = cv2.resize(cropped, (W_TGT, H_TGT), interpolation=cv2.INTER_LINEAR)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        return small_rgb, orig_h, eff_h

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        method_key: str,
        threshold: float = 0.70,
        prev_prob: Optional[np.ndarray] = None,
        ema_alpha: float = 0.0,
        hood_crop_pct: int = 0,
    ) -> dict:
        small_rgb, orig_h, eff_h = self._prepare_roi_input(frame_bgr, hood_crop_pct=hood_crop_pct)
        shadow_score, road_v = compute_shadow_score(small_rgb)

        if method_key == "original":
            return {
                "mask": np.zeros((H_TGT, W_TGT), dtype=np.uint8),
                "prob": None,
                "latency_ms": 0.0,
                "lane_pct": 0.0,
                "shadow_score": shadow_score,
                "road_v_mean": road_v,
                "eff_h": eff_h,
                "orig_h": orig_h,
            }

        t0 = time.perf_counter()
        prob_map: Optional[np.ndarray] = None

        if method_key == "unet":
            if self.unet_model is None:
                raise RuntimeError("best_unet_small.pt not found!")
            x = torch.from_numpy(small_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            x = x.to(self.device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.unet_model(x)
                prob_map = torch.sigmoid(logits.float()).squeeze(0).squeeze(0).cpu().numpy()
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        elif method_key == "hough":
            mask_small = predict_hsv_hough_single(small_rgb, **self.hough_params)
            prob_map = mask_small.astype(np.float32)

        elif method_key == "lbp_rf":
            if self.rf_model is None:
                raise RuntimeError("baseline2_rf.joblib not found! Run --train-baseline2 first.")
            roi_feats = extract_hsv_lbp_roi_features(small_rgb)
            p_roi = self.rf_model.predict_proba(roi_feats)[:, 1].astype(np.float32)
            canvas = np.zeros(GH * GW, dtype=np.float32)
            canvas[ROI_PATCH_FLAT] = p_roi
            prob_map = cv2.resize(canvas.reshape(GH, GW), (W_TGT, H_TGT), interpolation=cv2.INTER_LINEAR)

        else:
            raise ValueError(f"Unknown method: {method_key}")

        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Temporal EMA smoothing to reduce frame-to-frame flicker
        if ema_alpha > 0.0 and prev_prob is not None and prev_prob.shape == prob_map.shape:
            prob_map = (1.0 - ema_alpha) * prob_map + ema_alpha * prev_prob

        if method_key == "hough" and ema_alpha == 0.0:
            mask_small = (prob_map >= 0.5).astype(np.uint8)
        else:
            mask_small = (prob_map >= threshold).astype(np.uint8)

        lane_pct = float(mask_small.mean() * 100.0)
        return {
            "mask": mask_small,
            "prob": prob_map,
            "latency_ms": latency_ms,
            "lane_pct": lane_pct,
            "shadow_score": shadow_score,
            "road_v_mean": road_v,
            "eff_h": eff_h,
            "orig_h": orig_h,
        }

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        result: dict,
        method_key: str,
        view_style: str = "overlay",
        overlay_alpha: float = 0.60,
        show_hud: bool = True,
        out_size: Tuple[int, int] = (640, 360),
    ) -> np.ndarray:
        out_w, out_h = out_size
        vis_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

        if method_key != "original":
            eff_out_h = max(1, int(round(out_h * (result["eff_h"] / max(1, result["orig_h"])))))
            mask_small = result["mask"]
            prob_small = result["prob"]

            if view_style == "mask":
                vis_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                mask_eff = cv2.resize(mask_small, (out_w, eff_out_h), interpolation=cv2.INTER_NEAREST)
                color = np.array(METHOD_COLORS_RGB.get(method_key, (0, 230, 118)), dtype=np.uint8)
                vis_rgb[:eff_out_h][mask_eff == 1] = color

            elif view_style == "heatmap" and prob_small is not None:
                prob_eff = cv2.resize(prob_small, (out_w, eff_out_h), interpolation=cv2.INTER_LINEAR)
                heat_u8 = np.clip(prob_eff * 255.0, 0, 255).astype(np.uint8)
                heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_MAGMA)
                heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
                roi_slice = vis_rgb[:eff_out_h].astype(np.float32)
                blended = (1.0 - overlay_alpha) * roi_slice + overlay_alpha * heat_rgb.astype(np.float32)
                vis_rgb[:eff_out_h] = np.clip(blended, 0, 255).astype(np.uint8)

            else:
                mask_eff = cv2.resize(mask_small, (out_w, eff_out_h), interpolation=cv2.INTER_NEAREST)
                color = np.array(METHOD_COLORS_RGB.get(method_key, (0, 230, 118)), dtype=np.float32)
                active = mask_eff == 1
                if np.any(active):
                    roi_slice = vis_rgb[:eff_out_h].astype(np.float32)
                    roi_slice[active] = (1.0 - overlay_alpha) * roi_slice[active] + overlay_alpha * color
                    vis_rgb[:eff_out_h] = np.clip(roi_slice, 0, 255).astype(np.uint8)

        if show_hud:
            hud_h = 34
            sub = vis_rgb[:hud_h, :].astype(np.float32)
            vis_rgb[:hud_h, :] = (0.35 * sub).astype(np.uint8)

            hud_names = {
                "unet": "U-Net-small (1.94M)",
                "hough": "Baseline 1: HSV+Hough",
                "lbp_rf": "Baseline 2: HSV+LBP+RF",
                "original": "Original Video",
            }
            label_ascii = hud_names.get(method_key, method_key)
            lat = result["latency_ms"]
            fps_val = (1000.0 / lat) if lat > 0.01 else 0.0
            if method_key == "original":
                txt = f"{label_ascii} | Shadow:{result['shadow_score']:.1f}"
            else:
                txt = f"{label_ascii} | {lat:.1f}ms ({fps_val:.0f} FPS) | Lane:{result['lane_pct']:.2f}%"

            dot_color = METHOD_COLORS_RGB.get(method_key, (0, 230, 118))
            cv2.circle(vis_rgb, (14, 17), 5, dot_color, -1)
            cv2.putText(
                vis_rgb,
                txt,
                (26, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )

        return vis_rgb


def _draw_lane_mask(lanes, h_samples, orig_h: int, orig_w: int, thickness: int = 16) -> np.ndarray:
    mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    for lane in lanes:
        pts = np.array(
            [[int(x), int(y)] for x, y in zip(lane, h_samples) if 0 <= x < orig_w and 0 <= y < orig_h],
            dtype=np.int32,
        )
        if len(pts) >= 2:
            cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=thickness)
    return mask


def train_and_export_baseline2(
    artifacts_dir: Path = ARTIFACTS_DIR,
    seed: int = 42,
    target_pos_patches: int = 100_000,
    target_neg_patches: int = 140_000,
) -> Path:
    """
    Train Baseline 2 (HSV + LBP + Random Forest) strictly on the 'train' split
    from dataset_split_registry.csv and export it to artifacts/baseline2_rf.joblib.
    """
    reg_path = artifacts_dir / "dataset_split_registry.csv"
    if not reg_path.exists():
        raise FileNotFoundError(f"Split registry not found: {reg_path}")

    reg_df = pd.read_csv(reg_path)
    train_df = reg_df[reg_df["split"] == "train"].reset_index(drop=True)
    needed_keys = set(train_df["raw_file"].tolist())

    tusimple_root = BASE_DIR / "tusimple_labeled_compact"
    if not tusimple_root.exists():
        raise FileNotFoundError(f"TuSimple directory not found: {tusimple_root}")

    json_sources = []
    for jf in sorted((tusimple_root / "train_set").glob("label_data_*.json")):
        json_sources.append(("train_set", tusimple_root / "train_set", jf))
    test_json = tusimple_root / "test_set" / "test_label.json"
    if test_json.exists():
        json_sources.append(("test_set", tusimple_root / "test_set", test_json))

    records: List[dict] = []
    for src_split, base_dir, jf in json_sources:
        with open(jf, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                key = f"{src_split}/{item['raw_file']}"
                if key in needed_keys:
                    img_path = base_dir / item["raw_file"]
                    if img_path.exists():
                        records.append(
                            {
                                "raw_file": key,
                                "img_path": str(img_path),
                                "lanes": item["lanes"],
                                "h_samples": item["h_samples"],
                            }
                        )

    print(f"Train records loaded for Baseline 2: {len(records)} / {len(train_df)}")
    max_pos_per_img = max(20, target_pos_patches // len(records))
    max_neg_per_img = max(28, target_neg_patches // len(records))

    def _extract_one(idx_rec):
        idx, rec = idx_rec
        img_bgr = cv2.imread(rec["img_path"])
        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (W_TGT, H_TGT), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        mask_orig = _draw_lane_mask(rec["lanes"], rec["h_samples"], orig_h, orig_w, thickness=16)
        mask_res = cv2.resize(mask_orig, (W_TGT, H_TGT), interpolation=cv2.INTER_NEAREST)

        fgrid = extract_hsv_lbp_patch_grid(img_rgb).reshape(-1, len(ALL_FEATURE_NAMES))
        ygrid = (mask_res.reshape(GH, PATCH_SZ, GW, PATCH_SZ).mean(axis=(1, 3)) >= 0.25).astype(np.uint8).reshape(-1)

        pos_i = np.where((ygrid == 1) & ROI_PATCH_FLAT)[0]
        neg_i = np.where((ygrid == 0) & ROI_PATCH_FLAT)[0]
        rng_i = np.random.default_rng(seed + idx)
        if len(pos_i) > max_pos_per_img:
            pos_i = rng_i.choice(pos_i, size=max_pos_per_img, replace=False)
        if len(neg_i) > max_neg_per_img:
            neg_i = rng_i.choice(neg_i, size=max_neg_per_img, replace=False)
        return fgrid[pos_i], fgrid[neg_i]

    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        pairs = list(ex.map(_extract_one, enumerate(records)))

    X_pos = np.vstack([p[0] for p in pairs])
    X_neg = np.vstack([p[1] for p in pairs])
    X_train = np.vstack([X_pos, X_neg])
    y_train = np.concatenate([np.ones(len(X_pos), dtype=np.uint8), np.zeros(len(X_neg), dtype=np.uint8)])

    perm = np.random.default_rng(seed).permutation(len(y_train))
    X_train, y_train = X_train[perm], y_train[perm]
    print(f"Patch features ready: {X_train.shape} ({time.time() - t0:.1f}s)")

    t1 = time.time()
    rf_clf = RandomForestClassifier(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf_clf.fit(X_train, y_train)
    print(f"Random Forest training completed ({time.time() - t1:.1f}s)")

    out_path = artifacts_dir / "baseline2_rf.joblib"
    joblib.dump({"model": rf_clf, "threshold": 0.70, "features": ALL_FEATURE_NAMES}, out_path, compress=3)
    print(f"Saved: {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lane Line Segmentation Inference & Baseline 2 Export")
    parser.add_argument("--train-baseline2", action="store_true", help="Train and export baseline2_rf.joblib")
    args = parser.parse_args()
    if args.train_baseline2:
        train_and_export_baseline2()
