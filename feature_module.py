#feature module
"""Transmission feature extraction and virtual blood spectrometer utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


EPS = 1e-6
SPECTRAL_AXIS = np.array([0.0, 1.0, 2.0], dtype=np.float32)  # B, G, R channel order.
SPECTRAL_AXIS_CENTERED = SPECTRAL_AXIS - float(SPECTRAL_AXIS.mean())
SPECTRAL_AXIS_DEN = float(np.sum(SPECTRAL_AXIS_CENTERED**2)) + EPS


@dataclass
class TransmissionFrameSample:
    timestamp: float
    corrected_r: float
    corrected_g: float
    corrected_b: float
    normalized_r: float
    rg_ratio: float
    lab_a: float
    hsv_s: float
    motion: float


def extract_roi(frame: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]


def ambient_correct(roi_bgr: np.ndarray, ambient_bgr: np.ndarray) -> np.ndarray:
    corrected = roi_bgr.astype(np.float32) - ambient_bgr.reshape(1, 1, 3).astype(np.float32)
    return np.clip(corrected, 0.0, 255.0)


def compute_motion(roi_bgr: np.ndarray, prev_roi_bgr: Optional[np.ndarray]) -> float:
    if prev_roi_bgr is None:
        return 0.0
    diff = cv2.absdiff(roi_bgr, prev_roi_bgr)
    return float(diff.mean())


def compute_transmission_sample(
    roi_bgr: np.ndarray,
    ambient_bgr: np.ndarray,
    timestamp: float,
    prev_roi_bgr: Optional[np.ndarray] = None,
) -> TransmissionFrameSample:
    """Compute raw frame-level measurements before absorbance decomposition."""
    corrected = ambient_correct(roi_bgr, ambient_bgr)

    mean_bgr = corrected.reshape(-1, 3).mean(axis=0)
    b = float(mean_bgr[0])
    g = float(mean_bgr[1])
    r = float(mean_bgr[2])

    rgb_sum = r + g + b + EPS
    normalized_r = float(r / rgb_sum)
    rg_ratio = float(r / (g + EPS))

    corrected_u8 = corrected.astype(np.uint8)
    lab = cv2.cvtColor(corrected_u8, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(corrected_u8, cv2.COLOR_BGR2HSV)
    lab_a = float(lab[:, :, 1].mean())
    hsv_s = float(hsv[:, :, 1].mean())

    motion = compute_motion(roi_bgr, prev_roi_bgr)
    return TransmissionFrameSample(
        timestamp=timestamp,
        corrected_r=r,
        corrected_g=g,
        corrected_b=b,
        normalized_r=normalized_r,
        rg_ratio=rg_ratio,
        lab_a=lab_a,
        hsv_s=hsv_s,
        motion=motion,
    )


def samples_to_matrix(samples: Sequence[TransmissionFrameSample]) -> Dict[str, np.ndarray]:
    if not samples:
        raise ValueError("No transmission samples available.")
    return {
        "timestamp": np.array([f.timestamp for f in samples], dtype=np.float64),
        "corrected_r": np.array([f.corrected_r for f in samples], dtype=np.float32),
        "corrected_g": np.array([f.corrected_g for f in samples], dtype=np.float32),
        "corrected_b": np.array([f.corrected_b for f in samples], dtype=np.float32),
        "normalized_r": np.array([f.normalized_r for f in samples], dtype=np.float32),
        "rg_ratio": np.array([f.rg_ratio for f in samples], dtype=np.float32),
        "lab_a": np.array([f.lab_a for f in samples], dtype=np.float32),
        "hsv_s": np.array([f.hsv_s for f in samples], dtype=np.float32),
        "motion": np.array([f.motion for f in samples], dtype=np.float32),
    }


def select_stable_frames(matrix: Dict[str, np.ndarray]) -> np.ndarray:
    motion = matrix["motion"]
    red = matrix["corrected_r"]
    if len(motion) < 5:
        return np.ones_like(motion, dtype=bool)

    motion_thresh = np.percentile(motion, 70)
    red_q1, red_q3 = np.percentile(red, [25, 75])
    stable = (motion <= motion_thresh) & (red >= red_q1) & (red <= red_q3)
    if stable.sum() < max(5, len(stable) // 8):
        stable = motion <= np.percentile(motion, 85)
    return stable


def compute_reference_rgb(
    matrix: Dict[str, np.ndarray],
    stable_mask: np.ndarray,
    reference_frame_count: int = 20,
) -> np.ndarray:
    """Use earliest stable transmission frames as Beer-Lambert reference."""
    timestamps = matrix["timestamp"]
    idx = np.flatnonzero(stable_mask)
    if idx.size == 0:
        idx = np.arange(min(reference_frame_count, len(timestamps)))
    else:
        idx = idx[np.argsort(timestamps[idx])]
        idx = idx[: max(3, reference_frame_count)]

    ref_r = float(np.mean(matrix["corrected_r"][idx]))
    ref_g = float(np.mean(matrix["corrected_g"][idx]))
    ref_b = float(np.mean(matrix["corrected_b"][idx]))
    return np.array([ref_r, ref_g, ref_b], dtype=np.float32)


def absorbance_from_rgb(
    corrected_rgb: np.ndarray,
    i0_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    eps: float = EPS,
) -> np.ndarray:
    """Beer-Lambert-inspired pseudo-absorbance in broadband RGB channels."""
    corrected_rgb = np.asarray(corrected_rgb, dtype=np.float32)
    i0_rgb = np.asarray(i0_rgb, dtype=np.float32)
    reference_rgb = np.asarray(reference_rgb, dtype=np.float32)

    transmitted = (corrected_rgb + eps) / (i0_rgb.reshape(1, 3) + eps)
    reference_transmitted = (reference_rgb.reshape(1, 3) + eps) / (i0_rgb.reshape(1, 3) + eps)
    ratio = (transmitted + eps) / (reference_transmitted + eps)
    return -np.log(np.clip(ratio, eps, None))


def decompose_virtual_spectrometer(abs_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    abs_r = abs_rgb[:, 0]
    abs_g = abs_rgb[:, 1]
    abs_b = abs_rgb[:, 2]

    hb_index_1 = abs_g - abs_r
    hb_index_2 = abs_g - abs_b
    hb_ratio = abs_r / (abs_g + EPS)

    # Model broadband pigmentation trend as a line across B/G/R absorbance.
    y_bgr = np.column_stack([abs_b, abs_g, abs_r])
    slopes = np.sum(y_bgr * SPECTRAL_AXIS_CENTERED.reshape(1, 3), axis=1) / SPECTRAL_AXIS_DEN
    intercepts = np.mean(y_bgr, axis=1) - slopes * float(SPECTRAL_AXIS.mean())
    melanin_fit = slopes.reshape(-1, 1) * SPECTRAL_AXIS.reshape(1, 3) + intercepts.reshape(-1, 1)
    residual = y_bgr - melanin_fit
    spectral_peak_index = np.linalg.norm(residual, axis=1)

    absorbance_variance = np.var(abs_rgb, axis=1)
    return {
        "abs_r": abs_r,
        "abs_g": abs_g,
        "abs_b": abs_b,
        "hb_index_1": hb_index_1,
        "hb_index_2": hb_index_2,
        "hb_ratio": hb_ratio,
        "melanin_slope_index": slopes,
        "spectral_peak_index": spectral_peak_index,
        "absorbance_variance": absorbance_variance,
        "melanin_fit_bgr": melanin_fit,
        "spectral_residual_bgr": residual,
    }


def build_spectral_matrix(
    samples: Sequence[TransmissionFrameSample],
    white_i0_bgr: np.ndarray,
    reference_frame_count: int = 20,
) -> Dict[str, np.ndarray]:
    """Create full matrix with absorbance and virtual spectrometer indices."""
    matrix = samples_to_matrix(samples)
    stable_mask = select_stable_frames(matrix)
    reference_rgb = compute_reference_rgb(matrix, stable_mask, reference_frame_count=reference_frame_count)

    corrected_rgb = np.column_stack([matrix["corrected_r"], matrix["corrected_g"], matrix["corrected_b"]])
    i0_rgb = np.asarray(white_i0_bgr[[2, 1, 0]], dtype=np.float32)  # convert BGR -> RGB
    abs_rgb = absorbance_from_rgb(corrected_rgb, i0_rgb=i0_rgb, reference_rgb=reference_rgb)
    spec = decompose_virtual_spectrometer(abs_rgb)

    matrix["stable_mask"] = stable_mask
    matrix["reference_rgb"] = reference_rgb
    matrix["i0_rgb"] = i0_rgb
    matrix.update(spec)
    return matrix


def absorbance_signal_from_samples(
    samples: Sequence[TransmissionFrameSample],
    white_i0_bgr: np.ndarray,
    reference_rgb: np.ndarray,
) -> Dict[str, np.ndarray]:
    matrix = samples_to_matrix(samples)
    corrected_rgb = np.column_stack([matrix["corrected_r"], matrix["corrected_g"], matrix["corrected_b"]])
    i0_rgb = np.asarray(white_i0_bgr[[2, 1, 0]], dtype=np.float32)
    abs_rgb = absorbance_from_rgb(corrected_rgb, i0_rgb=i0_rgb, reference_rgb=reference_rgb)
    return {
        "times": matrix["timestamp"],
        "abs_r": abs_rgb[:, 0],
        "abs_g": abs_rgb[:, 1],
        "abs_b": abs_rgb[:, 2],
    }


def aggregate_features(matrix: Dict[str, np.ndarray]) -> Dict[str, float]:
    stable = matrix.get("stable_mask")
    if stable is None:
        stable = select_stable_frames(matrix)
    stable = stable.astype(bool)

    out: Dict[str, float] = {
        "spectral_peak_index_mean": float(np.mean(matrix["spectral_peak_index"][stable])),
        "spectral_peak_index_std": float(np.std(matrix["spectral_peak_index"][stable])),
        "melanin_slope_index_mean": float(np.mean(matrix["melanin_slope_index"][stable])),
        "melanin_slope_index_std": float(np.std(matrix["melanin_slope_index"][stable])),
        "hb_ratio_mean": float(np.mean(matrix["hb_ratio"][stable])),
        "hb_index_1_mean": float(np.mean(matrix["hb_index_1"][stable])),
        "hb_index_2_mean": float(np.mean(matrix["hb_index_2"][stable])),
        "normalized_r_mean": float(np.mean(matrix["normalized_r"][stable])),
        "rg_ratio_mean": float(np.mean(matrix["rg_ratio"][stable])),
        "lab_a_mean": float(np.mean(matrix["lab_a"][stable])),
        "hsv_s_mean": float(np.mean(matrix["hsv_s"][stable])),
        "absorbance_variance_mean": float(np.mean(matrix["absorbance_variance"][stable])),
        "abs_r_mean": float(np.mean(matrix["abs_r"][stable])),
        "abs_g_mean": float(np.mean(matrix["abs_g"][stable])),
        "abs_b_mean": float(np.mean(matrix["abs_b"][stable])),
        "stable_frame_fraction": float(np.mean(stable)),
        "motion_mean": float(np.mean(matrix["motion"])),
    }
    return out


def compute_confidence(matrix: Dict[str, np.ndarray]) -> Dict[str, float]:
    stable = matrix.get("stable_mask")
    if stable is None:
        stable = select_stable_frames(matrix)
    stable = stable.astype(bool)

    signal_var = float(np.var(matrix["abs_r"][stable]))
    signal_score = float(np.exp(-signal_var / 0.05))

    motion_score = float(1.0 - np.clip(matrix["motion"].mean() / 12.0, 0.0, 1.0))

    keys = ("spectral_peak_index", "hb_ratio", "normalized_r")
    cvs: List[float] = []
    for key in keys:
        vals = matrix[key][stable]
        denom = float(np.abs(vals.mean()) + EPS)
        cvs.append(float(vals.std() / denom))
    feature_stability = float(np.mean(cvs))
    stability_score = float(1.0 - np.clip(feature_stability / 0.2, 0.0, 1.0))

    overall = 0.4 * signal_score + 0.3 * motion_score + 0.3 * stability_score
    return {
        "signal_score": signal_score,
        "motion_score": motion_score,
        "stability_score": stability_score,
        "overall_confidence": float(np.clip(overall, 0.0, 1.0)),
    }