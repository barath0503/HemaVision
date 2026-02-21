#ambient 
"""Ambient baseline capture and fingertip ROI detection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from camera_module import CameraController

EPS = 1e-6


@dataclass
class AmbientResult:
    baseline_bgr: np.ndarray
    roi: Tuple[int, int, int, int]
    frame_count: int


@dataclass
class WhiteReferenceResult:
    i0_bgr: np.ndarray
    roi: Tuple[int, int, int, int]
    frame_count: int


def central_square_roi(frame_shape: Tuple[int, int, int], roi_scale: float = 0.35) -> Tuple[int, int, int, int]:
    """Return (x, y, w, h) for a centered square ROI."""
    h, w = frame_shape[:2]
    side = int(min(h, w) * roi_scale)
    x = (w - side) // 2
    y = (h - side) // 2
    return x, y, side, side


def _clamp_square_roi(cx: float, cy: float, side: int, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    side = int(np.clip(side, 24, min(frame_w, frame_h)))
    x = int(round(cx - side / 2.0))
    y = int(round(cy - side / 2.0))
    x = int(np.clip(x, 0, frame_w - side))
    y = int(np.clip(y, 0, frame_h - side))
    return x, y, side, side


def smooth_roi(
    new_roi: Tuple[int, int, int, int],
    prev_roi: Optional[Tuple[int, int, int, int]],
    alpha: float = 0.65,
) -> Tuple[int, int, int, int]:
    """EMA smoothing to reduce ROI jitter from noisy segmentation."""
    if prev_roi is None:
        return new_roi
    x = int(alpha * prev_roi[0] + (1.0 - alpha) * new_roi[0])
    y = int(alpha * prev_roi[1] + (1.0 - alpha) * new_roi[1])
    side = int(alpha * prev_roi[2] + (1.0 - alpha) * new_roi[2])
    return x, y, side, side


def detect_fingertip_roi(
    frame: np.ndarray,
    prev_roi: Optional[Tuple[int, int, int, int]] = None,
    roi_scale: float = 0.35,
    fixed_side: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Detect fingertip ROI and fall back to prior ROI when uncertain."""
    roi, _ = detect_fingertip_roi_with_status(
        frame=frame,
        prev_roi=prev_roi,
        roi_scale=roi_scale,
        fixed_side=fixed_side,
    )
    return roi


def detect_fingertip_roi_with_status(
    frame: np.ndarray,
    prev_roi: Optional[Tuple[int, int, int, int]] = None,
    roi_scale: float = 0.35,
    fixed_side: Optional[int] = None,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Detect fingertip ROI and return (roi, found_flag)."""
    frame_h, frame_w = frame.shape[:2]
    fallback = prev_roi if prev_roi is not None else central_square_roi(frame.shape, roi_scale=roi_scale)

    blurred = cv2.GaussianBlur(frame, (5, 5), 0)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Combined skin masks increase robustness under varying illumination.
    mask_ycrcb = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    mask_hsv = cv2.inRange(hsv, (0, 25, 50), (25, 220, 255))
    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback, False

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 0.01 * frame_h * frame_w:
        return fallback, False

    moments = cv2.moments(cnt)
    if abs(moments["m00"]) < EPS:
        return fallback, False
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])

    points = cnt[:, 0, :].astype(np.float32)
    center = np.array([cx, cy], dtype=np.float32)
    dists = np.linalg.norm(points - center, axis=1)
    tip = points[int(np.argmax(dists))]

    # Move center slightly inward to capture perfused tissue, not edge/background.
    roi_center = 0.72 * tip + 0.28 * center

    if fixed_side is None:
        _, _, bw, bh = cv2.boundingRect(cnt)
        auto_side = int(0.6 * min(bw, bh))
        side = int(np.clip(auto_side, 40, int(0.45 * min(frame_h, frame_w))))
    else:
        side = int(fixed_side)

    return _clamp_square_roi(float(roi_center[0]), float(roi_center[1]), side, frame_w, frame_h), True


def capture_ambient_baseline(
    camera: CameraController,
    duration_sec: float = 2.0,
    roi_scale: float = 0.35,
    window_name: str = "Hemoglobin Prototype",
) -> AmbientResult:
    """Capture ambient baseline with illumination off.

    Biomedical rationale: removing ambient RGB bias isolates transmission changes
    driven by tissue optical absorption.
    """

    first_frame = camera.read()
    roi, _ = detect_fingertip_roi_with_status(first_frame, prev_roi=None, roi_scale=roi_scale)
    roi_side = roi[2]

    collected_time = 0.0
    prev_tick = time.perf_counter()
    sum_bgr = np.zeros(3, dtype=np.float64)
    frame_count = 0

    while collected_time < duration_sec:
        frame = camera.read()
        now = time.perf_counter()
        dt = now - prev_tick
        prev_tick = now

        detected, finger_found = detect_fingertip_roi_with_status(
            frame,
            prev_roi=roi,
            roi_scale=roi_scale,
            fixed_side=roi_side,
        )
        roi = smooth_roi(detected, roi)
        x, y, w, h = roi

        if finger_found:
            roi_frame = frame[y : y + h, x : x + w]
            sum_bgr += roi_frame.reshape(-1, 3).mean(axis=0)
            frame_count += 1
            collected_time += dt

        overlay = frame.copy()
        box_color = (255, 255, 0) if finger_found else (0, 80, 255)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            overlay,
            f"Ambient capture: {collected_time:0.1f}/{duration_sec:.1f}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        if not finger_found:
            cv2.putText(
                overlay,
                "Finger not detected: place fingertip in ROI",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 80, 255),
                2,
            )
        cv2.imshow(window_name, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    if frame_count == 0:
        raise RuntimeError("Ambient capture failed: no frames collected.")

    baseline_bgr = (sum_bgr / frame_count).astype(np.float32)
    return AmbientResult(baseline_bgr=baseline_bgr, roi=roi, frame_count=frame_count)


def capture_white_reference(
    camera: CameraController,
    ambient_bgr: np.ndarray,
    roi: Tuple[int, int, int, int],
    duration_sec: float = 2.0,
    window_name: str = "Hemoglobin Prototype",
) -> WhiteReferenceResult:
    """Capture incident-light reference on white target under active illumination.

    Biomedical rationale:
    I0 is measured from bright uniform material so later tissue transmission can be
    normalized before absorbance-domain analysis.
    """
    x, y, w, h = roi
    collected_time = 0.0
    prev_tick = time.perf_counter()
    sum_i0 = np.zeros(3, dtype=np.float64)
    frame_count = 0

    while collected_time < duration_sec:
        frame = camera.read()
        now = time.perf_counter()
        dt = now - prev_tick
        prev_tick = now

        roi_frame = frame[y : y + h, x : x + w].astype(np.float32)
        corrected = np.clip(roi_frame - ambient_bgr.reshape(1, 1, 3), 0.0, 255.0)
        mean_bgr = corrected.reshape(-1, 3).mean(axis=0)

        # Ignore dark frames if the light source is accidentally off.
        valid = float(mean_bgr.mean()) > 5.0
        if valid:
            sum_i0 += mean_bgr
            frame_count += 1
            collected_time += dt

        overlay = frame.copy()
        box_color = (255, 255, 255) if valid else (0, 80, 255)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            overlay,
            f"White calibration: {collected_time:0.1f}/{duration_sec:.1f}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        if not valid:
            cv2.putText(
                overlay,
                "Low signal: keep light ON and white paper in ROI",
                (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 80, 255),
                2,
            )
        cv2.imshow(window_name, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    if frame_count == 0:
        raise RuntimeError("White calibration failed: no valid bright frames collected.")

    i0_bgr = (sum_i0 / frame_count).astype(np.float32)
    return WhiteReferenceResult(i0_bgr=i0_bgr, roi=roi, frame_count=frame_count)