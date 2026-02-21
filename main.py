#main
"""Non-invasive hemoglobin estimation with virtual blood spectrometer features."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ambient_module import (
    AmbientResult,
    WhiteReferenceResult,
    capture_ambient_baseline,
    capture_white_reference,
    central_square_roi,
    detect_fingertip_roi_with_status,
    smooth_roi,
)
from camera_module import CameraConfig, CameraController
from crt_module import CRTResult, analyze_crt
from feature_module import (
    TransmissionFrameSample,
    absorbance_signal_from_samples,
    aggregate_features,
    build_spectral_matrix,
    compute_confidence,
    compute_transmission_sample,
    extract_roi,
)
from hb_model import HemoglobinModel
from visualization_module import plot_debug_curves


WINDOW_NAME = "Hemoglobin Prototype"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transmission imaging + virtual spectrometer hemoglobin estimator")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument(
        "--camera-source",
        type=str,
        default="",
        help="Camera source: local index ('0') or stream URL (http://.../video, rtsp://...).",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--roi-scale", type=float, default=0.35)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--white-sec", type=float, default=2.0)
    parser.add_argument("--transmission-sec", type=float, default=10.0)
    parser.add_argument("--crt-sec", type=float, default=12.0)
    parser.add_argument("--reference-frames", type=int, default=20)
    parser.add_argument("--no-plots", action="store_true", help="Disable matplotlib debug plots.")
    return parser.parse_args()


def draw_stage_overlay(
    frame: np.ndarray,
    roi: Tuple[int, int, int, int],
    stage: str,
    elapsed: float,
    duration: float,
    line2: str = "",
) -> np.ndarray:
    x, y, w, h = roi
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(overlay, stage, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(
        overlay,
        f"{elapsed:0.1f}/{duration:.1f}s",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    if line2:
        cv2.putText(overlay, line2, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
    return overlay


def wait_for_start(
    camera: CameraController,
    prompt: str,
    roi_scale: float,
    require_finger: bool = True,
    fixed_roi: Optional[Tuple[int, int, int, int]] = None,
) -> bool:
    roi = fixed_roi
    while True:
        frame = camera.read()
        if require_finger:
            detected, finger_found = detect_fingertip_roi_with_status(frame, prev_roi=roi, roi_scale=roi_scale)
            roi = smooth_roi(detected, roi)
            line2 = "Press S to start, Q to quit" if finger_found else "Finger not detected: place fingertip in view"
        else:
            if roi is None:
                roi = central_square_roi(frame.shape, roi_scale=roi_scale)
            finger_found = True
            line2 = "Press S to start, Q to quit"

        view = draw_stage_overlay(frame, roi, prompt, 0.0, 0.0, line2)
        cv2.imshow(WINDOW_NAME, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and finger_found:
            return True
        if key == ord("q"):
            return False


def capture_transmission_samples(
    camera: CameraController,
    ambient: AmbientResult,
    duration_sec: float,
    roi_scale: float,
) -> List[TransmissionFrameSample]:
    roi = ambient.roi
    roi_side = ambient.roi[2]
    samples: List[TransmissionFrameSample] = []
    prev_roi = None
    prev_tick = time.perf_counter()
    collected_time = 0.0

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
        ts = collected_time
        msg = "Finger not detected: place fingertip in view"

        if finger_found:
            collected_time += dt
            ts = collected_time
            roi_frame = extract_roi(frame, roi)
            sample = compute_transmission_sample(roi_frame, ambient.baseline_bgr, ts, prev_roi_bgr=prev_roi)
            samples.append(sample)
            prev_roi = roi_frame
            msg = f"R:{sample.corrected_r:0.1f} R/G:{sample.rg_ratio:0.2f} Motion:{sample.motion:0.1f}"
        else:
            prev_roi = None

        overlay = draw_stage_overlay(frame, roi, "Transmission capture", ts, duration_sec, msg)
        if not finger_found:
            cv2.putText(overlay, "Capture paused", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2)
        cv2.imshow(WINDOW_NAME, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    return samples


def capture_crt_samples(
    camera: CameraController,
    ambient: AmbientResult,
    duration_sec: float,
    roi_scale: float,
) -> List[TransmissionFrameSample]:
    roi = ambient.roi
    roi_side = ambient.roi[2]
    samples: List[TransmissionFrameSample] = []
    prev_roi = None
    prev_tick = time.perf_counter()
    collected_time = 0.0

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
        ts = collected_time
        line2 = "Finger not detected: place fingertip in view"

        if finger_found:
            collected_time += dt
            ts = collected_time
            roi_frame = extract_roi(frame, roi)
            sample = compute_transmission_sample(roi_frame, ambient.baseline_bgr, ts, prev_roi_bgr=prev_roi)
            samples.append(sample)
            prev_roi = roi_frame
            line2 = f"R(corrected): {sample.corrected_r:0.1f}"
        else:
            prev_roi = None

        overlay = draw_stage_overlay(frame, roi, "CRT capture (press/release nail)", ts, duration_sec, line2)
        if not finger_found:
            cv2.putText(overlay, "Capture paused", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 80, 255), 2)
        cv2.imshow(WINDOW_NAME, overlay)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    return samples


def build_feature_vector(transmission_agg: Dict[str, float], crt_dict: Dict[str, float]) -> Dict[str, float]:
    merged: Dict[str, float] = {}
    merged.update(transmission_agg)
    merged.update(crt_dict)
    return merged


def heuristic_hb_estimate(features: Dict[str, float]) -> float:
    """Fallback demo estimator when no trained RF model is available."""
    peak = features.get("spectral_peak_index_mean", 0.2)
    hb_ratio = features.get("hb_ratio_mean", 1.0)
    crt_time = features.get("crt_time_sec", 2.0)
    crt_slope = features.get("crt_first_derivative_slope", 0.1)
    absorbance_var = features.get("absorbance_variance_mean", 0.05)
    crt_val = 2.0 if math.isnan(crt_time) else crt_time

    hb = (
        10.0
        + 1.8 * np.tanh(hb_ratio - 1.0)
        + 1.2 * peak
        + 0.4 * np.tanh(crt_slope)
        - 0.7 * max(0.0, crt_val - 2.0)
        - 1.5 * absorbance_var
    )
    return float(np.clip(hb, 6.0, 18.0))


def print_summary(
    ambient: AmbientResult,
    white: WhiteReferenceResult,
    transmission_agg: Dict[str, float],
    confidence: Dict[str, float],
    crt_result: CRTResult,
    hb_value: float,
    used_model: bool,
    reference_rgb: np.ndarray,
) -> None:
    print("\n=== Capture Summary ===")
    print(f"Ambient baseline BGR: {ambient.baseline_bgr.round(2).tolist()}")
    print(f"White I0 BGR: {white.i0_bgr.round(2).tolist()}")
    print(f"Reference RGB: {reference_rgb.round(3).tolist()}")
    print(f"Spectral_Peak_Index (mean): {transmission_agg['spectral_peak_index_mean']:.4f}")
    print(f"Melanin_Slope_Index (mean): {transmission_agg['melanin_slope_index_mean']:.4f}")
    print(f"Hb_ratio (mean): {transmission_agg['hb_ratio_mean']:.4f}")
    print(f"Absorbance variance (mean): {transmission_agg['absorbance_variance_mean']:.4f}")
    print(f"CRT time (s): {crt_result.crt_time_sec:.3f}")
    print(f"CRT slope: {crt_result.crt_first_derivative_slope:.4f}")
    print(f"Recovery AUC: {crt_result.area_under_recovery_curve:.4f}")
    print(f"Re-oxygenation slope: {crt_result.reoxygenation_abs_slope:.4f}")
    print(f"Confidence overall: {confidence['overall_confidence']:.2f}")
    src = "RandomForest model" if used_model else "heuristic fallback"
    print(f"Estimated Hemoglobin (g/dL): {hb_value:.2f} [{src}]")


def main() -> None:
    args = parse_args()
    config = CameraConfig(
        camera_index=args.camera_index,
        camera_source=(args.camera_source.strip() or None),
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    camera = CameraController(config)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        camera.open()

        if not wait_for_start(camera, "Ambient OFF", args.roi_scale, require_finger=True):
            return
        ambient = capture_ambient_baseline(
            camera=camera,
            duration_sec=2.0,
            roi_scale=args.roi_scale,
            window_name=WINDOW_NAME,
        )

        if not wait_for_start(
            camera,
            "White paper + light ON",
            args.roi_scale,
            require_finger=False,
            fixed_roi=ambient.roi,
        ):
            return
        white_ref = capture_white_reference(
            camera=camera,
            ambient_bgr=ambient.baseline_bgr,
            roi=ambient.roi,
            duration_sec=args.white_sec,
            window_name=WINDOW_NAME,
        )

        if not wait_for_start(camera, "Transmission: finger + light ON", args.roi_scale, require_finger=True):
            return
        transmission_samples = capture_transmission_samples(
            camera=camera,
            ambient=ambient,
            duration_sec=args.transmission_sec,
            roi_scale=args.roi_scale,
        )
        if len(transmission_samples) < 10:
            raise RuntimeError("Too few transmission frames captured.")

        spectral_matrix = build_spectral_matrix(
            transmission_samples,
            white_i0_bgr=white_ref.i0_bgr,
            reference_frame_count=args.reference_frames,
        )
        transmission_agg = aggregate_features(spectral_matrix)
        confidence = compute_confidence(spectral_matrix)

        if not wait_for_start(camera, "CRT: press and release nail", args.roi_scale, require_finger=True):
            return
        crt_samples = capture_crt_samples(
            camera=camera,
            ambient=ambient,
            duration_sec=args.crt_sec,
            roi_scale=args.roi_scale,
        )
        if len(crt_samples) < 10:
            raise RuntimeError("Too few CRT frames captured.")

        crt_signal = absorbance_signal_from_samples(
            crt_samples,
            white_i0_bgr=white_ref.i0_bgr,
            reference_rgb=spectral_matrix["reference_rgb"],
        )
        crt_result = analyze_crt(crt_signal["times"], crt_signal["abs_r"])
        crt_features = crt_result.to_dict()

        feature_vector = build_feature_vector(transmission_agg, crt_features)

        used_model = False
        if args.model_path and Path(args.model_path).exists():
            model = HemoglobinModel.load(args.model_path)
            hb_value = model.predict(feature_vector)
            used_model = True
        else:
            hb_value = heuristic_hb_estimate(feature_vector)

        print_summary(
            ambient=ambient,
            white=white_ref,
            transmission_agg=transmission_agg,
            confidence=confidence,
            crt_result=crt_result,
            hb_value=hb_value,
            used_model=used_model,
            reference_rgb=spectral_matrix["reference_rgb"],
        )

        if not args.no_plots:
            plot_msg = plot_debug_curves(
                transmission_matrix=spectral_matrix,
                crt_times=crt_signal["times"],
                crt_abs_r=crt_signal["abs_r"],
                crt_result=crt_result,
            )
            if plot_msg:
                print(f"[INFO] {plot_msg}")

        final = np.zeros((320, 760, 3), dtype=np.uint8)
        cv2.putText(final, f"Estimated Hb: {hb_value:.2f} g/dL", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 0), 2)
        cv2.putText(
            final,
            f"Confidence: {confidence['overall_confidence']:.2f}",
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            final,
            f"Spectral Peak: {transmission_agg['spectral_peak_index_mean']:.3f}",
            (30, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (180, 255, 180),
            2,
        )
        cv2.putText(final, "Press any key to exit", (30, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        cv2.imshow(WINDOW_NAME, final)
        cv2.waitKey(0)

    except Exception as exc:
        print(f"[ERROR] {exc}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()