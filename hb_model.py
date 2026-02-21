#hb model
"""Hemoglobin regression model wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor


DEFAULT_FEATURE_ORDER = [
    "spectral_peak_index_mean",
    "melanin_slope_index_mean",
    "hb_ratio_mean",
    "normalized_r_mean",
    "lab_a_mean",
    "hsv_s_mean",
    "crt_time_sec",
    "crt_first_derivative_slope",
    "area_under_recovery_curve",
    "reoxygenation_abs_slope",
    "absorbance_variance_mean",
    "stable_frame_fraction",
    "motion_mean",
]


@dataclass
class Calibration:
    """Placeholder calibration transform.

    In production, tune slope/intercept against lab reference hemoglobin data.
    """

    slope: float = 1.0
    intercept: float = 0.0

    def apply(self, value: float) -> float:
        return self.slope * value + self.intercept


class HemoglobinModel:
    def __init__(
        self,
        model: Optional[RandomForestRegressor] = None,
        feature_order: Optional[Iterable[str]] = None,
        calibration: Optional[Calibration] = None,
    ):
        self.model = model or RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        self.feature_order = list(feature_order or DEFAULT_FEATURE_ORDER)
        self.calibration = calibration or Calibration()

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(x, y)

    def _vectorize(self, feature_dict: Dict[str, float]) -> np.ndarray:
        vector = [float(feature_dict.get(k, np.nan)) for k in self.feature_order]
        arr = np.asarray(vector, dtype=np.float32)
        if np.isnan(arr).any():
            missing = [k for k, v in zip(self.feature_order, arr) if np.isnan(v)]
            raise ValueError(f"Missing required features: {missing}")
        return arr.reshape(1, -1)

    def predict_raw(self, feature_dict: Dict[str, float]) -> float:
        x = self._vectorize(feature_dict)
        pred = float(self.model.predict(x)[0])
        return pred

    def predict(self, feature_dict: Dict[str, float]) -> float:
        raw = self.predict_raw(feature_dict)
        return float(self.calibration.apply(raw))

    def save(self, path: str | Path) -> None:
        payload = {
            "model": self.model,
            "feature_order": self.feature_order,
            "calibration": self.calibration,
        }
        joblib.dump(payload, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "HemoglobinModel":
        payload = joblib.load(str(path))
        return cls(
            model=payload["model"],
            feature_order=payload.get("feature_order", DEFAULT_FEATURE_ORDER),
            calibration=payload.get("calibration", Calibration()),
        )