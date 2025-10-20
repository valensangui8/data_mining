from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.constants import COL_FUEL_RATE_ML_S, COL_SPEED


class SpeedBinAverager:
    """
    Baseline 0: average fuel rate per speed bin (in km/h), predicts by bin lookup.
    """

    def __init__(self, bin_width_kmh: float = 5.0, min_count: int = 30):
        self.bin_width_kmh = float(bin_width_kmh)
        self.min_count = int(min_count)
        self.bin_edges_: np.ndarray | None = None
        self.bin_means_: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "SpeedBinAverager":
        s = pd.to_numeric(df[COL_SPEED], errors="coerce")
        y = pd.to_numeric(df[COL_FUEL_RATE_ML_S], errors="coerce")
        valid = s.notna() & y.notna()
        s = s[valid]
        y = y[valid]
        if s.empty:
            raise ValueError("No valid rows to fit SpeedBinAverager")
        max_speed = max(10.0, np.nanmax(s.values))
        edges = np.arange(0.0, max_speed + self.bin_width_kmh, self.bin_width_kmh)
        idx = np.digitize(s.values, edges) - 1
        means = []
        for b in range(len(edges)):
            mask = idx == b
            if mask.sum() >= self.min_count:
                means.append(np.nanmean(y.values[mask]))
            else:
                means.append(np.nan)
        # forward/back fill missing bin means
        means = pd.Series(means).fillna(method="ffill").fillna(method="bfill").values
        self.bin_edges_ = edges
        self.bin_means_ = means
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.bin_edges_ is None or self.bin_means_ is None:
            raise RuntimeError("Model not fitted")
        s = pd.to_numeric(df[COL_SPEED], errors="coerce").fillna(0.0).clip(lower=0.0)
        idx = np.digitize(s.values, self.bin_edges_) - 1
        idx = np.clip(idx, 0, len(self.bin_means_) - 1)
        return self.bin_means_[idx]

