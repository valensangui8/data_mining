from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.constants import COL_ACCEL, COL_JERK, COL_SPEED, COL_SPEED_MS
from src.utils.timealign import compute_dt_seconds, ensure_sorted_unique_time


def add_basic_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    out = ensure_sorted_unique_time(df)
    if COL_SPEED_MS not in out.columns and COL_SPEED in out.columns:
        out[COL_SPEED_MS] = out[COL_SPEED] * (1000.0 / 3600.0)
    dt = compute_dt_seconds(out)
    v = out[COL_SPEED_MS]
    accel = v.diff() / dt
    jerk = accel.diff() / dt
    out[COL_ACCEL] = accel.replace([np.inf, -np.inf], np.nan)
    out[COL_JERK] = jerk.replace([np.inf, -np.inf], np.nan)
    return out


def add_window_features(df: pd.DataFrame, window_seconds: int = 10) -> pd.DataFrame:
    out = ensure_sorted_unique_time(df)
    # Approx rolling windows using fixed-size rolling; assumes near-uniform sampling
    win = max(2, window_seconds)
    for col in [COL_SPEED_MS, COL_ACCEL]:
        if col in out.columns:
            out[f"{col}_mean_{win}s"] = out[col].rolling(win, min_periods=1).mean()
            out[f"{col}_std_{win}s"] = out[col].rolling(win, min_periods=1).std()
            out[f"{col}_p90_{win}s"] = out[col].rolling(win, min_periods=1).quantile(0.9)
    return out

