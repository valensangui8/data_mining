from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.constants import COL_FUEL_CUM_ML, COL_FUEL_RATE_ML_S, COL_OBD_FUEL, COL_TIME
from src.utils.timealign import compute_dt_seconds, ensure_sorted_unique_time


def derive_fuel_rate(df: pd.DataFrame, smooth_window: int = 1) -> pd.DataFrame:
    """
    Build fuel cumulative and instantaneous rate from OBD cumulative.
    Handles resets: when diff < 0 by a material amount, a new cumulative starts.
    """
    if COL_OBD_FUEL not in df.columns:
        raise KeyError("OBD fuel column missing")
    out = ensure_sorted_unique_time(df)
    fuel = pd.to_numeric(out[COL_OBD_FUEL], errors="coerce")

    # optional smoothing (rolling median-like using rolling with center)
    if smooth_window and smooth_window > 1:
        fuel = fuel.rolling(window=smooth_window, center=True, min_periods=1).median()

    diff = fuel.diff()
    # Detect resets: negative drops larger than small noise
    reset = (diff < -1.0)  # more than 1 ml negative considered reset
    segment_id = reset.cumsum().fillna(0).astype(int)

    # Within each segment, rebase cumulative to start at its first value
    rebased = fuel - fuel.groupby(segment_id).transform("first")
    out[COL_FUEL_CUM_ML] = rebased

    dt = compute_dt_seconds(out)
    rate = rebased.diff() / dt
    # Non-negative rate, replace inf/nan with 0
    rate = rate.clip(lower=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out[COL_FUEL_RATE_ML_S] = rate
    return out

