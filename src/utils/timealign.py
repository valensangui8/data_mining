from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.constants import COL_TIME


def ensure_sorted_unique_time(df: pd.DataFrame) -> pd.DataFrame:
    if COL_TIME not in df.columns:
        raise KeyError("time column not found")
    out = df.dropna(subset=[COL_TIME]).copy()
    out = out.sort_values(COL_TIME).drop_duplicates(subset=[COL_TIME])
    return out


def compute_dt_seconds(df: pd.DataFrame) -> pd.Series:
    """
    Return per-row time delta in seconds vs previous row. First row has NaN.
    """
    t = pd.to_datetime(df[COL_TIME], utc=True)
    dt = t.diff().dt.total_seconds()
    return dt

