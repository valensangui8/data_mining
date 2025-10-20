from __future__ import annotations

import pandas as pd

from src.utils.constants import COL_SPEED, MAX_SPEED_KMH


def clip_speed(df: pd.DataFrame) -> pd.DataFrame:
    if COL_SPEED not in df.columns:
        return df
    out = df.copy()
    out[COL_SPEED] = out[COL_SPEED].clip(lower=0.0, upper=MAX_SPEED_KMH)
    return out

