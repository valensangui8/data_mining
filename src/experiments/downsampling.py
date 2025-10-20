from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.train import train_and_evaluate


def resample_df(df: pd.DataFrame, freq_hz: float) -> pd.DataFrame:
    """
    Downsample by keeping closest rows to a regular grid at given frequency.
    """
    if "time" not in df.columns:
        return df
    df = df.sort_values("time").copy()
    t0 = df["time"].iloc[0]
    step = pd.to_timedelta(1.0 / freq_hz, unit="s")
    grid = pd.date_range(start=t0, end=df["time"].iloc[-1], freq=step)
    idx = df["time"].searchsorted(grid)
    idx = np.clip(idx, 0, len(df) - 1)
    return df.iloc[np.unique(idx)]


def run_downsampling_study(df: pd.DataFrame, freqs_hz=(1.0, 0.5, 0.2, 0.1)):
    rows = []
    for f in freqs_hz:
        dfr = resample_df(df, f)
        results, _ = train_and_evaluate(dfr)
        for r in results:
            rows.append({"freq_hz": f, "model": r.name, "mae": r.mae, "rmse": r.rmse})
    return pd.DataFrame(rows)

