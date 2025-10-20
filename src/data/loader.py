from __future__ import annotations

import os
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from src.utils.constants import (
    COL_EVENT_ID,
    COL_GPS_SPEED,
    COL_OBD_FUEL,
    COL_OBD_SPEED,
    COL_RECEIVED_AT,
    COL_TIME,
    COL_SPEED,
    COL_SPEED_MS,
)
from src.utils.io import find_csv_files


def _read_one_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # keep only known columns if present
    expected = [
        COL_TIME,
        COL_RECEIVED_AT,
        COL_EVENT_ID,
        COL_GPS_SPEED,
        COL_OBD_FUEL,
        COL_OBD_SPEED,
    ]
    keep = [c for c in expected if c in df.columns]
    df = df[keep].copy()
    df["source_file"] = os.path.basename(path)
    return df


def load_all_csv(data_dir: str) -> pd.DataFrame:
    """
    Load all CSVs beneath data_dir and concatenate into a single DataFrame.
    Ensures time is datetime, sorts by time, drops duplicates.
    Adds unified speed column preferring OBD speed over GPS.
    """
    files = find_csv_files(data_dir)
    if not files:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")

    frames: List[pd.DataFrame] = []
    for f in files:
        try:
            frames.append(_read_one_csv(f))
        except Exception as exc:
            # Skip unreadable files but record minimal info
            print(f"WARN: failed reading {f}: {exc}")
            continue

    if not frames:
        raise RuntimeError("No CSVs could be read successfully.")

    df = pd.concat(frames, axis=0, ignore_index=True)

    # Parse times
    if COL_TIME in df.columns:
        df[COL_TIME] = pd.to_datetime(df[COL_TIME], errors="coerce", utc=True)
    if COL_RECEIVED_AT in df.columns:
        df[COL_RECEIVED_AT] = pd.to_datetime(df[COL_RECEIVED_AT], errors="coerce", utc=True)

    # Drop rows without time
    df = df.dropna(subset=[COL_TIME])

    # Sort and de-duplicate by time/event id
    if COL_EVENT_ID in df.columns:
        df = df.sort_values([COL_TIME, COL_EVENT_ID]).drop_duplicates(subset=[COL_TIME, COL_EVENT_ID])
    else:
        df = df.sort_values([COL_TIME]).drop_duplicates(subset=[COL_TIME])

    # Coerce numeric columns
    for c in [COL_GPS_SPEED, COL_OBD_SPEED, COL_OBD_FUEL]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Unified speed: prefer OBD speed if available, else GPS
    speed_series = None
    if COL_OBD_SPEED in df.columns:
        speed_series = df[COL_OBD_SPEED]
    if speed_series is None and COL_GPS_SPEED in df.columns:
        speed_series = df[COL_GPS_SPEED]
    if speed_series is None:
        raise ValueError("No speed columns found (neither OBD nor GPS).")

    df[COL_SPEED] = speed_series
    # Convert to m/s for physics features convenience
    df[COL_SPEED_MS] = df[COL_SPEED] * (1000.0 / 3600.0)

    return df.reset_index(drop=True)


def load_sample(data_dir: str, n: int = 50000) -> pd.DataFrame:
    """
    Load a sample of rows across CSVs for quick exploration.
    """
    files = find_csv_files(data_dir)
    parts: List[pd.DataFrame] = []
    taken = 0
    for f in files:
        chunk = pd.read_csv(f, nrows=max(1000, min(5000, n // max(1, len(files)))))
        parts.append(chunk)
        taken += len(chunk)
        if taken >= n:
            break
    df = pd.concat(parts, ignore_index=True)
    # Reuse the main loader formatters by writing to temp csv in-memory if needed
    # but for speed we just coerce minimal columns here
    for c in [COL_GPS_SPEED, COL_OBD_SPEED, COL_OBD_FUEL]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if COL_TIME in df.columns:
        df[COL_TIME] = pd.to_datetime(df[COL_TIME], errors="coerce", utc=True)
    if COL_OBD_SPEED in df.columns:
        df[COL_SPEED] = df[COL_OBD_SPEED]
    elif COL_GPS_SPEED in df.columns:
        df[COL_SPEED] = df[COL_GPS_SPEED]
    df[COL_SPEED_MS] = df.get(COL_SPEED, pd.Series(index=df.index, dtype=float)) * (1000.0 / 3600.0)
    return df

