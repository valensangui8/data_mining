from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.constants import (
    COL_SPEED,
    COL_TIME,
    COL_TRIP_ID,
    MIN_TRIP_DISTANCE_METERS,
    MIN_TRIP_DURATION_SECONDS,
    TRIP_GAP_SECONDS,
)
from src.utils.timealign import compute_dt_seconds, ensure_sorted_unique_time


def assign_trip_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = ensure_sorted_unique_time(df)
    dt = compute_dt_seconds(out)
    # Start new trip when time gap > TRIP_GAP_SECONDS
    new_trip = (dt > TRIP_GAP_SECONDS).fillna(True)
    trip_id = new_trip.cumsum().astype(int)
    out[COL_TRIP_ID] = trip_id
    return out


def summarize_trips(df: pd.DataFrame) -> pd.DataFrame:
    if COL_TRIP_ID not in df.columns:
        raise KeyError("trip_id missing; run assign_trip_ids first")
    dt = compute_dt_seconds(df).fillna(0.0)
    # estimate distance via trapezoid on speed in m/s if available
    speed_ms = df.get("speed_ms")
    if speed_ms is None:
        speed_ms = df[COL_SPEED] * (1000.0 / 3600.0)
    # distance per step ~ speed * dt (left Riemann), good enough
    step_distance = speed_ms * dt
    agg = df.groupby(COL_TRIP_ID).agg(
        start_time=(COL_TIME, "first"),
        end_time=(COL_TIME, "last"),
        duration_s=(COL_TIME, lambda s: (s.iloc[-1] - s.iloc[0]).total_seconds()),
        mean_speed_kmh=(COL_SPEED, "mean"),
    )
    dist_m = step_distance.groupby(df[COL_TRIP_ID]).sum()
    agg["distance_m"] = dist_m
    return agg.reset_index()


def filter_trips(df: pd.DataFrame) -> pd.DataFrame:
    trips = summarize_trips(df)
    good = (trips["duration_s"] >= MIN_TRIP_DURATION_SECONDS) & (trips["distance_m"] >= MIN_TRIP_DISTANCE_METERS)
    return trips.loc[good].reset_index(drop=True)

