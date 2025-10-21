from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Tuple
import warnings

from src.models.train import train_and_evaluate
from src.evaluation.metrics import mae, rmse


def resample_df(df: pd.DataFrame, freq_hz: float) -> pd.DataFrame:
    """
    Downsample by keeping closest rows to a regular grid at given frequency.
    More robust implementation with better handling of edge cases.
    """
    if "time" not in df.columns:
        return df
    
    df = df.sort_values("time").copy()
    
    # Handle empty or single-row dataframes
    if len(df) <= 1:
        return df
    
    t0 = df["time"].iloc[0]
    t_end = df["time"].iloc[-1]
    
    # Create regular grid
    step = pd.to_timedelta(1.0 / freq_hz, unit="s")
    grid = pd.date_range(start=t0, end=t_end, freq=step)
    
    if len(grid) == 0:
        return df
    
    # Find closest indices
    idx = df["time"].searchsorted(grid)
    idx = np.clip(idx, 0, len(df) - 1)
    
    # Remove duplicates while preserving order
    unique_idx = []
    seen = set()
    for i in idx:
        if i not in seen:
            unique_idx.append(i)
            seen.add(i)
    
    return df.iloc[unique_idx]


def calculate_sampling_quality(df: pd.DataFrame, freq_hz: float) -> dict:
    """
    Calculate quality metrics for the sampling frequency.
    """
    if "time" not in df.columns or len(df) <= 1:
        return {"actual_freq": 0, "coverage": 0, "gaps": 0}
    
    df_sorted = df.sort_values("time")
    time_diffs = df_sorted["time"].diff().dt.total_seconds().dropna()
    
    # Calculate actual frequency
    actual_freq = 1.0 / time_diffs.median() if len(time_diffs) > 0 else 0
    
    # Calculate coverage (percentage of expected samples)
    expected_samples = len(pd.date_range(
        start=df_sorted["time"].iloc[0], 
        end=df_sorted["time"].iloc[-1], 
        freq=pd.to_timedelta(1.0 / freq_hz, unit="s")
    ))
    actual_samples = len(df_sorted)
    coverage = actual_samples / expected_samples if expected_samples > 0 else 0
    
    # Calculate gaps (periods longer than 2x expected interval)
    expected_interval = 1.0 / freq_hz
    gaps = (time_diffs > 2 * expected_interval).sum()
    
    return {
        "actual_freq": actual_freq,
        "coverage": coverage,
        "gaps": gaps
    }


def run_downsampling_study(df: pd.DataFrame, 
                          freqs_hz: List[float] = None,
                          models_to_test: List[str] = None) -> pd.DataFrame:
    """
    Run comprehensive downsampling study with quality metrics.
    
    Args:
        df: Input dataframe
        freqs_hz: List of frequencies to test (default: comprehensive range)
        models_to_test: List of model names to test (default: all)
    
    Returns:
        DataFrame with results including quality metrics
    """
    if freqs_hz is None:
        # More comprehensive frequency range
        freqs_hz = [2.0, 1.0, 0.5, 0.33, 0.25, 0.2, 0.1, 0.05, 0.02, 0.01]
    
    print(f"🔬 Running downsampling study with {len(freqs_hz)} frequencies...")
    print(f"   Frequencies: {freqs_hz} Hz")
    
    rows = []
    total_combinations = len(freqs_hz)
    
    for i, freq in enumerate(freqs_hz):
        print(f"   [{i+1}/{total_combinations}] Testing {freq} Hz...")
        
        try:
            # Resample data
            df_resampled = resample_df(df, freq)
            
            # Calculate quality metrics
            quality = calculate_sampling_quality(df_resampled, freq)
            
            # Skip if too few samples
            if len(df_resampled) < 100:
                print(f"      ⚠️  Skipping {freq} Hz: too few samples ({len(df_resampled)})")
                continue
            
            # Train and evaluate models
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results, _ = train_and_evaluate(df_resampled)
            
            # Store results
            for r in results:
                if models_to_test is None or r.name in models_to_test:
                    rows.append({
                        "freq_hz": freq,
                        "model": r.name,
                        "mae": r.mae,
                        "rmse": r.rmse,
                        "actual_freq": quality["actual_freq"],
                        "coverage": quality["coverage"],
                        "gaps": quality["gaps"],
                        "n_samples": len(df_resampled)
                    })
            
            print(f"      ✓ {freq} Hz: {len(df_resampled):,} samples, {len(results)} models")
            
        except Exception as e:
            print(f"      ❌ Error at {freq} Hz: {e}")
            continue
    
    if not rows:
        print("   ⚠️  No valid results obtained")
        return pd.DataFrame()
    
    results_df = pd.DataFrame(rows)
    
    # Calculate performance degradation metrics
    print("\n   📊 Performance Analysis:")
    
    # Find baseline (highest frequency)
    baseline_freq = results_df["freq_hz"].max()
    baseline_results = results_df[results_df["freq_hz"] == baseline_freq]
    
    for model in results_df["model"].unique():
        model_results = results_df[results_df["model"] == model].sort_values("freq_hz")
        baseline_mae = baseline_results[baseline_results["model"] == model]["mae"].iloc[0]
        
        # Find frequency where performance degrades significantly (>10% worse)
        significant_degradation = model_results[model_results["mae"] > baseline_mae * 1.1]
        if not significant_degradation.empty:
            min_good_freq = significant_degradation["freq_hz"].min()
            print(f"      {model}: Performance degrades below {min_good_freq:.2f} Hz")
        else:
            print(f"      {model}: Robust to all tested frequencies")
    
    return results_df


def analyze_frequency_sensitivity(results_df: pd.DataFrame) -> dict:
    """
    Analyze the sensitivity of models to sampling frequency.
    
    Returns:
        Dictionary with sensitivity analysis results
    """
    if results_df.empty:
        return {}
    
    analysis = {}
    
    for model in results_df["model"].unique():
        model_data = results_df[results_df["model"] == model].sort_values("freq_hz")
        
        if len(model_data) < 2:
            continue
        
        # Calculate relative performance degradation
        baseline_mae = model_data["mae"].iloc[0]  # Highest frequency
        model_data = model_data.copy()
        model_data["mae_degradation"] = (model_data["mae"] - baseline_mae) / baseline_mae * 100
        
        # Find critical frequency (where degradation > 5%)
        critical_freq = model_data[model_data["mae_degradation"] > 5]
        if not critical_freq.empty:
            critical_freq = critical_freq["freq_hz"].min()
        else:
            critical_freq = model_data["freq_hz"].min()
        
        # Calculate sensitivity score (higher = more sensitive)
        mae_range = model_data["mae"].max() - model_data["mae"].min()
        freq_range = model_data["freq_hz"].max() - model_data["freq_hz"].min()
        sensitivity_score = mae_range / freq_range if freq_range > 0 else 0
        
        analysis[model] = {
            "critical_frequency": critical_freq,
            "sensitivity_score": sensitivity_score,
            "max_degradation": model_data["mae_degradation"].max(),
            "robust_frequencies": model_data[model_data["mae_degradation"] <= 5]["freq_hz"].tolist()
        }
    
    return analysis

