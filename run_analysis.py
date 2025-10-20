#!/usr/bin/env python3
"""
End-to-end analysis script for Munic fuel consumption prediction.
"""
import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from data.loader import load_all_csv, load_sample
from data.trip_segmenter import assign_trip_ids, filter_trips
from preprocess.cleaning import clip_speed
from preprocess.labels import derive_fuel_rate
from features.speed_features import add_basic_kinematics, add_window_features
from models.train import train_and_evaluate, save_models
from experiments.downsampling import run_downsampling_study
from evaluation.report import plot_model_comparison, plot_downsampling

def main():
    print("🚗 Munic Fuel Consumption Analysis")
    print("=" * 50)
    
    # 1. Load data
    print("\n1. Loading data...")
    try:
        df = load_all_csv('data')
        print(f"   ✓ Loaded {len(df):,} rows from {df['source_file'].nunique()} files")
    except Exception as e:
        print(f"   ⚠️  Error loading all data: {e}")
        print("   📊 Loading sample instead...")
        df = load_sample('data', n=50000)
        print(f"   ✓ Loaded {len(df):,} sample rows")
    
    # 2. Basic data info
    print(f"\n2. Data overview:")
    print(f"   • Time range: {df['time'].min()} to {df['time'].max()}")
    print(f"   • Speed range: {df['speed_kmh'].min():.1f} - {df['speed_kmh'].max():.1f} km/h")
    print(f"   • Fuel data available: {df['TRACKS.MUNIC.MDI_OBD_FUEL (ml)'].notna().sum():,} rows")
    
    # 3. Clean and segment trips
    print("\n3. Processing trips...")
    df = clip_speed(df)
    df = assign_trip_ids(df)
    df = derive_fuel_rate(df)
    
    # Filter trips
    good_trips = filter_trips(df)
    print(f"   ✓ Found {len(good_trips)} valid trips")
    
    # Filter data to good trips only
    df = df[df['trip_id'].isin(good_trips['trip_id'])]
    print(f"   ✓ Filtered to {len(df):,} rows from valid trips")
    
    # 4. Add features
    print("\n4. Building features...")
    df = add_basic_kinematics(df)
    df = add_window_features(df, window_seconds=10)
    print(f"   ✓ Added kinematic and window features")
    
    # 5. Train models
    print("\n5. Training models...")
    results, models = train_and_evaluate(df)
    
    print("\n   Model Performance (MAE / RMSE):")
    for r in results:
        print(f"   • {r.name:15s}: {r.mae:.4f} / {r.rmse:.4f}")
    
    # 6. Downsampling study
    print("\n6. Running downsampling study...")
    ds_results = run_downsampling_study(df)
    print("   ✓ Completed frequency sensitivity analysis")
    
    # 7. Generate plots
    print("\n7. Generating visualizations...")
    os.makedirs('outputs', exist_ok=True)
    
    # Model comparison
    results_df = pd.DataFrame([(r.name, r.mae, r.rmse) for r in results], 
                             columns=['model', 'mae', 'rmse'])
    fig1, ax1 = plot_model_comparison(results_df)
    plt.savefig('outputs/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Downsampling results
    fig2, ax2 = plot_downsampling(ds_results)
    plt.savefig('outputs/downsampling_study.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 8. Save results
    print("\n8. Saving results...")
    results_df.to_csv('outputs/model_metrics.csv', index=False)
    ds_results.to_csv('outputs/downsampling_metrics.csv', index=False)
    save_models(models, 'outputs/trained_models.joblib')
    
    print("\n✅ Analysis complete!")
    print(f"   📁 Results saved to: outputs/")
    print(f"   📊 Best model: {min(results, key=lambda x: x.mae).name}")
    
    # Show best downsampling results
    best_freq = ds_results.groupby('freq_hz')['mae'].mean().idxmin()
    print(f"   📈 Best sampling frequency: {best_freq} Hz")

if __name__ == "__main__":
    main()
