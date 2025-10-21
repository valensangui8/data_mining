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
from models.train import train_and_evaluate, train_deep_learning_models, save_models
from experiments.downsampling import run_downsampling_study, analyze_frequency_sensitivity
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
    
    # 5. Train traditional models
    print("\n5. Training traditional models...")
    results, models = train_and_evaluate(df)
    
    print("\n   Traditional Model Performance (MAE / RMSE):")
    for r in results:
        print(f"   • {r.name:15s}: {r.mae:.4f} / {r.rmse:.4f}")
    
    # 5b. Train deep learning models
    print("\n5b. Training deep learning models...")
    try:
        deep_results, deep_models = train_deep_learning_models(df)
        results.extend(deep_results)
        models.update(deep_models)
        
        print("\n   Deep Learning Model Performance (MAE / RMSE):")
        for r in deep_results:
            print(f"   • {r.name:15s}: {r.mae:.4f} / {r.rmse:.4f}")
    except Exception as e:
        print(f"   ⚠️  Deep learning training failed: {e}")
        print("   Continuing with traditional models only...")
    
    # 6. Downsampling study
    print("\n6. Running comprehensive downsampling study...")
    ds_results = run_downsampling_study(df)
    
    if not ds_results.empty:
        # Analyze frequency sensitivity
        sensitivity_analysis = analyze_frequency_sensitivity(ds_results)
        
        print("\n   📈 Frequency Sensitivity Analysis:")
        for model, analysis in sensitivity_analysis.items():
            print(f"   • {model}:")
            print(f"     - Critical frequency: {analysis['critical_frequency']:.2f} Hz")
            print(f"     - Sensitivity score: {analysis['sensitivity_score']:.2f}")
            print(f"     - Max degradation: {analysis['max_degradation']:.1f}%")
            print(f"     - Robust frequencies: {analysis['robust_frequencies']}")
        
        print("   ✓ Completed comprehensive frequency sensitivity analysis")
    else:
        print("   ⚠️  Downsampling study failed - no results obtained")
    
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
    os.makedirs('src/output', exist_ok=True)
    
    results_df.to_csv('src/output/model_metrics.csv', index=False)
    if not ds_results.empty:
        ds_results.to_csv('src/output/downsampling_metrics.csv', index=False)
        # Save sensitivity analysis
        import json
        with open('src/output/sensitivity_analysis.json', 'w') as f:
            json.dump(sensitivity_analysis, f, indent=2)
    
    save_models(models, 'src/output/trained_models.joblib')
    
    print("\n✅ Analysis complete!")
    print(f"   📁 Results saved to: src/output/")
    print(f"   📊 Best model: {min(results, key=lambda x: x.mae).name}")
    
    # Show best downsampling results
    if not ds_results.empty:
        best_freq = ds_results.groupby('freq_hz')['mae'].mean().idxmin()
        print(f"   📈 Best sampling frequency: {best_freq} Hz")
        
        # Show bandwidth savings potential
        original_samples = len(df)
        best_freq_samples = ds_results[ds_results['freq_hz'] == best_freq]['n_samples'].iloc[0]
        bandwidth_savings = (1 - best_freq_samples / original_samples) * 100
        print(f"   💾 Potential bandwidth savings: {bandwidth_savings:.1f}%")
    else:
        print("   ⚠️  No downsampling results available")

if __name__ == "__main__":
    main()
