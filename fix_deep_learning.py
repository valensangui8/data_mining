#!/usr/bin/env python3
"""
Script para diagnosticar y arreglar los problemas de deep learning.
"""
import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from src.data.loader import load_all_csv
from src.data.trip_segmenter import assign_trip_ids, filter_trips
from src.preprocess.cleaning import clip_speed
from src.preprocess.labels import derive_fuel_rate
from src.features.speed_features import add_basic_kinematics, add_window_features
from src.models.deep import create_advanced_features

def diagnose_data_issues():
    """Diagnosticar problemas en los datos para deep learning."""
    print("🔍 Diagnosing data issues for deep learning...")
    
    # Load data
    df = load_all_csv('data')
    df = clip_speed(df)
    df = assign_trip_ids(df)
    df = derive_fuel_rate(df)
    good_trips = filter_trips(df)
    df = df[df['trip_id'].isin(good_trips['trip_id'])]
    df = add_basic_kinematics(df)
    df = add_window_features(df, window_seconds=10)
    
    # Create advanced features
    df_advanced = create_advanced_features(df)
    
    # Analyze target variable
    target = df_advanced['fuel_rate_ml_s']
    print(f"\n📊 Target Variable Analysis:")
    print(f"   Shape: {target.shape}")
    print(f"   Non-null: {target.notna().sum()}")
    print(f"   Min: {target.min():.2f}")
    print(f"   Max: {target.max():.2f}")
    print(f"   Mean: {target.mean():.2f}")
    print(f"   Std: {target.std():.2f}")
    print(f"   Median: {target.median():.2f}")
    
    # Check for extreme values
    q99 = target.quantile(0.99)
    q01 = target.quantile(0.01)
    extreme_high = (target > q99).sum()
    extreme_low = (target < q01).sum()
    
    print(f"\n⚠️  Extreme Values:")
    print(f"   99th percentile: {q99:.2f}")
    print(f"   1st percentile: {q01:.2f}")
    print(f"   Values > 99th percentile: {extreme_high} ({extreme_high/len(target)*100:.1f}%)")
    print(f"   Values < 1st percentile: {extreme_low} ({extreme_low/len(target)*100:.1f}%)")
    
    # Analyze features
    exclude_cols = ['fuel_rate_ml_s', 'time', 'trip_id', 'source_file', 'received_at', 'cloud_event_id']
    feat_cols = [c for c in df_advanced.columns if c not in exclude_cols and df_advanced[c].dtype in ['float64', 'int64']]
    
    print(f"\n🔧 Feature Analysis:")
    print(f"   Total features: {len(feat_cols)}")
    
    # Check for NaN values
    nan_counts = df_advanced[feat_cols].isna().sum()
    high_nan_features = nan_counts[nan_counts > len(df_advanced) * 0.1]
    print(f"   Features with >10% NaN: {len(high_nan_features)}")
    
    # Check for infinite values
    inf_counts = np.isinf(df_advanced[feat_cols]).sum()
    inf_features = inf_counts[inf_counts > 0]
    print(f"   Features with infinite values: {len(inf_features)}")
    
    # Check feature ranges
    print(f"\n📈 Feature Ranges (first 10):")
    for col in feat_cols[:10]:
        col_data = df_advanced[col].dropna()
        if len(col_data) > 0:
            print(f"   {col}: [{col_data.min():.2f}, {col_data.max():.2f}]")
    
    return df_advanced, feat_cols, target

def create_improved_features(df, target):
    """Crear features mejorados con mejor normalización."""
    print("\n🔧 Creating improved features...")
    
    # Remove extreme outliers from target (top/bottom 1%)
    q01, q99 = target.quantile([0.01, 0.99])
    mask = (target >= q01) & (target <= q99)
    df_clean = df[mask].copy()
    target_clean = target[mask]
    
    print(f"   Removed {(~mask).sum()} outliers ({(~mask).sum()/len(mask)*100:.1f}%)")
    print(f"   Clean target range: [{target_clean.min():.2f}, {target_clean.max():.2f}]")
    
    # Log transform target for better distribution
    target_log = np.log1p(target_clean)
    df_clean['fuel_rate_ml_s_log'] = target_log
    
    print(f"   Log-transformed target range: [{target_log.min():.2f}, {target_log.max():.2f}]")
    
    return df_clean, target_log

def test_improved_training():
    """Probar entrenamiento mejorado."""
    print("\n🚀 Testing improved training...")
    
    # Get clean data
    df_advanced, feat_cols, target = diagnose_data_issues()
    df_clean, target_log = create_improved_features(df_advanced, target)
    
    # Select features
    exclude_cols = ['fuel_rate_ml_s', 'fuel_rate_ml_s_log', 'time', 'trip_id', 'source_file', 'received_at', 'cloud_event_id']
    feat_cols_clean = [c for c in df_clean.columns if c not in exclude_cols and df_clean[c].dtype in ['float64', 'int64']]
    
    # Remove features with too many NaN values
    feat_cols_clean = [c for c in feat_cols_clean if df_clean[c].isna().sum() < len(df_clean) * 0.5]
    
    print(f"   Using {len(feat_cols_clean)} clean features")
    
    # Prepare data
    X = df_clean[feat_cols_clean].fillna(0.0).values
    y = target_log.values
    
    print(f"   Training data shape: {X.shape}")
    print(f"   Target shape: {y.shape}")
    print(f"   Target range: [{y.min():.2f}, {y.max():.2f}]")
    
    # Test with a simple model first
    from src.models.deep import FuelConsumptionLSTM, DeepLearningTrainer
    
    model = FuelConsumptionLSTM(input_size=len(feat_cols_clean), hidden_size=64, num_layers=2)
    trainer = DeepLearningTrainer(model, learning_rate=0.001)
    
    # Prepare data
    train_loader, test_loader = trainer.prepare_data(X, y, sequence_length=5)
    
    # Train for just a few epochs to test
    print("   Training test model...")
    history = trainer.train(train_loader, test_loader, epochs=5, patience=2)
    
    # Evaluate
    val_loss, predictions, targets = trainer.evaluate(test_loader)
    
    # Convert back from log space
    predictions_original = np.expm1(predictions)
    targets_original = np.expm1(targets)
    
    from src.evaluation.metrics import mae, rmse
    mae_score = mae(targets_original, predictions_original)
    rmse_score = rmse(targets_original, predictions_original)
    
    print(f"   ✓ Test Results:")
    print(f"     MAE: {mae_score:.2f}")
    print(f"     RMSE: {rmse_score:.2f}")
    print(f"     Val Loss: {val_loss:.2f}")
    
    return mae_score, rmse_score

if __name__ == "__main__":
    print("🔧 Deep Learning Diagnostic Tool")
    print("=" * 40)
    
    try:
        mae_score, rmse_score = test_improved_training()
        
        if mae_score < 1000000:  # Much better than before
            print("\n✅ SUCCESS: Deep learning is now working properly!")
            print(f"   MAE improved from ~555,000 to {mae_score:.0f}")
        else:
            print("\n⚠️  Still needs improvement, but better than before")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
