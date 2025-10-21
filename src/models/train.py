from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.evaluation.metrics import mae, rmse
from src.features.speed_features import add_basic_kinematics, add_window_features
from src.models.baselines import SpeedBinAverager
from src.models.deep import (
    FuelConsumptionLSTM, FuelConsumptionCNN, FuelConsumptionTransformer, 
    DeepLearningTrainer, create_advanced_features
)
from src.preprocess.labels import derive_fuel_rate
from src.utils.constants import COL_FUEL_RATE_ML_S, COL_SPEED, COL_SPEED_MS


def _maybe_xgboost() -> object | None:
    try:
        return importlib.import_module("xgboost").XGBRegressor
    except Exception:
        return None


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    df = add_basic_kinematics(df)
    df = add_window_features(df, window_seconds=10)
    # Select feature columns
    feat_cols = [c for c in df.columns if any(k in c for k in [COL_SPEED, COL_SPEED_MS, "accel", "jerk"]) and c != COL_FUEL_RATE_ML_S]
    feat_cols = sorted(set(feat_cols))
    out = df[feat_cols + [COL_FUEL_RATE_ML_S]].dropna(subset=[COL_FUEL_RATE_ML_S]).copy()
    return out, feat_cols


@dataclass
class ModelResult:
    name: str
    mae: float
    rmse: float


def train_and_evaluate(df: pd.DataFrame, random_state: int = 42) -> Tuple[List[ModelResult], Dict[str, object]]:
    # Ensure labels
    if COL_FUEL_RATE_ML_S not in df.columns:
        df = derive_fuel_rate(df)

    feat_df, feat_cols = build_feature_table(df)
    X = feat_df[feat_cols].fillna(0.0).values
    y = feat_df[COL_FUEL_RATE_ML_S].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=random_state)

    models: Dict[str, object] = {
        "linreg": LinearRegression(),
        # Scale features and increase max_iter/tol to improve convergence stability
        "elastic": make_pipeline(
            StandardScaler(),
            ElasticNet(alpha=0.001, l1_ratio=0.1, max_iter=10000, tol=1e-3, random_state=random_state),
        ),
        "rf": RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
        "gbr": GradientBoostingRegressor(random_state=random_state),
    }
    XGB = _maybe_xgboost()
    if XGB is not None:
        models["xgb"] = XGB(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=random_state, tree_method="hist")

    results: List[ModelResult] = []
    fitted: Dict[str, object] = {}

    # Baseline
    baseline = SpeedBinAverager(bin_width_kmh=5.0)
    baseline.fit(df)
    y_pred_base = baseline.predict(feat_df.assign(**{COL_SPEED: feat_df.get(COL_SPEED, feat_df.get(COL_SPEED_MS) * 3.6)}))
    results.append(ModelResult("baseline_speedbin", mae(y, y_pred_base), rmse(y, y_pred_base)))
    fitted["baseline_speedbin"] = baseline

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append(ModelResult(name, mae(y_test, y_pred), rmse(y_test, y_pred)))
        fitted[name] = model

    return results, fitted


def train_deep_learning_models(df: pd.DataFrame, random_state: int = 42) -> Tuple[List[ModelResult], Dict[str, object]]:
    """
    Train deep learning models with GPU acceleration.
    """
    print("🚀 Training deep learning models with GPU acceleration...")
    
    # Ensure labels
    if COL_FUEL_RATE_ML_S not in df.columns:
        df = derive_fuel_rate(df)
    
    # Create advanced features
    df_advanced = create_advanced_features(df)
    
    # Select feature columns (exclude target and non-feature columns)
    exclude_cols = [COL_FUEL_RATE_ML_S, 'time', 'trip_id', 'source_file', 'received_at', 'cloud_event_id']
    feat_cols = [c for c in df_advanced.columns if c not in exclude_cols and df_advanced[c].dtype in ['float64', 'int64']]
    
    # Remove columns with too many NaN values
    feat_cols = [c for c in feat_cols if df_advanced[c].isna().sum() < len(df_advanced) * 0.5]
    
    print(f"   Using {len(feat_cols)} features for deep learning")
    
    # Prepare data
    X = df_advanced[feat_cols].fillna(0.0).values
    y = df_advanced[COL_FUEL_RATE_ML_S].values
    
    # Remove rows with NaN targets
    valid_mask = ~np.isnan(y)
    X = X[valid_mask]
    y = y[valid_mask]
    
    print(f"   Training with {len(X):,} samples")
    
    results = []
    models = {}
    
    # Define deep learning models
    deep_models = {
        'lstm': FuelConsumptionLSTM(input_size=len(feat_cols), hidden_size=128, num_layers=3),
        'cnn': FuelConsumptionCNN(input_size=len(feat_cols), sequence_length=10),
        'transformer': FuelConsumptionTransformer(input_size=len(feat_cols), d_model=128, nhead=8)
    }
    
    for model_name, model in deep_models.items():
        try:
            print(f"   Training {model_name.upper()}...")
            
            # Create trainer
            trainer = DeepLearningTrainer(model, learning_rate=0.001)
            
            # Prepare data
            train_loader, test_loader = trainer.prepare_data(X, y, sequence_length=10)
            
            # Train model
            history = trainer.train(train_loader, test_loader, epochs=50, patience=5)
            
            # Evaluate
            val_loss, predictions, targets = trainer.evaluate(test_loader)
            
            # Calculate metrics
            mae_score = mae(targets, predictions)
            rmse_score = rmse(targets, predictions)
            
            results.append(ModelResult(f"deep_{model_name}", mae_score, rmse_score))
            models[f"deep_{model_name}"] = trainer
            
            print(f"   ✓ {model_name.upper()}: MAE={mae_score:.2f}, RMSE={rmse_score:.2f}")
            
        except Exception as e:
            print(f"   ⚠️  Error training {model_name}: {e}")
            continue
    
    return results, models


def save_models(models: Dict[str, object], path: str) -> None:
    # Separate deep learning models from sklearn models
    sklearn_models = {}
    deep_models = {}
    
    for name, model in models.items():
        if name.startswith('deep_'):
            deep_models[name] = model
        else:
            sklearn_models[name] = model
    
    # Save sklearn models with joblib
    if sklearn_models:
        joblib.dump(sklearn_models, path)
    
    # Save deep learning models separately
    if deep_models:
        deep_path = path.replace('.joblib', '_deep.pth')
        torch.save({name: model.model.state_dict() for name, model in deep_models.items()}, deep_path)

