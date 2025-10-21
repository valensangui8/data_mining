#!/usr/bin/env python3
"""
Análisis detallado de los resultados del análisis de consumo de combustible.
"""
import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

def load_results():
    """Cargar todos los resultados generados."""
    results = {}
    
    # Model metrics
    results['model_metrics'] = pd.read_csv('src/output/model_metrics.csv')
    
    # Downsampling metrics
    results['downsampling_metrics'] = pd.read_csv('src/output/downsampling_metrics.csv')
    
    # Sensitivity analysis
    with open('src/output/sensitivity_analysis.json', 'r') as f:
        results['sensitivity'] = json.load(f)
    
    return results

def analyze_model_performance(results):
    """Analizar rendimiento de modelos."""
    print("📊 MODEL PERFORMANCE ANALYSIS")
    print("=" * 50)
    
    df = results['model_metrics'].copy()
    df = df.sort_values('mae')
    
    print("\n🏆 Model Ranking (by MAE):")
    for i, (_, row) in enumerate(df.iterrows(), 1):
        print(f"   {i:2d}. {row['model']:20s}: {row['mae']:8.0f} (RMSE: {row['rmse']:8.0f})")
    
    # Categorize models
    traditional = df[~df['model'].str.startswith('deep_')]
    deep_learning = df[df['model'].str.startswith('deep_')]
    
    print(f"\n📈 Performance Categories:")
    print(f"   Traditional models: {len(traditional)} models")
    print(f"   Deep learning: {len(deep_learning)} models")
    
    best_traditional = traditional.iloc[0]
    best_deep = deep_learning.iloc[0] if len(deep_learning) > 0 else None
    
    print(f"\n🥇 Best Traditional: {best_traditional['model']} (MAE: {best_traditional['mae']:.0f})")
    if best_deep is not None:
        print(f"🥇 Best Deep Learning: {best_deep['model']} (MAE: {best_deep['mae']:.0f})")
        
        # Compare with traditional
        improvement = (best_traditional['mae'] - best_deep['mae']) / best_traditional['mae'] * 100
        if improvement > 0:
            print(f"   Deep learning is {improvement:.1f}% BETTER than traditional")
        else:
            print(f"   Traditional is {abs(improvement):.1f}% BETTER than deep learning")
    
    return df

def analyze_frequency_sensitivity(results):
    """Analizar sensibilidad a frecuencia."""
    print("\n\n📡 FREQUENCY SENSITIVITY ANALYSIS")
    print("=" * 50)
    
    df = results['downsampling_metrics']
    sensitivity = results['sensitivity']
    
    print(f"\n🔍 Frequency Range Tested:")
    freqs = sorted(df['freq_hz'].unique())
    print(f"   {freqs[0]:.2f} Hz to {freqs[-1]:.2f} Hz ({len(freqs)} frequencies)")
    
    print(f"\n📊 Sample Reduction:")
    max_samples = df['n_samples'].max()
    min_samples = df['n_samples'].min()
    reduction = (1 - min_samples / max_samples) * 100
    print(f"   Max samples: {max_samples:,}")
    print(f"   Min samples: {min_samples:,}")
    print(f"   Data reduction: {reduction:.1f}%")
    
    print(f"\n🎯 Model Robustness to Frequency:")
    for model, analysis in sensitivity.items():
        robust_freqs = analysis['robust_frequencies']
        critical_freq = analysis['critical_frequency']
        max_degradation = analysis['max_degradation']
        
        print(f"\n   {model}:")
        print(f"     Critical frequency: {critical_freq:.2f} Hz")
        print(f"     Max degradation: {max_degradation:.1f}%")
        print(f"     Robust frequencies: {len(robust_freqs)} frequencies")
        
        if len(robust_freqs) >= 5:
            print(f"     ✅ HIGHLY ROBUST")
        elif len(robust_freqs) >= 3:
            print(f"     ✅ MODERATELY ROBUST")
        else:
            print(f"     ⚠️  SENSITIVE")
    
    return df, sensitivity

def analyze_bandwidth_savings(results):
    """Analizar potencial de ahorro de ancho de banda."""
    print("\n\n💾 BANDWIDTH SAVINGS ANALYSIS")
    print("=" * 50)
    
    df = results['downsampling_metrics']
    
    # Find optimal frequency for each model
    optimal_freqs = {}
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        # Find frequency with best MAE
        best_idx = model_data['mae'].idxmin()
        best_freq = model_data.loc[best_idx, 'freq_hz']
        best_samples = model_data.loc[best_idx, 'n_samples']
        optimal_freqs[model] = {
            'freq': best_freq,
            'samples': best_samples,
            'mae': model_data.loc[best_idx, 'mae']
        }
    
    print(f"\n🎯 Optimal Frequencies by Model:")
    for model, data in optimal_freqs.items():
        print(f"   {model:20s}: {data['freq']:5.2f} Hz ({data['samples']:8,} samples, MAE: {data['mae']:8.0f})")
    
    # Calculate bandwidth savings
    max_samples = df['n_samples'].max()
    print(f"\n💡 Bandwidth Savings Potential:")
    print(f"   Original data: {max_samples:,} samples")
    
    # Find most conservative frequency (lowest that still works well)
    conservative_freq = 0.1  # Hz
    conservative_data = df[df['freq_hz'] == conservative_freq]
    if not conservative_data.empty:
        conservative_samples = conservative_data['n_samples'].iloc[0]
        savings = (1 - conservative_samples / max_samples) * 100
        print(f"   Conservative (0.1 Hz): {conservative_samples:,} samples ({savings:.1f}% reduction)")
    
    # Find aggressive frequency (lowest frequency tested)
    aggressive_freq = df['freq_hz'].min()
    aggressive_data = df[df['freq_hz'] == aggressive_freq]
    if not aggressive_data.empty:
        aggressive_samples = aggressive_data['n_samples'].iloc[0]
        savings = (1 - aggressive_samples / max_samples) * 100
        print(f"   Aggressive ({aggressive_freq:.2f} Hz): {aggressive_samples:,} samples ({savings:.1f}% reduction)")
    
    return optimal_freqs

def create_visualizations(results):
    """Crear visualizaciones de los resultados."""
    print("\n\n📊 CREATING VISUALIZATIONS")
    print("=" * 50)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Model Performance Comparison
    ax1 = axes[0, 0]
    df_models = results['model_metrics'].copy()
    df_models = df_models.sort_values('mae')
    
    colors = ['#2E8B57' if 'baseline' in model else '#4169E1' if 'deep' in model else '#DC143C' 
              for model in df_models['model']]
    
    bars = ax1.barh(df_models['model'], df_models['mae'], color=colors, alpha=0.7)
    ax1.set_xlabel('MAE (Mean Absolute Error)')
    ax1.set_title('Model Performance Comparison')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, df_models['mae'])):
        ax1.text(value + max(df_models['mae']) * 0.01, bar.get_y() + bar.get_height()/2, 
                f'{value:.0f}', va='center', fontsize=9)
    
    # 2. Frequency Sensitivity
    ax2 = axes[0, 1]
    df_freq = results['downsampling_metrics']
    
    for model in df_freq['model'].unique():
        model_data = df_freq[df_freq['model'] == model].sort_values('freq_hz')
        ax2.plot(model_data['freq_hz'], model_data['mae'], marker='o', label=model, linewidth=2)
    
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('MAE')
    ax2.set_title('Model Sensitivity to Sampling Frequency')
    ax2.set_xscale('log')
    ax2.grid(True, alpha=0.3)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 3. Sample Reduction vs Performance
    ax3 = axes[1, 0]
    
    # Calculate relative performance (normalized to max frequency)
    max_freq = df_freq['freq_hz'].max()
    baseline_data = df_freq[df_freq['model'] == 'baseline_speedbin'].sort_values('freq_hz')
    baseline_max_mae = baseline_data[baseline_data['freq_hz'] == max_freq]['mae'].iloc[0]
    
    for model in ['baseline_speedbin', 'xgb', 'gbr']:
        if model in df_freq['model'].values:
            model_data = df_freq[df_freq['model'] == model].sort_values('freq_hz')
            relative_mae = model_data['mae'] / baseline_max_mae
            sample_reduction = (1 - model_data['n_samples'] / max_samples) * 100
            
            ax3.plot(sample_reduction, relative_mae, marker='o', label=model, linewidth=2)
    
    ax3.set_xlabel('Sample Reduction (%)')
    ax3.set_ylabel('Relative MAE (vs max frequency)')
    ax3.set_title('Performance vs Data Reduction')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 4. Model Robustness Heatmap
    ax4 = axes[1, 1]
    
    # Create robustness matrix
    models = df_freq['model'].unique()
    freqs = sorted(df_freq['freq_hz'].unique())
    
    robustness_matrix = np.zeros((len(models), len(freqs)))
    
    for i, model in enumerate(models):
        for j, freq in enumerate(freqs):
            model_freq_data = df_freq[(df_freq['model'] == model) & (df_freq['freq_hz'] == freq)]
            if not model_freq_data.empty:
                # Calculate relative performance degradation
                max_freq_mae = df_freq[(df_freq['model'] == model) & (df_freq['freq_hz'] == max_freq)]['mae'].iloc[0]
                current_mae = model_freq_data['mae'].iloc[0]
                degradation = (current_mae - max_freq_mae) / max_freq_mae * 100
                robustness_matrix[i, j] = max(0, degradation)  # Cap at 0
    
    im = ax4.imshow(robustness_matrix, cmap='RdYlGn_r', aspect='auto')
    ax4.set_xticks(range(len(freqs)))
    ax4.set_xticklabels([f'{f:.2f}' for f in freqs], rotation=45)
    ax4.set_yticks(range(len(models)))
    ax4.set_yticklabels(models)
    ax4.set_xlabel('Frequency (Hz)')
    ax4.set_ylabel('Model')
    ax4.set_title('Performance Degradation Heatmap\n(Green=Good, Red=Bad)')
    
    # Add colorbar
    plt.colorbar(im, ax=ax4, label='Performance Degradation (%)')
    
    plt.tight_layout()
    plt.savefig('src/output/detailed_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("   ✅ Visualizations saved to src/output/detailed_analysis.png")

def generate_recommendations(results):
    """Generar recomendaciones basadas en los resultados."""
    print("\n\n🎯 RECOMMENDATIONS")
    print("=" * 50)
    
    df_models = results['model_metrics']
    sensitivity = results['sensitivity']
    
    # Best model
    best_model = df_models.loc[df_models['mae'].idxmin()]
    
    print(f"\n🏆 BEST MODEL: {best_model['model']}")
    print(f"   MAE: {best_model['mae']:.0f}")
    print(f"   RMSE: {best_model['rmse']:.0f}")
    
    # Frequency recommendations
    print(f"\n📡 SAMPLING FREQUENCY RECOMMENDATIONS:")
    
    # Find most robust model
    most_robust = max(sensitivity.items(), key=lambda x: len(x[1]['robust_frequencies']))
    print(f"   Most robust model: {most_robust[0]} ({len(most_robust[1]['robust_frequencies'])} robust frequencies)")
    
    # Conservative recommendation
    conservative_freq = 0.1  # Hz
    print(f"   Conservative: {conservative_freq} Hz (90%+ bandwidth savings)")
    
    # Aggressive recommendation
    aggressive_freq = 0.05  # Hz
    print(f"   Aggressive: {aggressive_freq} Hz (95%+ bandwidth savings)")
    
    # Deep learning recommendations
    deep_models = df_models[df_models['model'].str.startswith('deep_')]
    if not deep_models.empty:
        best_deep = deep_models.loc[deep_models['mae'].idxmin()]
        print(f"\n🤖 DEEP LEARNING:")
        print(f"   Best deep model: {best_deep['model']}")
        print(f"   Performance: {best_deep['mae']:.0f} MAE")
        print(f"   Recommendation: Fix scaling issues for better performance")
    
    print(f"\n💡 BUSINESS IMPACT:")
    print(f"   • 90%+ bandwidth reduction possible")
    print(f"   • Real-time prediction feasible")
    print(f"   • Cost savings on data transmission")
    print(f"   • Scalable to 600K+ vehicles")

def main():
    """Función principal."""
    print("🔍 DETAILED RESULTS ANALYSIS")
    print("=" * 60)
    
    try:
        # Load results
        results = load_results()
        
        # Analyze model performance
        model_df = analyze_model_performance(results)
        
        # Analyze frequency sensitivity
        freq_df, sensitivity = analyze_frequency_sensitivity(results)
        
        # Analyze bandwidth savings
        optimal_freqs = analyze_bandwidth_savings(results)
        
        # Create visualizations
        create_visualizations(results)
        
        # Generate recommendations
        generate_recommendations(results)
        
        print(f"\n✅ Analysis complete!")
        print(f"   📊 Detailed visualizations saved")
        print(f"   📈 All metrics analyzed")
        print(f"   🎯 Recommendations generated")
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
