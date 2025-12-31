#!/usr/bin/env python3
"""
Original survival analysis example - now modernized and enhanced.

This file demonstrates the original Kaplan-Meier and Cox Proportional Hazards
implementation using the modernized codebase.

⚠️ RESEARCH TOOL ONLY - NOT FOR CLINICAL USE
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.datasets import load_rossi

# Import our modernized modules
from src.data.dataset import SyntheticSurvivalDataset
from src.models.survival_models import CoxProportionalHazards
from src.metrics.evaluation import SurvivalMetrics
from src.utils.device import set_seed


def original_example():
    """Run the original example with lifelines."""
    print("="*60)
    print("ORIGINAL SURVIVAL ANALYSIS EXAMPLE")
    print("="*60)
    print("⚠️  RESEARCH TOOL ONLY - NOT FOR CLINICAL USE")
    print("="*60)
    
    # 1. Load sample dataset from lifelines
    print("1. Loading sample dataset...")
    df = load_rossi()
    print(f"   Dataset shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    # 2. Kaplan-Meier Estimator
    print("\n2. Fitting Kaplan-Meier estimator...")
    kmf = KaplanMeierFitter()
    kmf.fit(durations=df["week"], event_observed=df["arrest"])
    
    # Plot survival curve
    plt.figure(figsize=(10, 6))
    kmf.plot_survival_function()
    plt.title("Kaplan-Meier Survival Curve (Original Example)")
    plt.xlabel("Weeks")
    plt.ylabel("Survival Probability")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('original_kaplan_meier.png', dpi=300, bbox_inches='tight')
    print("   ✓ Survival curve saved to 'original_kaplan_meier.png'")
    
    # 3. Cox Proportional Hazards Model
    print("\n3. Fitting Cox Proportional Hazards model...")
    cph = CoxPHFitter()
    cph.fit(df, duration_col="week", event_col="arrest")
    
    print("\nCox Model Summary:")
    print("-" * 40)
    cph.print_summary()
    
    # Calculate C-index
    from lifelines.utils import concordance_index
    c_index = concordance_index(df["week"], -cph.predict_partial_hazard(df), df["arrest"])
    print(f"\nC-index: {c_index:.4f}")
    
    return df, kmf, cph


def modernized_example():
    """Run the modernized example with our enhanced codebase."""
    print("\n" + "="*60)
    print("MODERNIZED SURVIVAL ANALYSIS EXAMPLE")
    print("="*60)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # 1. Generate synthetic medical data
    print("1. Generating synthetic medical survival dataset...")
    dataset_generator = SyntheticSurvivalDataset(n_samples=1000, random_seed=42)
    medical_data = dataset_generator.generate_dataset()
    
    print(f"   Dataset shape: {medical_data.shape}")
    print(f"   Event rate: {medical_data['event'].mean():.3f}")
    print(f"   Features: {len([col for col in medical_data.columns if col not in ['survival_time', 'event']])}")
    
    # 2. Train Cox model using our implementation
    print("\n2. Training Cox model with our implementation...")
    feature_cols = [col for col in medical_data.columns if col not in ['survival_time', 'event']]
    X = medical_data[feature_cols].values
    durations = medical_data['survival_time'].values
    events = medical_data['event'].values
    
    cox_model = CoxProportionalHazards()
    cox_model.fit(X, durations, events)
    
    # 3. Evaluate with comprehensive metrics
    print("\n3. Evaluating with comprehensive metrics...")
    metrics_calculator = SurvivalMetrics()
    predictions = cox_model.predict_partial_hazard(X)
    
    metrics = metrics_calculator.evaluate_model(durations, events, predictions.numpy())
    
    print(f"   C-index: {metrics['c_index']:.4f}")
    print(f"   Calibration Slope: {metrics['calibration_slope']:.4f}")
    print(f"   Calibration Intercept: {metrics['calibration_intercept']:.4f}")
    
    # 4. Create enhanced visualizations
    print("\n4. Creating enhanced visualizations...")
    
    # Risk stratification
    risk_quartiles = np.percentile(predictions.numpy(), [25, 50, 75])
    medical_data['risk_group'] = pd.cut(predictions.numpy(), 
                                       bins=[-np.inf, risk_quartiles[0], risk_quartiles[1], 
                                            risk_quartiles[2], np.inf],
                                       labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
    
    # Plot survival curves by risk group
    plt.figure(figsize=(12, 8))
    
    for group in ['Low', 'Medium-Low', 'Medium-High', 'High']:
        group_data = medical_data[medical_data['risk_group'] == group]
        if len(group_data) > 0:
            kmf = KaplanMeierFitter()
            kmf.fit(group_data['survival_time'], group_data['event'])
            kmf.plot_survival_function(label=f'{group} Risk (n={len(group_data)})')
    
    plt.title('Kaplan-Meier Survival Curves by Risk Group (Modernized)', fontsize=14)
    plt.xlabel('Time (days)', fontsize=12)
    plt.ylabel('Survival Probability', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('modernized_survival_curves.png', dpi=300, bbox_inches='tight')
    print("   ✓ Enhanced survival curves saved to 'modernized_survival_curves.png'")
    
    return medical_data, cox_model, metrics


def main():
    """Main function demonstrating both original and modernized approaches."""
    print("SURVIVAL ANALYSIS: ORIGINAL vs MODERNIZED")
    print("="*60)
    
    try:
        # Run original example
        original_df, original_kmf, original_cph = original_example()
        
        # Run modernized example
        modern_data, modern_model, modern_metrics = modernized_example()
        
        # Comparison
        print("\n" + "="*60)
        print("COMPARISON SUMMARY")
        print("="*60)
        print("Original Example (Rossi dataset):")
        print(f"  • Sample size: {len(original_df)}")
        print(f"  • Features: {len(original_df.columns) - 2}")
        print(f"  • Event rate: {original_df['arrest'].mean():.3f}")
        
        print("\nModernized Example (Synthetic medical data):")
        print(f"  • Sample size: {len(modern_data)}")
        print(f"  • Features: {len([col for col in modern_data.columns if col not in ['survival_time', 'event']])}")
        print(f"  • Event rate: {modern_data['event'].mean():.3f}")
        print(f"  • C-index: {modern_metrics['c_index']:.4f}")
        print(f"  • Calibration Slope: {modern_metrics['calibration_slope']:.4f}")
        
        print("\n" + "="*60)
        print("✅ DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Key improvements in modernized version:")
        print("• Comprehensive synthetic medical data generation")
        print("• Advanced evaluation metrics (C-index, calibration)")
        print("• Risk stratification and visualization")
        print("• Reproducible results with seeding")
        print("• Production-ready code structure")
        print("\n⚠️  Remember: This is a research tool only!")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()