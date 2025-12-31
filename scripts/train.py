#!/usr/bin/env python3
"""
Main training script for survival analysis.
"""
import sys
import os
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.config import Config, load_config
from src.train.trainer import SurvivalTrainer


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train survival analysis models")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--model", type=str, default="cox_ph", 
                       choices=["cox_ph", "deepsurv", "deephit"],
                       help="Model type to train")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        config = Config()
        
    # Override with command line arguments
    config.model.model_type = args.model
    config.model.num_epochs = args.epochs
    config.model.batch_size = args.batch_size
    config.model.learning_rate = args.lr
    config.data.random_seed = args.seed
    
    # Create trainer and train
    trainer = SurvivalTrainer(config)
    results = trainer.train()
    
    # Print results
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"Model: {config.model.model_type}")
    print(f"Final Test C-index: {results['test_metrics']['c_index']:.4f}")
    print(f"Calibration Slope: {results['test_metrics']['calibration_slope']:.4f}")
    print(f"Calibration Intercept: {results['test_metrics']['calibration_intercept']:.4f}")
    
    if 'integrated_brier_score' in results['test_metrics']:
        print(f"Integrated Brier Score: {results['test_metrics']['integrated_brier_score']:.4f}")
    
    print("\nTime-dependent AUC:")
    for time_point, auc in results['test_metrics']['time_dependent_auc'].items():
        print(f"  t={time_point:3.0f} days: {auc:.4f}")
    
    print("="*60)
    print("Check 'assets/' directory for training plots")
    print("Check 'checkpoints/' directory for saved models")
    print("="*60)


if __name__ == "__main__":
    main()
