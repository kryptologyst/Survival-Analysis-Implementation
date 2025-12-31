"""
Training script for survival analysis models.
"""
import os
import time
import logging
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.config import Config
from src.utils.device import set_seed, get_device, move_to_device
from src.data.dataset import SyntheticSurvivalDataset, create_data_loaders
from src.models.survival_models import create_model, SurvivalLoss
from src.metrics.evaluation import SurvivalMetrics, plot_survival_curves, plot_calibration_curve


class SurvivalTrainer:
    """
    Trainer class for survival analysis models.
    """
    
    def __init__(self, config: Config):
        """
        Initialize trainer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.device = get_device(config.training.device)
        
        # Set random seed
        set_seed(config.data.random_seed)
        
        # Setup logging
        self.setup_logging()
        
        # Initialize metrics
        self.metrics = SurvivalMetrics(config.evaluation.time_points)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []
        
    def setup_logging(self) -> None:
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def prepare_data(self) -> Tuple[DataLoader, DataLoader, DataLoader, list]:
        """
        Prepare data loaders.
        
        Returns:
            Tuple of (train_loader, val_loader, test_loader, feature_cols)
        """
        self.logger.info("Generating synthetic survival dataset...")
        
        # Generate synthetic data
        dataset_generator = SyntheticSurvivalDataset(
            n_samples=self.config.data.n_samples if hasattr(self.config.data, 'n_samples') else 1000,
            random_seed=self.config.data.random_seed
        )
        
        data = dataset_generator.generate_dataset()
        
        # Define feature columns
        feature_cols = [col for col in data.columns if col not in ['survival_time', 'event']]
        
        self.logger.info(f"Dataset shape: {data.shape}")
        self.logger.info(f"Features: {feature_cols}")
        self.logger.info(f"Event rate: {data['event'].mean():.3f}")
        
        # Create data loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            data, self.config.data, feature_cols
        )
        
        return train_loader, val_loader, test_loader, feature_cols
        
    def create_model(self, input_dim: int) -> nn.Module:
        """
        Create model.
        
        Args:
            input_dim: Input feature dimension
            
        Returns:
            Model instance
        """
        model = create_model(
            model_type=self.config.model.model_type,
            input_dim=input_dim,
            hidden_dim=self.config.model.hidden_dim,
            num_layers=self.config.model.num_layers,
            dropout=self.config.model.dropout
        )
        
        model = model.to(self.device)
        
        self.logger.info(f"Model created: {self.config.model.model_type}")
        self.logger.info(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        return model
        
    def create_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Create optimizer."""
        return torch.optim.Adam(
            model.parameters(),
            lr=self.config.model.learning_rate,
            weight_decay=self.config.model.weight_decay
        )
        
    def train_epoch(
        self, 
        model: nn.Module, 
        train_loader: DataLoader, 
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            optimizer: Optimizer
            criterion: Loss function
            
        Returns:
            Average training loss
        """
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            # Move batch to device
            batch = move_to_device(batch, self.device)
            
            features = batch['features']
            durations = batch['duration']
            events = batch['event']
            
            # Forward pass
            optimizer.zero_grad()
            
            if self.config.model.model_type == 'cox_ph':
                # Cox PH model
                predictions = model.predict_partial_hazard(features)
                loss = criterion(predictions, durations, events)
            else:
                # Neural network models
                predictions = model(features)
                loss = criterion(predictions, durations, events)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.training.gradient_clip_norm:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 
                    self.config.training.gradient_clip_norm
                )
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
        return total_loss / num_batches
        
    def validate(
        self, 
        model: nn.Module, 
        val_loader: DataLoader, 
        criterion: nn.Module
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Validate model.
        
        Args:
            model: Model to validate
            val_loader: Validation data loader
            criterion: Loss function
            
        Returns:
            Tuple of (average_loss, metrics_dict)
        """
        model.eval()
        total_loss = 0.0
        num_batches = 0
        
        all_predictions = []
        all_durations = []
        all_events = []
        
        with torch.no_grad():
            for batch in val_loader:
                batch = move_to_device(batch, self.device)
                
                features = batch['features']
                durations = batch['duration']
                events = batch['event']
                
                if self.config.model.model_type == 'cox_ph':
                    predictions = model.predict_partial_hazard(features)
                else:
                    predictions = model(features)
                
                loss = criterion(predictions, durations, events)
                total_loss += loss.item()
                num_batches += 1
                
                # Collect predictions for metrics
                all_predictions.append(predictions.cpu().numpy())
                all_durations.append(durations.cpu().numpy())
                all_events.append(events.cpu().numpy())
        
        # Concatenate all predictions
        all_predictions = np.concatenate(all_predictions)
        all_durations = np.concatenate(all_durations)
        all_events = np.concatenate(all_events)
        
        # Calculate metrics
        metrics = self.metrics.evaluate_model(
            all_durations, all_events, all_predictions
        )
        
        return total_loss / num_batches, metrics
        
    def train(self) -> Dict[str, Any]:
        """
        Main training loop.
        
        Returns:
            Training results dictionary
        """
        self.logger.info("Starting training...")
        
        # Prepare data
        train_loader, val_loader, test_loader, feature_cols = self.prepare_data()
        
        # Create model
        model = self.create_model(len(feature_cols))
        
        # Create optimizer and loss
        optimizer = self.create_optimizer(model)
        criterion = SurvivalLoss(loss_type='cox')
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.model.num_epochs):
            start_time = time.time()
            
            # Train
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion)
            
            # Validate
            val_loss, val_metrics = self.validate(model, val_loader, criterion)
            
            # Update history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)
            
            # Logging
            epoch_time = time.time() - start_time
            self.logger.info(
                f"Epoch {epoch+1}/{self.config.model.num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                f"C-index: {val_metrics['c_index']:.4f}, Time: {epoch_time:.2f}s"
            )
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_checkpoint(model, optimizer, epoch, val_loss, is_best=True)
            else:
                patience_counter += 1
                
            if patience_counter >= self.config.model.early_stopping_patience:
                self.logger.info(f"Early stopping at epoch {epoch+1}")
                break
                
        # Final evaluation on test set
        self.logger.info("Evaluating on test set...")
        test_loss, test_metrics = self.validate(model, test_loader, criterion)
        
        # Create plots
        self.create_training_plots()
        
        return {
            'model': model,
            'test_metrics': test_metrics,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics
        }
        
    def save_checkpoint(
        self, 
        model: nn.Module, 
        optimizer: torch.optim.Optimizer, 
        epoch: int, 
        val_loss: float,
        is_best: bool = False
    ) -> None:
        """Save model checkpoint."""
        os.makedirs(self.config.training.checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        
        # Save latest
        torch.save(checkpoint, os.path.join(self.config.training.checkpoint_dir, 'latest.pth'))
        
        # Save best
        if is_best:
            torch.save(checkpoint, os.path.join(self.config.training.checkpoint_dir, 'best.pth'))
            
    def create_training_plots(self) -> None:
        """Create training plots."""
        os.makedirs('assets', exist_ok=True)
        
        # Loss curves
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(self.train_losses, label='Train Loss')
        ax.plot(self.val_losses, label='Validation Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training and Validation Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('assets/training_losses.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # C-index over time
        c_indices = [metrics['c_index'] for metrics in self.val_metrics]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(c_indices, label='Validation C-index')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('C-index')
        ax.set_title('Validation C-index Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('assets/validation_cindex.png', dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Main training function."""
    # Load configuration
    config = Config()
    
    # Create trainer
    trainer = SurvivalTrainer(config)
    
    # Train model
    results = trainer.train()
    
    # Print final results
    print("\n" + "="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Final Test C-index: {results['test_metrics']['c_index']:.4f}")
    print(f"Final Test Calibration Slope: {results['test_metrics']['calibration_slope']:.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
