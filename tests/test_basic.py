"""
Basic tests for survival analysis implementation.
"""
import pytest
import numpy as np
import torch
import pandas as pd
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.dataset import SyntheticSurvivalDataset, SurvivalDataset
from src.models.survival_models import CoxProportionalHazards, DeepSurvModel
from src.metrics.evaluation import SurvivalMetrics
from src.utils.device import set_seed, get_device
from src.utils.config import Config


class TestSyntheticDataset:
    """Test synthetic dataset generation."""
    
    def test_dataset_generation(self):
        """Test basic dataset generation."""
        dataset = SyntheticSurvivalDataset(n_samples=100, random_seed=42)
        data = dataset.generate_dataset()
        
        assert len(data) == 100
        assert 'survival_time' in data.columns
        assert 'event' in data.columns
        assert data['event'].dtype in [np.int64, np.int32]
        assert data['survival_time'].min() > 0
        
    def test_dataset_features(self):
        """Test that dataset has expected features."""
        dataset = SyntheticSurvivalDataset(n_samples=50, random_seed=42)
        data = dataset.generate_dataset()
        
        expected_features = ['age', 'gender', 'diabetes', 'hypertension', 
                           'heart_disease', 'cancer_stage', 'bmi', 
                           'creatinine', 'hemoglobin', 'albumin', 
                           'treatment_type', 'surgery']
        
        for feature in expected_features:
            assert feature in data.columns
            
    def test_survival_dataset(self):
        """Test PyTorch dataset wrapper."""
        dataset = SyntheticSurvivalDataset(n_samples=50, random_seed=42)
        data = dataset.generate_dataset()
        
        feature_cols = [col for col in data.columns if col not in ['survival_time', 'event']]
        survival_dataset = SurvivalDataset(data, feature_cols, 'survival_time', 'event')
        
        assert len(survival_dataset) == 50
        
        # Test getting an item
        item = survival_dataset[0]
        assert 'features' in item
        assert 'duration' in item
        assert 'event' in item
        assert isinstance(item['features'], torch.Tensor)
        assert isinstance(item['duration'], torch.Tensor)
        assert isinstance(item['event'], torch.Tensor)


class TestModels:
    """Test model implementations."""
    
    def test_cox_model(self):
        """Test Cox Proportional Hazards model."""
        # Generate test data
        dataset = SyntheticSurvivalDataset(n_samples=100, random_seed=42)
        data = dataset.generate_dataset()
        
        feature_cols = [col for col in data.columns if col not in ['survival_time', 'event']]
        X = data[feature_cols].values
        durations = data['survival_time'].values
        events = data['event'].values
        
        # Test model
        model = CoxProportionalHazards()
        model.fit(torch.FloatTensor(X), torch.FloatTensor(durations), torch.FloatTensor(events))
        
        assert model.fitted == True
        
        # Test prediction
        predictions = model.predict_partial_hazard(torch.FloatTensor(X))
        assert len(predictions) == len(X)
        
    def test_deepsurv_model(self):
        """Test DeepSurv model."""
        model = DeepSurvModel(input_dim=10, hidden_dim=32, num_layers=2)
        
        # Test forward pass
        x = torch.randn(5, 10)
        output = model(x)
        
        assert output.shape == (5,)
        assert isinstance(output, torch.Tensor)
        
        # Test hazard prediction
        hazard = model.predict_hazard(x)
        assert hazard.shape == (5,)
        assert torch.all(hazard > 0)


class TestMetrics:
    """Test evaluation metrics."""
    
    def test_concordance_index(self):
        """Test C-index calculation."""
        metrics = SurvivalMetrics()
        
        # Create test data
        durations = np.array([10, 20, 30, 40, 50])
        predictions = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        events = np.array([1, 1, 0, 1, 0])
        
        c_index = metrics.concordance_index(durations, predictions, events)
        
        assert 0 <= c_index <= 1
        assert isinstance(c_index, float)
        
    def test_time_dependent_auc(self):
        """Test time-dependent AUC calculation."""
        metrics = SurvivalMetrics()
        
        # Create test data
        durations = np.random.exponential(100, 100)
        predictions = np.random.uniform(0, 1, 100)
        events = np.random.choice([0, 1], 100, p=[0.3, 0.7])
        
        auc_scores = metrics.time_dependent_auc(durations, events, predictions)
        
        assert isinstance(auc_scores, dict)
        for time_point, auc in auc_scores.items():
            assert 0 <= auc <= 1


class TestUtils:
    """Test utility functions."""
    
    def test_seed_setting(self):
        """Test random seed setting."""
        set_seed(42)
        
        # Generate some random numbers
        np_rand1 = np.random.random()
        torch_rand1 = torch.rand(1).item()
        
        set_seed(42)
        np_rand2 = np.random.random()
        torch_rand2 = torch.rand(1).item()
        
        assert np_rand1 == np_rand2
        assert torch_rand1 == torch_rand2
        
    def test_device_detection(self):
        """Test device detection."""
        device = get_device("auto")
        assert isinstance(device, torch.device)
        
        cpu_device = get_device("cpu")
        assert cpu_device.type == "cpu"
        
    def test_config(self):
        """Test configuration management."""
        config = Config()
        
        assert hasattr(config, 'data')
        assert hasattr(config, 'model')
        assert hasattr(config, 'training')
        assert hasattr(config, 'evaluation')
        
        # Test device auto-detection
        assert config.training.device in ['cpu', 'cuda', 'mps']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
