"""
Configuration management for survival analysis project.
"""
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from omegaconf import OmegaConf
import yaml
import os


@dataclass
class DataConfig:
    """Data configuration."""
    dataset_name: str = "synthetic_survival"
    data_path: str = "data/"
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42
    patient_level_split: bool = True
    min_followup_days: int = 30
    max_followup_days: int = 3650  # 10 years


@dataclass
class ModelConfig:
    """Model configuration."""
    model_type: str = "cox_ph"  # cox_ph, deepsurv, deephit
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 32
    num_epochs: int = 100
    early_stopping_patience: int = 10
    weight_decay: float = 1e-4


@dataclass
class TrainingConfig:
    """Training configuration."""
    device: str = "auto"  # auto, cpu, cuda, mps
    num_workers: int = 4
    pin_memory: bool = True
    gradient_clip_norm: Optional[float] = 1.0
    log_interval: int = 10
    save_interval: int = 10
    checkpoint_dir: str = "checkpoints/"


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    metrics: list = field(default_factory=lambda: [
        "c_index", "integrated_brier_score", "calibration_slope", 
        "calibration_intercept", "time_dependent_auc"
    ])
    time_points: list = field(default_factory=lambda: [30, 90, 180, 365, 730])
    bootstrap_samples: int = 1000
    confidence_level: float = 0.95


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    
    def __post_init__(self):
        """Post-initialization processing."""
        # Auto-detect device
        if self.training.device == "auto":
            import torch
            if torch.cuda.is_available():
                self.training.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.training.device = "mps"
            else:
                self.training.device = "cpu"


def load_config(config_path: str) -> Config:
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        cfg_dict = OmegaConf.load(config_path)
        return OmegaConf.structured(Config(**cfg_dict))
    else:
        return Config()


def save_config(config: Config, config_path: str) -> None:
    """Save configuration to YAML file."""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        yaml.dump(OmegaConf.to_yaml(config), f, default_flow_style=False)


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()
