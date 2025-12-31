# Survival Analysis Implementation

A comprehensive implementation of survival analysis models for healthcare research and education.

## ⚠️ IMPORTANT DISCLAIMER

**THIS IS A RESEARCH DEMONSTRATION TOOL ONLY**

- **NOT FOR CLINICAL USE**
- **NOT FOR MEDICAL DIAGNOSIS OR TREATMENT DECISIONS**
- **NOT FOR PATIENT CARE**

This software is intended solely for research, educational, and demonstration purposes. Always consult qualified healthcare professionals for medical advice and clinical decision-making.

## Overview

This project implements state-of-the-art survival analysis models including:

- **Cox Proportional Hazards Model** - Classical statistical approach
- **DeepSurv** - Deep learning for survival analysis
- **DeepHit** - Deep learning with competing risks
- **Comprehensive Evaluation** - C-index, Integrated Brier Score, calibration metrics
- **Interactive Demo** - Streamlit web application

## Features

### Models
- Cox Proportional Hazards regression
- DeepSurv neural network
- DeepHit for competing risks
- Automatic device detection (CUDA/MPS/CPU)

### Evaluation Metrics
- Concordance Index (C-index)
- Integrated Brier Score
- Time-dependent AUC
- Calibration slope and intercept
- Kaplan-Meier survival curves

### Data Pipeline
- Synthetic medical data generation
- Patient-level data splitting
- Feature normalization
- Comprehensive data visualization

### Explainability
- Feature importance analysis
- SHAP-style explanations
- Calibration plots
- Risk stratification

## Installation

### Prerequisites
- Python 3.10+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)
- MPS (optional, for Apple Silicon)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Survival-Analysis-Implementation.git
cd Survival-Analysis-Implementation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import lifelines; print(f'Lifelines version: {lifelines.__version__}')"
```

## Quick Start

### 1. Training a Model

Train a Cox Proportional Hazards model:
```bash
python scripts/train.py --model cox_ph --epochs 100 --batch_size 32
```

Train a DeepSurv model:
```bash
python scripts/train.py --model deepsurv --epochs 50 --lr 0.001
```

### 2. Interactive Demo

Launch the Streamlit demo:
```bash
streamlit run demo/app.py
```

The demo provides:
- Interactive data exploration
- Model training with real-time progress
- Comprehensive results visualization
- Explainability analysis

### 3. Programmatic Usage

```python
from src.data.dataset import SyntheticSurvivalDataset
from src.models.survival_models import CoxProportionalHazards
from src.metrics.evaluation import SurvivalMetrics

# Generate synthetic data
dataset = SyntheticSurvivalDataset(n_samples=1000)
data = dataset.generate_dataset()

# Train Cox model
model = CoxProportionalHazards()
model.fit(data[features], data['survival_time'], data['event'])

# Evaluate
metrics = SurvivalMetrics()
results = metrics.evaluate_model(
    data['survival_time'], 
    data['event'], 
    model.predict_partial_hazard(data[features])
)

print(f"C-index: {results['c_index']:.4f}")
```

## Project Structure

```
survival_analysis_implementation/
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   └── survival_models.py    # Cox PH, DeepSurv, DeepHit
│   ├── data/                     # Data processing
│   │   └── dataset.py           # Dataset classes and loaders
│   ├── metrics/                  # Evaluation metrics
│   │   └── evaluation.py        # C-index, IBS, calibration
│   ├── utils/                    # Utilities
│   │   ├── config.py            # Configuration management
│   │   └── device.py            # Device and reproducibility
│   └── train/                    # Training
│       └── trainer.py           # Training loop and checkpointing
├── scripts/                      # Executable scripts
│   └── train.py                 # Main training script
├── demo/                         # Interactive demo
│   └── app.py                   # Streamlit application
├── configs/                      # Configuration files
├── tests/                        # Unit tests
├── assets/                       # Generated plots and results
├── checkpoints/                  # Model checkpoints
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## Configuration

The project uses a flexible configuration system:

```python
from src.utils.config import Config

config = Config()
config.model.model_type = "deepsurv"
config.model.hidden_dim = 128
config.model.num_epochs = 100
config.data.random_seed = 42
```

Key configuration options:
- **Model**: Type, architecture, hyperparameters
- **Data**: Splits, preprocessing, augmentation
- **Training**: Device, optimization, checkpointing
- **Evaluation**: Metrics, time points, bootstrap samples

## Synthetic Data

The project includes a comprehensive synthetic data generator that creates realistic medical survival data:

### Features
- **Demographics**: Age, gender
- **Comorbidities**: Diabetes, hypertension, heart disease
- **Clinical**: BMI, creatinine, hemoglobin, albumin
- **Treatment**: Treatment type, surgery
- **Cancer**: Stage information

### Survival Times
- Realistic hazard functions based on clinical factors
- Administrative censoring
- Competing risks support

## Evaluation Metrics

### Primary Metrics
- **C-index**: Concordance index for discrimination
- **Integrated Brier Score**: Overall prediction accuracy
- **Calibration**: Slope and intercept for reliability

### Time-dependent Metrics
- **Time-dependent AUC**: Discrimination over time
- **Brier Score**: Prediction accuracy at specific time points

### Visualization
- Kaplan-Meier survival curves
- Calibration plots
- Risk stratification
- Training progress

## Model Comparison

| Model | Pros | Cons | Best For |
|-------|------|------|----------|
| Cox PH | Interpretable, robust, fast | Linear assumptions | Clinical interpretation |
| DeepSurv | Non-linear, flexible | Black box, requires more data | Complex interactions |
| DeepHit | Competing risks | Complex, computationally intensive | Multiple outcomes |

## Advanced Features

### Reproducibility
- Deterministic seeding for all random operations
- Device-agnostic training (CUDA/MPS/CPU)
- Comprehensive logging and checkpointing

### Scalability
- Efficient data loading with PyTorch DataLoader
- Gradient accumulation for large batches
- Mixed precision training support

### Monitoring
- Real-time training progress
- Validation metrics tracking
- Early stopping with patience

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt
pip install black ruff pytest

# Format code
black src/ scripts/ demo/

# Lint code
ruff check src/ scripts/ demo/

# Run tests
pytest tests/
```

## Testing

Run the test suite:
```bash
pytest tests/ -v
```

Key test categories:
- Model functionality
- Data pipeline
- Evaluation metrics
- Configuration management

## Performance Benchmarks

Typical performance on synthetic data (1000 samples):

| Model | Training Time | C-index | Calibration Slope |
|-------|---------------|---------|-------------------|
| Cox PH | < 1s | 0.75-0.85 | 0.9-1.1 |
| DeepSurv | 10-30s | 0.80-0.90 | 0.8-1.2 |

*Results may vary based on data characteristics and hyperparameters*

## Troubleshooting

### Common Issues

1. **CUDA out of memory**
   - Reduce batch size
   - Use CPU training: `--device cpu`

2. **Import errors**
   - Ensure all dependencies are installed
   - Check Python version (3.10+)

3. **Poor model performance**
   - Increase training epochs
   - Adjust learning rate
   - Check data quality

### Getting Help

- Check the [Issues](https://github.com/kryptologyst/Survival-Analysis-Implementation/issues) page
- Review the documentation
- Run the demo application for interactive exploration

## Citation

If you use this code in your research, please cite:

```bibtex
@software{survival_analysis_implementation,
  title={Survival Analysis Implementation},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Survival-Analysis-Implementation}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Lifelines](https://lifelines.readthedocs.io/) for survival analysis tools
- [PyTorch](https://pytorch.org/) for deep learning framework
- [Streamlit](https://streamlit.io/) for interactive demos
- The healthcare AI research community

---

**Remember: This is a research tool only. NOT FOR CLINICAL USE.**
# Survival-Analysis-Implementation
