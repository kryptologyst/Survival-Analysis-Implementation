#!/usr/bin/env python3
"""
Simple test to verify the survival analysis implementation works.
"""
import os
import sys
import numpy as np
import pandas as pd

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

try:
    # Test basic imports
    print("Testing imports...")
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    
    import lifelines
    print(f"✓ Lifelines {lifelines.__version__}")
    
    import sklearn
    print(f"✓ Scikit-learn {sklearn.__version__}")
    
    import matplotlib
    print(f"✓ Matplotlib {matplotlib.__version__}")
    
    # Test our modules
    print("\nTesting our modules...")
    from src.data.dataset import SyntheticSurvivalDataset
    print("✓ SyntheticSurvivalDataset imported")
    
    from src.models.survival_models import CoxProportionalHazards
    print("✓ CoxProportionalHazards imported")
    
    from src.metrics.evaluation import SurvivalMetrics
    print("✓ SurvivalMetrics imported")
    
    from src.utils.device import set_seed, get_device
    print("✓ Device utilities imported")
    
    # Test basic functionality
    print("\nTesting basic functionality...")
    
    # Generate synthetic data
    dataset = SyntheticSurvivalDataset(n_samples=100, random_seed=42)
    data = dataset.generate_dataset()
    print(f"✓ Generated dataset with {len(data)} samples")
    
    # Test Cox model
    feature_cols = [col for col in data.columns if col not in ['survival_time', 'event']]
    X = data[feature_cols].values
    durations = data['survival_time'].values
    events = data['event'].values
    
    cox_model = CoxProportionalHazards()
    cox_model.fit(torch.FloatTensor(X), torch.FloatTensor(durations), torch.FloatTensor(events))
    print("✓ Cox model trained successfully")
    
    # Test predictions
    predictions = cox_model.predict_partial_hazard(torch.FloatTensor(X))
    print(f"✓ Generated predictions for {len(predictions)} samples")
    
    # Test metrics
    metrics = SurvivalMetrics()
    c_index = metrics.concordance_index(durations, predictions.numpy(), events)
    print(f"✓ Calculated C-index: {c_index:.4f}")
    
    print("\n" + "="*50)
    print("✅ ALL TESTS PASSED SUCCESSFULLY!")
    print("="*50)
    print("The survival analysis implementation is working correctly.")
    print("You can now:")
    print("1. Run: python scripts/train.py --model cox_ph")
    print("2. Run: streamlit run demo/app.py")
    print("3. Run: python scripts/demo.py")
    print("="*50)
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("\nPlease install required dependencies:")
    print("pip install -r requirements.txt")
    sys.exit(1)
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
