"""
Utility functions for reproducibility and device management.
"""
import random
import numpy as np
import torch
from typing import Optional, Union


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: Union[str, torch.device] = "auto") -> torch.device:
    """
    Get the appropriate device for computation.
    
    Args:
        device: Device specification ("auto", "cpu", "cuda", "mps")
        
    Returns:
        torch.device: The device to use
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def move_to_device(data: Union[torch.Tensor, dict, list], device: torch.device) -> Union[torch.Tensor, dict, list]:
    """
    Move data to the specified device.
    
    Args:
        data: Data to move (tensor, dict, or list)
        device: Target device
        
    Returns:
        Data moved to the target device
    """
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_device(item, device) for item in data]
    else:
        return data


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(num: Union[int, float]) -> str:
    """
    Format numbers for display.
    
    Args:
        num: Number to format
        
    Returns:
        Formatted string
    """
    if isinstance(num, int):
        return f"{num:,}"
    elif isinstance(num, float):
        if abs(num) < 0.001:
            return f"{num:.2e}"
        elif abs(num) < 1:
            return f"{num:.4f}"
        else:
            return f"{num:.3f}"
    else:
        return str(num)
