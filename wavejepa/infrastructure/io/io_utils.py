"""I/O utilities for checkpoints and serialization."""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict

import torch


logger = logging.getLogger(__name__)


def save_checkpoint(data: Dict[str, Any], filepath: str) -> None:
    """Save checkpoint to file.
    
    Args:
        data: Checkpoint data dictionary
        filepath: Path to save checkpoint
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(data, filepath)
    logger.info(f"Checkpoint saved: {filepath}")


def load_checkpoint(filepath: str, device: str = "cpu") -> Dict[str, Any]:
    """Load checkpoint from file.
    
    Args:
        filepath: Path to checkpoint file
        device: Device to load tensors to
        
    Returns:
        Loaded checkpoint data
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    data = torch.load(filepath, map_location=device)
    logger.info(f"Checkpoint loaded: {filepath}")
    
    return data


def save_pickle(obj: Any, filepath: str) -> None:
    """Save object using pickle.
    
    Args:
        obj: Object to save
        filepath: Path to save file
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    
    logger.info(f"Object saved: {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load object using pickle.
    
    Args:
        filepath: Path to pickle file
        
    Returns:
        Loaded object
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Pickle file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    
    logger.info(f"Object loaded: {filepath}")
    
    return obj
