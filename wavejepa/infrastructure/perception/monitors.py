"""Monitoring heads for auxiliary predictions."""

import logging
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Monitors(nn.Module):
    """Auxiliary monitoring heads for health, ammo, and enemy presence."""
    
    def __init__(self, latent_channels: int):
        super().__init__()
        self.latent_channels = latent_channels
        
        # Health prediction head
        self.health_head = self._build_mlp(latent_channels, 1)
        
        # Ammo prediction head  
        self.ammo_head = self._build_mlp(latent_channels, 1)
        
        # Enemy presence detection head (binary classification)
        self.enemy_head = self._build_mlp(latent_channels, 1)
        
        logger.info(f"Monitors initialized with {latent_channels} input channels")
    
    def _build_mlp(self, input_dim: int, output_dim: int) -> nn.Module:
        """Build MLP for monitoring head."""
        return nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    
    def forward(self, latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            latent: Latent grid of shape (C, H, W) or (B, C, H, W)
            
        Returns:
            Dictionary with monitoring predictions
        """
        # Global average pooling to get feature vector
        if latent.dim() == 4:  # Batch mode
            x = latent.mean(dim=[2, 3])  # (B, C)
        elif latent.dim() == 3:  # Single sample
            x = latent.mean(dim=[1, 2])  # (C,)
        else:
            raise ValueError(f"Expected 3D or 4D latent tensor, got {latent.dim()}D")
        
        # Apply monitoring heads
        return {
            "health_hat": self.health_head(x).squeeze(-1),
            "ammo_hat": self.ammo_head(x).squeeze(-1),
            "enemy_logit": self.enemy_head(x).squeeze(-1),
        }
    
    def compute_loss(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute monitoring loss from predictions and targets.
        
        Args:
            predictions: Dictionary with predicted values
            targets: Dictionary with target values
            
        Returns:
            Combined monitoring loss
        """
        loss = 0.0
        
        # Health loss (MSE)
        if "health" in targets and "health_hat" in predictions:
            health_loss = nn.functional.mse_loss(predictions["health_hat"], targets["health"])
            loss += health_loss
        
        # Ammo loss (MSE)
        if "ammo" in targets and "ammo_hat" in predictions:
            ammo_loss = nn.functional.mse_loss(predictions["ammo_hat"], targets["ammo"])
            loss += ammo_loss
        
        # Enemy detection loss (BCE with logits)
        if "enemy" in targets and "enemy_logit" in predictions:
            enemy_loss = nn.functional.binary_cross_entropy_with_logits(
                predictions["enemy_logit"], targets["enemy"]
            )
            loss += enemy_loss
        
        return loss


def create_monitors(latent_channels: int, device: str = "cpu") -> Monitors:
    """Factory function to create monitoring heads.
    
    Args:
        latent_channels: Number of channels in latent representation
        device: Device to place the module on
        
    Returns:
        Configured Monitors module
    """
    monitors = Monitors(latent_channels)
    monitors.to(device)
    return monitors


def extract_monitor_targets(info_batch: list) -> Dict[str, torch.Tensor]:
    """Extract monitoring targets from info batch.
    
    Args:
        info_batch: List of info dictionaries from environment steps
        
    Returns:
        Dictionary with target tensors for monitoring
    """
    if not info_batch:
        return {}
    
    # Extract health values
    health_values = []
    ammo_values = []
    enemy_labels = []
    
    for info in info_batch:
        health_values.append(info.get("health", 100.0))
        ammo_values.append(info.get("ammo", 50.0))
        
        # Simple heuristic for enemy presence: damage taken or positive reward
        damage_taken = info.get("damage_taken", 0.0)
        reward = info.get("reward", 0.0)
        enemy_present = float(damage_taken > 0 or reward > 0)
        enemy_labels.append(enemy_present)
    
    # Convert to tensors
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = {
        "health": torch.tensor(health_values, dtype=torch.float32, device=device),
        "ammo": torch.tensor(ammo_values, dtype=torch.float32, device=device), 
        "enemy": torch.tensor(enemy_labels, dtype=torch.float32, device=device),
    }
    
    return targets
