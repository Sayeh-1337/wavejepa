"""Monitoring heads for auxiliary predictions."""

import logging
from typing import Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class Monitors(nn.Module):
    """Auxiliary monitoring heads for health, ammo, enemy presence, and optional heatmaps."""
    
    def __init__(
        self, 
        latent_channels: int,
        hidden_dim: int = 64,
        enable_heatmap: bool = False,
        heatmap_resolution: int = 32,
        grid_channels: Optional[int] = None,
        predict_health: bool = True,
        predict_ammo: bool = True,
        predict_enemy: bool = True
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.hidden_dim = hidden_dim
        self.enable_heatmap = enable_heatmap
        self.heatmap_resolution = heatmap_resolution
        self.grid_channels = grid_channels or latent_channels
        self.predict_health = predict_health
        self.predict_ammo = predict_ammo
        self.predict_enemy = predict_enemy
        
        # Health prediction head
        if predict_health:
            self.health_head = self._build_mlp(latent_channels, 1)
        
        # Ammo prediction head  
        if predict_ammo:
            self.ammo_head = self._build_mlp(latent_channels, 1)
        
        # Enemy presence detection head (binary classification)
        if predict_enemy:
            self.enemy_head = self._build_mlp(latent_channels, 1)
        
        # Optional enemy heatmap head
        if enable_heatmap:
            self.heatmap_head = nn.Sequential(
                nn.Conv2d(latent_channels, hidden_dim, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(hidden_dim // 2, 1, 1),  # Output single channel heatmap
                nn.Sigmoid()  # Normalize to [0,1]
            )
        
        logger.info(
            f"Monitors initialized: channels={latent_channels}, hidden_dim={hidden_dim}, "
            f"heatmap={enable_heatmap}"
        )
    
    def _build_mlp(self, input_dim: int, output_dim: int) -> nn.Module:
        """Build MLP for monitoring head."""
        return nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, output_dim)
        )
    
    def forward(self, latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            latent: Latent grid of shape (C, H, W) or (B, C, H, W)
            
        Returns:
            Dictionary with monitoring predictions
        """
        # Global average pooling to get feature vector for scalar predictions
        if latent.dim() == 4:  # Batch mode
            x = latent.mean(dim=[2, 3])  # (B, C)
        elif latent.dim() == 3:  # Single sample
            x = latent.mean(dim=[1, 2])  # (C,)
            latent = latent.unsqueeze(0)  # Add batch dim for heatmap
        else:
            raise ValueError(f"Expected 3D or 4D latent tensor, got {latent.dim()}D")
        
        # Apply monitoring heads
        outputs = {}
        
        if self.predict_health:
            outputs["health_hat"] = self.health_head(x).squeeze(-1)
            outputs["health_logit"] = self.health_head(x)  # Keep original shape for compatibility
            
        if self.predict_ammo:
            outputs["ammo_hat"] = self.ammo_head(x).squeeze(-1)
            outputs["ammo_logit"] = self.ammo_head(x)  # Keep original shape for compatibility
            
        if self.predict_enemy:
            outputs["enemy_logit"] = self.enemy_head(x)  # Keep original shape for compatibility
        
        # Add heatmap if enabled
        if self.enable_heatmap:
            heatmap = self.heatmap_head(latent)  # (B, 1, H, W)
            
            # Resize to target resolution if needed
            if heatmap.shape[-1] != self.heatmap_resolution:
                heatmap = nn.functional.interpolate(
                    heatmap, 
                    size=(self.heatmap_resolution, self.heatmap_resolution),
                    mode='bilinear',
                    align_corners=False
                )
            
            outputs["enemy_heatmap"] = heatmap.squeeze(1)  # (B, H, W)
        
        return outputs
    
    def compute_loss(self, latent: torch.Tensor, targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute monitoring loss from latent representation and targets.
        
        Args:
            latent: Latent representation tensor
            targets: Dictionary with target values
            
        Returns:
            Combined monitoring loss
        """
        # Get predictions first
        predictions = self(latent)
        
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
            # Ensure target has the same shape as prediction
            target_enemy = targets["enemy"].unsqueeze(-1) if targets["enemy"].dim() == 1 else targets["enemy"]
            enemy_loss = nn.functional.binary_cross_entropy_with_logits(
                predictions["enemy_logit"], target_enemy
            )
            loss += enemy_loss
        
        # Heatmap loss (if available)
        if "enemy_heatmap_target" in targets and "enemy_heatmap" in predictions:
            heatmap_loss = nn.functional.mse_loss(
                predictions["enemy_heatmap"], targets["enemy_heatmap_target"]
            )
            loss += 0.1 * heatmap_loss  # Lower weight for heatmap loss
        
        return loss


def create_monitors(
    latent_channels: int, 
    device: str = "cpu",
    hidden_dim: int = 64,
    enable_heatmap: bool = False,
    heatmap_resolution: int = 32
) -> Monitors:
    """Factory function to create monitoring heads.
    
    Args:
        latent_channels: Number of channels in latent representation
        hidden_dim: Hidden dimension for monitor MLPs
        enable_heatmap: Whether to enable enemy heatmap prediction
        heatmap_resolution: Resolution of heatmap output
        device: Device to place the module on
        
    Returns:
        Configured Monitors module
    """
    monitors = Monitors(
        latent_channels=latent_channels,
        hidden_dim=hidden_dim,
        enable_heatmap=enable_heatmap,
        heatmap_resolution=heatmap_resolution
    )
    monitors.to(device)
    return monitors


def extract_monitor_targets(info_batch: list, enable_heatmap: bool = False) -> Dict[str, torch.Tensor]:
    """Extract monitoring targets from info batch.
    
    Args:
        info_batch: List of info dictionaries from environment steps
        enable_heatmap: Whether to generate weak heatmap labels
        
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
    
    # Generate weak heatmap labels if requested
    if enable_heatmap:
        batch_size = len(info_batch)
        heatmap_size = 32  # Default heatmap resolution
        
        # Simple heuristic: center hotspot when enemy present, uniform when not
        heatmap_targets = []
        for enemy_present in enemy_labels:
            if enemy_present > 0.5:
                # Create center hotspot for enemy presence
                heatmap = torch.zeros(heatmap_size, heatmap_size)
                center = heatmap_size // 2
                radius = heatmap_size // 4
                
                y, x = torch.meshgrid(
                    torch.arange(heatmap_size, dtype=torch.float32),
                    torch.arange(heatmap_size, dtype=torch.float32),
                    indexing='ij'
                )
                dist = torch.sqrt((x - center)**2 + (y - center)**2)
                heatmap = torch.exp(-dist / radius)  # Gaussian-like hotspot
                heatmap = heatmap / heatmap.max()  # Normalize
            else:
                # Uniform low activation when no enemy
                heatmap = torch.full((heatmap_size, heatmap_size), 0.1)
            
            heatmap_targets.append(heatmap)
        
        targets["enemy_heatmap_target"] = torch.stack(heatmap_targets).to(device)
    
    return targets
