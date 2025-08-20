"""Intrinsic cost functions for Doom environments."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
import numpy as np


class DoomIntrinsicCost(nn.Module):
    """Intrinsic cost function for Doom environments."""
    
    def __init__(
        self,
        w_damage: float = 5.0,
        w_ammo: float = 0.05,
        w_stall: float = 0.5,
        w_density: float = 0.2,
        w_focus: float = 0.4,
        w_align: float = 0.3,
        stall_floor: float = 0.02,
        damage_scale: float = 1.0,
        ammo_scale: float = 1.0
    ):
        super().__init__()
        self.w_damage = w_damage
        self.w_ammo = w_ammo
        self.w_stall = w_stall
        self.w_density = w_density
        self.w_focus = w_focus
        self.w_align = w_align
        self.stall_floor = stall_floor
        self.damage_scale = damage_scale
        self.ammo_scale = ammo_scale
        
        # Running statistics for normalization
        self.register_buffer('damage_mean', torch.tensor(0.0))
        self.register_buffer('damage_std', torch.tensor(1.0))
        self.register_buffer('ammo_mean', torch.tensor(0.0))
        self.register_buffer('ammo_std', torch.tensor(1.0))
        
        # Update counters
        self.register_buffer('damage_count', torch.tensor(0))
        self.register_buffer('ammo_count', torch.tensor(0))
    
    def compute_stall_cost(self, frame_delta: float) -> torch.Tensor:
        """Compute stall cost based on frame delta.

        Args:
            frame_delta: Change in position between frames

        Returns:
            Stall cost tensor
        """
        # Convert to tensor and clamp stall cost between 0 and 1
        frame_delta_tensor = torch.tensor(frame_delta, dtype=torch.float32)
        stall_cost = torch.clamp(
            (self.stall_floor - frame_delta_tensor) / self.stall_floor,
            0.0, 1.0
        )
        return stall_cost
    
    def compute_density_cost(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Compute density cost from heatmap.
        
        Args:
            heatmap: Enemy probability heatmap
            
        Returns:
            Density cost tensor
        """
        # Mean of heatmap values [0, 1]
        density = torch.mean(heatmap)
        return density
    
    def compute_focus_cost(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Compute focus cost from heatmap.
        
        Args:
            heatmap: Enemy probability heatmap
            
        Returns:
            Focus cost tensor
        """
        # Maximum value in heatmap [0, 1]
        focus = torch.max(heatmap)
        return focus
    
    def compute_align_cost(self, heatmap: torch.Tensor, screen_center: Tuple[int, int]) -> torch.Tensor:
        """Compute alignment cost from heatmap.
        
        Args:
            heatmap: Enemy probability heatmap
            screen_center: Center of screen (x, y)
            
        Returns:
            Alignment cost tensor
        """
        # Find argmax of heatmap
        flat_idx = torch.argmax(heatmap.view(-1))
        height, width = heatmap.shape[-2:]
        max_y, max_x = torch.div(flat_idx, width, rounding_mode='floor'), flat_idx % width
        
        # Convert to float coordinates
        max_x = max_x.float()
        max_y = max_y.float()
        
        # Calculate distance from center
        center_x, center_y = screen_center
        distance = torch.sqrt((max_x - center_x) ** 2 + (max_y - center_y) ** 2)
        
        # Normalize by diagonal distance
        max_distance = torch.sqrt(torch.tensor(center_x ** 2 + center_y ** 2, dtype=torch.float))
        align_cost = distance / max_distance
        
        return align_cost
    
    def update_running_stats(self, damage: float, ammo: int) -> None:
        """Update running statistics for normalization.
        
        Args:
            damage: Damage taken
            ammo: Ammo count
        """
        # Update damage statistics
        if self.damage_count == 0:
            self.damage_mean = torch.tensor(damage)
            self.damage_std = torch.tensor(0.0)
        else:
            old_mean = self.damage_mean.clone()
            self.damage_mean = (self.damage_mean * self.damage_count + damage) / (self.damage_count + 1)
            self.damage_std = torch.sqrt(
                (self.damage_std ** 2 * self.damage_count + (damage - old_mean) * (damage - self.damage_mean)) / 
                (self.damage_count + 1)
            )
        self.damage_count += 1
        
        # Update ammo statistics
        if self.ammo_count == 0:
            self.ammo_mean = torch.tensor(float(ammo))
            self.ammo_std = torch.tensor(0.0)
        else:
            old_mean = self.ammo_mean.clone()
            self.ammo_mean = (self.ammo_mean * self.ammo_count + ammo) / (self.ammo_count + 1)
            self.ammo_std = torch.sqrt(
                (self.ammo_std ** 2 * self.ammo_count + (ammo - old_mean) * (ammo - self.ammo_mean)) / 
                (self.ammo_count + 1)
            )
        self.ammo_count += 1
    
    def normalize_damage(self, damage: float) -> torch.Tensor:
        """Normalize damage using running statistics.
        
        Args:
            damage: Raw damage value
            
        Returns:
            Normalized damage tensor
        """
        if self.damage_std > 0:
            normalized = (damage - self.damage_mean) / self.damage_std
            return torch.clamp(normalized, -3.0, 3.0)  # Clip to reasonable range
        else:
            return torch.tensor(damage)
    
    def normalize_ammo(self, ammo: int) -> torch.Tensor:
        """Normalize ammo using running statistics.
        
        Args:
            ammo: Raw ammo count
            
        Returns:
            Normalized ammo tensor
        """
        if self.ammo_std > 0:
            normalized = (ammo - self.ammo_mean) / self.ammo_std
            return torch.clamp(normalized, -3.0, 3.0)  # Clip to reasonable range
        else:
            return torch.tensor(float(ammo))
    
    def compute(
        self,
        damage: float = 0.0,
        ammo: int = 50,
        frame_delta: float = 0.0,
        heatmap: Optional[torch.Tensor] = None,
        screen_center: Tuple[int, int] = (64, 36)  # Default for 128x72
    ) -> torch.Tensor:
        """Compute total intrinsic cost.
        
        Args:
            damage: Damage taken
            ammo: Current ammo count
            frame_delta: Change in position between frames
            heatmap: Enemy probability heatmap
            screen_center: Center of screen coordinates
            
        Returns:
            Total intrinsic cost tensor
        """
        # Update running statistics
        self.update_running_stats(damage, ammo)
        
        # Compute individual cost components
        damage_cost = self.normalize_damage(damage) * self.damage_scale
        ammo_cost = self.normalize_ammo(ammo) * self.ammo_scale
        stall_cost = self.compute_stall_cost(frame_delta)
        
        # Initialize heatmap-based costs
        density_cost = torch.tensor(0.0)
        focus_cost = torch.tensor(0.0)
        align_cost = torch.tensor(0.0)
        
        if heatmap is not None:
            density_cost = self.compute_density_cost(heatmap)
            focus_cost = self.compute_focus_cost(heatmap)
            align_cost = self.compute_align_cost(heatmap, screen_center)
        
        # Compute total cost
        total_cost = (
            self.w_damage * damage_cost +
            self.w_ammo * ammo_cost +
            self.w_stall * stall_cost +
            self.w_density * density_cost -
            self.w_focus * focus_cost +  # Negative because higher focus is good
            self.w_align * align_cost
        )
        
        return total_cost
    
    def compute_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Compute intrinsic cost from latent representation.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Intrinsic cost tensor
        """
        # For latent-based computation, we can use the latent features
        # This is a simplified version - in practice, you'd have a learned mapping
        
        # Use mean activation as a proxy for complexity
        complexity = torch.mean(torch.abs(latent))
        
        # Use variance as a proxy for uncertainty
        uncertainty = torch.var(latent)
        
        # Simple cost based on latent statistics
        cost = complexity + 0.1 * uncertainty
        
        return cost
    
    @property
    def is_immutable(self) -> bool:
        """Whether this cost function is immutable (no learnable parameters)."""
        return False  # This cost function has learnable parameters
    
    def get_cost_breakdown(
        self,
        damage: float = 0.0,
        ammo: int = 50,
        frame_delta: float = 0.0,
        heatmap: Optional[torch.Tensor] = None,
        screen_center: Tuple[int, int] = (64, 36)
    ) -> Dict[str, float]:
        """Get breakdown of cost components.
        
        Args:
            damage: Damage taken
            ammo: Current ammo count
            frame_delta: Change in position between frames
            heatmap: Enemy probability heatmap
            screen_center: Center of screen coordinates
            
        Returns:
            Dictionary of cost components
        """
        # Update running statistics
        self.update_running_stats(damage, ammo)
        
        # Compute individual components
        damage_cost = self.normalize_damage(damage) * self.damage_scale
        ammo_cost = self.normalize_ammo(ammo) * self.ammo_scale
        stall_cost = self.compute_stall_cost(frame_delta)
        
        density_cost = torch.tensor(0.0)
        focus_cost = torch.tensor(0.0)
        align_cost = torch.tensor(0.0)
        
        if heatmap is not None:
            density_cost = self.compute_density_cost(heatmap)
            focus_cost = self.compute_focus_cost(heatmap)
            align_cost = self.compute_align_cost(heatmap, screen_center)
        
        breakdown = {
            "damage": float(self.w_damage * damage_cost),
            "ammo": float(self.w_ammo * ammo_cost),
            "stall": float(self.w_stall * stall_cost),
            "density": float(self.w_density * density_cost),
            "focus": float(-self.w_focus * focus_cost),  # Negative because higher is good
            "align": float(self.w_align * align_cost),
            "total": float(
                self.w_damage * damage_cost +
                self.w_ammo * ammo_cost +
                self.w_stall * stall_cost +
                self.w_density * density_cost -
                self.w_focus * focus_cost +
                self.w_align * align_cost
            )
        }
        
        return breakdown
