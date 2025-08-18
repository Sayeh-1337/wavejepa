"""Intrinsic cost function for ViZDoom environments with bounded terms."""

import logging
import math
from typing import Dict, Any, Optional, Union, Tuple

import torch
import numpy as np

from wavejepa.domain.interfaces import IntrinsicCost as IntrinsicCostInterface
from wavejepa.domain.types import Observation, IntrinsicCost, LatentGrid

logger = logging.getLogger(__name__)


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max."""
    return max(min_val, min(max_val, value))


def compute_bounded_intrinsic_cost(
    info: Dict[str, Any], 
    frame_delta: float, 
    heatmap: Optional[torch.Tensor] = None,
    w_damage: float = 5.0, 
    w_ammo: float = 0.1, 
    w_stall: float = 0.01,
    w_density: float = 0.5,
    w_focus: float = -0.3,  # Negative = reward
    w_align: float = 0.2,
    stall_floor: float = 0.02,
    damage_scale: float = 1.0,
    ammo_scale: float = 1.0
) -> Tuple[float, Dict[str, float]]:
    """Compute bounded intrinsic cost with all terms in [0, 1].
    
    Args:
        info: Environment info dict with health, ammo, damage_taken, etc.
        frame_delta: Mean absolute frame difference
        heatmap: Optional enemy heatmap tensor (H, W)
        w_damage: Weight for damage penalty
        w_ammo: Weight for ammo usage penalty
        w_stall: Weight for stagnation penalty
        w_density: Weight for threat density penalty
        w_focus: Weight for focus reward (negative = reward)
        w_align: Weight for aim alignment penalty
        stall_floor: Threshold below which stall penalty applies
        damage_scale: Scaling factor for damage
        ammo_scale: Scaling factor for ammo
        
    Returns:
        Tuple of (total_cost, cost_breakdown)
    """
    # Extract info with defaults
    damage = max(0.0, info.get("prev_health", 100) - info.get("health", 100))
    ammo_used = max(0.0, info.get("prev_ammo", 50) - info.get("ammo", 50))
    
    # Bounded stall cost: clamp((stall_floor - frame_delta)/stall_floor, 0, 1)
    stall_cost = clamp((stall_floor - float(frame_delta)) / stall_floor, 0.0, 1.0)
    
    # Normalize damage and ammo to [0, 1]
    damage_norm = clamp(damage * damage_scale / 100.0, 0.0, 1.0)  # Max 100 damage
    ammo_norm = clamp(ammo_used * ammo_scale / 50.0, 0.0, 1.0)    # Max 50 ammo
    
    # Heatmap-based terms (if available)
    density = 0.0
    focus = 0.0
    align_offset = 0.0
    
    if heatmap is not None and heatmap.numel() > 0:
        # Threat density: mean of heatmap
        density = clamp(heatmap.mean().item(), 0.0, 1.0)
        
        # Focus: max of heatmap
        focus = clamp(heatmap.max().item(), 0.0, 1.0)
        
        # Aim alignment: distance from center
        h, w = heatmap.shape[-2:]
        center_h, center_w = h // 2, w // 2
        
        # Find argmax position
        max_idx = heatmap.view(-1).argmax()
        max_h = max_idx // w
        max_w = max_idx % w
        
        # Normalized distance from center [0, 1]
        dist_h = abs(max_h - center_h) / (h // 2)
        dist_w = abs(max_w - center_w) / (w // 2)
        align_offset = clamp((dist_h + dist_w) / 2.0, 0.0, 1.0)
    
    # Compute weighted cost
    cost_breakdown = {
        "damage": damage_norm,
        "ammo": ammo_norm,
        "stall": stall_cost,
        "density": density,
        "focus": focus,
        "align_offset": align_offset
    }
    
    total_cost = (
        w_damage * damage_norm +
        w_ammo * ammo_norm +
        w_stall * stall_cost +
        w_density * density -
        w_focus * focus +  # Negative weight = reward
        w_align * align_offset
    )
    
    return total_cost, cost_breakdown


class DoomIntrinsicCost(IntrinsicCostInterface):
    """Bounded intrinsic cost function for ViZDoom environments.
    
    This cost function encourages exploration and survival by penalizing:
    1. Taking damage (health loss) - bounded [0, 1]
    2. Using ammo (resource consumption) - bounded [0, 1]
    3. Visual stagnation (low frame change) - bounded [0, 1]
    4. Threat density (mean heatmap) - bounded [0, 1]
    5. Poor aim alignment (distance from center) - bounded [0, 1]
    
    And rewarding:
    1. High focus (max heatmap) - bounded [0, 1]
    """

    def __init__(
        self,
        w_damage: float = 5.0,
        w_ammo: float = 0.1,
        w_stall: float = 0.01,
        w_density: float = 0.5,
        w_focus: float = -0.3,  # Negative = reward
        w_align: float = 0.2,
        stall_thresh: float = 0.02,
        damage_scale: float = 1.0,
        ammo_scale: float = 1.0
    ) -> None:
        """Initialize DOOM intrinsic cost function.
        
        Args:
            w_damage: Weight for damage penalty
            w_ammo: Weight for ammo usage penalty  
            w_stall: Weight for visual stagnation penalty
            w_density: Weight for threat density penalty
            w_focus: Weight for focus reward (negative = reward)
            w_align: Weight for aim alignment penalty
            stall_thresh: Threshold for frame delta below which stall penalty applies
            damage_scale: Scaling factor for damage normalization
            ammo_scale: Scaling factor for ammo normalization
        """
        self.w_damage = w_damage
        self.w_ammo = w_ammo
        self.w_stall = w_stall
        self.w_density = w_density
        self.w_focus = w_focus
        self.w_align = w_align
        self.stall_thresh = stall_thresh
        self.damage_scale = damage_scale
        self.ammo_scale = ammo_scale
        
        logger.info(
            f"DoomIntrinsicCost initialized: w_damage={w_damage}, w_ammo={w_ammo}, "
            f"w_stall={w_stall}, w_density={w_density}, w_focus={w_focus}, "
            f"w_align={w_align}, stall_thresh={stall_thresh}"
        )

    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute intrinsic cost from observation.
        
        For ViZDoom, this expects the observation to be a dict containing:
        - info: Environment info dict with health, ammo, damage_taken, etc.
        - frame_delta: Mean absolute frame difference
        - heatmap: Optional enemy heatmap tensor
        
        Args:
            observation: Environment observation (expects dict for ViZDoom)
            
        Returns:
            Intrinsic cost value
        """
        # Handle different observation formats
        if isinstance(observation, dict):
            info = observation.get("info", observation)
            frame_delta = observation.get("frame_delta", 0.0)
            heatmap = observation.get("heatmap", None)
        else:
            # Fallback for other observation types
            info = {"health": 100, "ammo": 50, "prev_health": 100, "prev_ammo": 50}
            frame_delta = 0.0
            heatmap = None
        
        total_cost, breakdown = compute_bounded_intrinsic_cost(
            info=info,
            frame_delta=frame_delta,
            heatmap=heatmap,
            w_damage=self.w_damage,
            w_ammo=self.w_ammo,
            w_stall=self.w_stall,
            w_density=self.w_density,
            w_focus=self.w_focus,
            w_align=self.w_align,
            stall_floor=self.stall_thresh,
            damage_scale=self.damage_scale,
            ammo_scale=self.ammo_scale
        )
        
        # Store breakdown for logging/debugging
        self.last_breakdown = breakdown
        
        return IntrinsicCost(total_cost)
    
    def get_cost_breakdown(self) -> Dict[str, float]:
        """Get the last computed cost breakdown.
        
        Returns:
            Dictionary of individual cost terms
        """
        return getattr(self, 'last_breakdown', {})
    
    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        """Compute intrinsic cost from latent representation.
        
        For ViZDoom, we can't extract game state from latents alone,
        so we return a small baseline cost.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Baseline intrinsic cost
        """
        # Return small baseline cost when we can't access game state
        baseline_cost = 0.01
        
        logger.debug(f"DoomIntrinsicCost from latent: baseline={baseline_cost:.3f}")
        
        return IntrinsicCost(baseline_cost)
    
    @property
    def is_immutable(self) -> bool:
        """Whether this cost function is immutable (no learnable parameters)."""
        return True


# Legacy function for backward compatibility
def doom_ic(info: Dict[str, Any], frame_delta: float, enemy_logit: Optional[torch.Tensor] = None,
            w_damage: float = 5.0, w_ammo: float = 0.1, w_stall: float = 0.01, 
            stall_thresh: float = 0.02, w_aim: float = -0.02) -> float:
    """Legacy DOOM-specific intrinsic cost function.
    
    Args:
        info: Environment info dict with health, ammo, damage_taken, etc.
        frame_delta: Mean absolute frame difference
        enemy_logit: Optional enemy detection logit from monitoring head
        w_damage: Weight for damage penalty
        w_ammo: Weight for ammo usage penalty
        w_stall: Weight for stagnation penalty
        stall_thresh: Threshold below which stall penalty applies
        w_aim: Weight for aiming bonus (negative = reward)
        
    Returns:
        Total intrinsic cost
    """
    # Convert enemy_logit to heatmap if provided
    heatmap = None
    if enemy_logit is not None:
        if isinstance(enemy_logit, torch.Tensor):
            # Create a simple 1x1 heatmap from the logit
            heatmap = torch.sigmoid(enemy_logit).unsqueeze(0).unsqueeze(0)
        else:
            heatmap = torch.tensor([[1.0 / (1.0 + math.exp(-float(enemy_logit)))]])
    
    total_cost, _ = compute_bounded_intrinsic_cost(
        info=info,
        frame_delta=frame_delta,
        heatmap=heatmap,
        w_damage=w_damage,
        w_ammo=w_ammo,
        w_stall=w_stall,
        w_density=0.0,  # Not used in legacy
        w_focus=w_aim,  # Map w_aim to w_focus
        w_align=0.0,    # Not used in legacy
        stall_floor=stall_thresh
    )
    
    return total_cost


# Legacy class for backward compatibility
class DoomIC(DoomIntrinsicCost):
    """Legacy alias for DoomIntrinsicCost."""
    pass
