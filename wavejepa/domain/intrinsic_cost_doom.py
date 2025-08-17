"""Intrinsic cost function for ViZDoom environments."""

import logging
import math
from typing import Dict, Any, Optional, Union

import torch
import numpy as np

from wavejepa.domain.interfaces import IntrinsicCost as IntrinsicCostInterface
from wavejepa.domain.types import Observation, IntrinsicCost, LatentGrid

logger = logging.getLogger(__name__)


def doom_ic(info: Dict[str, Any], frame_delta: float, enemy_logit: Optional[torch.Tensor] = None,
            w_damage: float = 5.0, w_ammo: float = 0.1, w_stall: float = 0.01, 
            stall_thresh: float = 0.02, w_aim: float = -0.02) -> float:
    """DOOM-specific immutable intrinsic cost function.
    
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
    # Extract info with defaults
    damage = max(0.0, info.get("prev_health", 100) - info.get("health", 100))
    ammo_used = max(0.0, info.get("prev_ammo", 50) - info.get("ammo", 50))
    stall_cost = max(0.0, stall_thresh - float(frame_delta))
    
    # Aim bonus from enemy detection
    aim_bonus = 0.0
    if enemy_logit is not None:
        if isinstance(enemy_logit, torch.Tensor):
            aim_bonus = torch.sigmoid(enemy_logit).item()
        else:
            aim_bonus = 1.0 / (1.0 + math.exp(-float(enemy_logit)))
    
    total_cost = w_damage * damage + w_ammo * ammo_used + w_stall * stall_cost + w_aim * aim_bonus
    return total_cost


class DoomIC(IntrinsicCostInterface):
    """Immutable intrinsic cost function for ViZDoom environments.
    
    This cost function encourages exploration and survival by penalizing:
    1. Taking damage (health loss)
    2. Using ammo (resource consumption)
    3. Visual stagnation (low frame change)
    """

    def __init__(
        self,
        w_damage: float = 5.0,
        w_ammo: float = 0.1,
        w_stall: float = 0.01,
        stall_thresh: float = 0.02,
    ) -> None:
        """Initialize DOOM intrinsic cost function.
        
        Args:
            w_damage: Weight for damage penalty
            w_ammo: Weight for ammo usage penalty  
            w_stall: Weight for visual stagnation penalty
            stall_thresh: Threshold for frame delta below which stall penalty applies
        """
        self.w_damage = w_damage
        self.w_ammo = w_ammo
        self.w_stall = w_stall
        self.stall_thresh = stall_thresh
        
        logger.info(
            f"DoomIC initialized: w_damage={w_damage}, w_ammo={w_ammo}, "
            f"w_stall={w_stall}, stall_thresh={stall_thresh}"
        )

    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute intrinsic cost from observation.
        
        For ViZDoom, this expects the observation to be the info dict
        containing damage_taken, ammo_used, and frame_delta.
        
        Args:
            observation: Environment observation (expects info dict for ViZDoom)
            
        Returns:
            Intrinsic cost value
        """
        # Handle different observation formats
        if isinstance(observation, dict):
            info = observation
        else:
            # If observation is not a dict, assume no info available
            return 0.0
            
        return self.compute_from_info(info)

    def compute_from_info(self, info: Dict[str, Any], frame_delta: float = None) -> IntrinsicCost:
        """Compute intrinsic cost from info dict.
        
        Args:
            info: Info dictionary from environment step
            frame_delta: Optional frame delta override
            
        Returns:
            Intrinsic cost value
        """
        # Extract values with defaults
        damage_taken = info.get("damage_taken", 0.0)
        ammo_used = info.get("ammo_used", 0.0)
        
        # Use provided frame_delta or get from info
        if frame_delta is not None:
            fd = frame_delta
        else:
            fd = info.get("frame_delta", 0.0)
        
        # Calculate components
        damage_cost = self.w_damage * max(0.0, damage_taken)
        ammo_cost = self.w_ammo * max(0.0, ammo_used)
        stall_cost = self.w_stall * max(0.0, self.stall_thresh - fd)
        
        total_cost = damage_cost + ammo_cost + stall_cost
        
        logger.debug(
            f"DoomIC: damage={damage_cost:.3f}, ammo={ammo_cost:.3f}, "
            f"stall={stall_cost:.3f}, total={total_cost:.3f}"
        )
        
        return total_cost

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
        
        logger.debug(f"DoomIC from latent: baseline={baseline_cost:.3f}")
        
        return baseline_cost

    @property
    def is_immutable(self) -> bool:
        """Whether this cost function is immutable (no learnable parameters)."""
        return True

    def get_diagnostics(self) -> Dict[str, Any]:
        """Get diagnostic information about the cost function.
        
        Returns:
            Dictionary with cost function parameters and statistics
        """
        return {
            "cost_type": "doom",
            "is_immutable": self.is_immutable,
            "parameters": {
                "w_damage": self.w_damage,
                "w_ammo": self.w_ammo,
                "w_stall": self.w_stall,
                "stall_thresh": self.stall_thresh,
            },
        }

    def adapt_weights(
        self,
        w_damage: float = None,
        w_ammo: float = None,
        w_stall: float = None,
        stall_thresh: float = None,
    ) -> "DoomIC":
        """Create a new DoomIC with adapted weights.
        
        Since this is immutable, returns a new instance with updated parameters.
        
        Args:
            w_damage: New damage weight (optional)
            w_ammo: New ammo weight (optional)
            w_stall: New stall weight (optional)
            stall_thresh: New stall threshold (optional)
            
        Returns:
            New DoomIC instance with updated parameters
        """
        return DoomIC(
            w_damage=w_damage if w_damage is not None else self.w_damage,
            w_ammo=w_ammo if w_ammo is not None else self.w_ammo,
            w_stall=w_stall if w_stall is not None else self.w_stall,
            stall_thresh=stall_thresh if stall_thresh is not None else self.stall_thresh,
        )


class DoomICFactory:
    """Factory for creating DOOM intrinsic cost functions with different configurations."""

    @staticmethod
    def create_basic(stall_weight: float = 0.01) -> DoomIC:
        """Create basic DOOM IC with standard weights.
        
        Args:
            stall_weight: Weight for stagnation penalty
            
        Returns:
            Configured DoomIC instance
        """
        return DoomIC(
            w_damage=5.0,
            w_ammo=0.1,
            w_stall=stall_weight,
            stall_thresh=0.02,
        )

    @staticmethod
    def create_survival_focused() -> DoomIC:
        """Create survival-focused DOOM IC with high damage penalty.
        
        Returns:
            Configured DoomIC instance
        """
        return DoomIC(
            w_damage=10.0,  # High damage penalty
            w_ammo=0.05,    # Lower ammo penalty
            w_stall=0.005,  # Lower stagnation penalty
            stall_thresh=0.01,
        )

    @staticmethod
    def create_exploration_focused() -> DoomIC:
        """Create exploration-focused DOOM IC with high stagnation penalty.
        
        Returns:
            Configured DoomIC instance
        """
        return DoomIC(
            w_damage=2.0,   # Lower damage penalty
            w_ammo=0.2,     # Higher ammo penalty (discourage shooting)
            w_stall=0.05,   # Higher stagnation penalty
            stall_thresh=0.05,
        )

    @staticmethod
    def create_from_config(config: Dict[str, Any]) -> DoomIC:
        """Create DOOM IC from configuration dictionary.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            Configured DoomIC instance
        """
        return DoomIC(
            w_damage=config.get("w_damage", 5.0),
            w_ammo=config.get("w_ammo", 0.1),
            w_stall=config.get("w_stall", 0.01),
            stall_thresh=config.get("stall_thresh", 0.02),
        )


# Convenience function for creating DOOM IC
def create_doom_ic(
    variant: str = "basic",
    **kwargs
) -> DoomIC:
    """Create DOOM intrinsic cost function.
    
    Args:
        variant: Variant type ("basic", "survival", "exploration", "custom")
        **kwargs: Additional parameters for custom variant
        
    Returns:
        Configured DoomIC instance
    """
    if variant == "basic":
        stall_weight = kwargs.get("stall_weight", 0.01)
        return DoomICFactory.create_basic(stall_weight)
    elif variant == "survival":
        return DoomICFactory.create_survival_focused()
    elif variant == "exploration":
        return DoomICFactory.create_exploration_focused()
    elif variant == "custom":
        return DoomIC(**kwargs)
    else:
        raise ValueError(f"Unknown variant: {variant}")
