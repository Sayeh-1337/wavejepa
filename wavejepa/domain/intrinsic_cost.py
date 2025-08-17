"""Immutable intrinsic cost functions."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import math

import torch
import numpy as np

from wavejepa.domain.interfaces import IntrinsicCost as IntrinsicCostInterface
from wavejepa.domain.types import IntrinsicCost, LatentGrid, Observation


class BaseIntrinsicCost(IntrinsicCostInterface, ABC):
    """Base class for immutable intrinsic cost functions."""

    def __init__(self) -> None:
        """Initialize base intrinsic cost."""
        super().__init__()

    @property
    def is_immutable(self) -> bool:
        """All intrinsic costs are immutable by design."""
        return True

    @abstractmethod
    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute cost from observation."""
        pass

    @abstractmethod
    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        """Compute cost from latent representation."""
        pass


class CartPoleIntrinsicCost(BaseIntrinsicCost):
    """Intrinsic cost for CartPole environment.
    
    Penalizes:
    - Large pole angle deviations from vertical
    - Cart position far from center
    - High angular and linear velocities
    """

    def __init__(
        self,
        angle_weight: float = 1.0,
        position_weight: float = 0.1,
        angular_velocity_weight: float = 0.01,
        linear_velocity_weight: float = 0.01,
        angle_threshold: float = 0.2,  # ~11.5 degrees
        position_threshold: float = 2.0,
    ) -> None:
        """Initialize CartPole intrinsic cost.
        
        Args:
            angle_weight: Weight for angle penalty
            position_weight: Weight for position penalty
            angular_velocity_weight: Weight for angular velocity penalty
            linear_velocity_weight: Weight for linear velocity penalty
            angle_threshold: Angle threshold for penalty activation
            position_threshold: Position threshold for penalty activation
        """
        super().__init__()
        self.angle_weight = angle_weight
        self.position_weight = position_weight
        self.angular_velocity_weight = angular_velocity_weight
        self.linear_velocity_weight = linear_velocity_weight
        self.angle_threshold = angle_threshold
        self.position_threshold = position_threshold

    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute intrinsic cost from CartPole observation.
        
        Args:
            observation: CartPole state [position, velocity, angle, angular_velocity]
            
        Returns:
            Computed intrinsic cost
        """
        if isinstance(observation, torch.Tensor):
            obs = observation.detach().cpu().numpy()
        elif isinstance(observation, np.ndarray):
            obs = observation
        elif isinstance(observation, (list, tuple)):
            obs = np.array(observation)
        else:
            raise ValueError(f"Unsupported observation type: {type(observation)}")

        # CartPole observation: [position, velocity, angle, angular_velocity]
        if len(obs.shape) == 1:
            obs = obs.reshape(1, -1)
        
        position = obs[..., 0]
        velocity = obs[..., 1]
        angle = obs[..., 2]
        angular_velocity = obs[..., 3]

        # Angle penalty (quadratic beyond threshold)
        angle_penalty = np.where(
            np.abs(angle) > self.angle_threshold,
            self.angle_weight * (np.abs(angle) - self.angle_threshold) ** 2,
            0.0
        )

        # Position penalty (quadratic beyond threshold)
        position_penalty = np.where(
            np.abs(position) > self.position_threshold,
            self.position_weight * (np.abs(position) - self.position_threshold) ** 2,
            0.0
        )

        # Velocity penalties (always active)
        angular_vel_penalty = self.angular_velocity_weight * angular_velocity ** 2
        linear_vel_penalty = self.linear_velocity_weight * velocity ** 2

        total_cost = (
            angle_penalty + position_penalty + angular_vel_penalty + linear_vel_penalty
        )

        return float(np.mean(total_cost))

    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        """Compute cost from latent representation.
        
        For CartPole, we assume the latent grid encodes the state information.
        This is a simplified approximation that could be improved with learned mapping.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Estimated intrinsic cost
        """
        # Simple approximation: use spatial statistics of latent grid
        # In practice, this would use a learned decoder or specialized head
        
        if isinstance(latent, torch.Tensor):
            lat = latent.detach()
        else:
            lat = torch.tensor(latent)

        # Global average pooling to get summary statistics
        spatial_mean = torch.mean(lat, dim=(-2, -1))  # Average over H, W
        
        # Heuristic: map latent statistics to approximate CartPole state
        # This is a placeholder - in practice you'd learn this mapping
        if spatial_mean.numel() >= 4:
            pseudo_state = spatial_mean[:4]  # Take first 4 channels as state proxy
        else:
            # Pad with zeros if not enough channels
            pseudo_state = torch.cat([
                spatial_mean, 
                torch.zeros(4 - spatial_mean.numel())
            ])

        # Apply the same cost function as observation-based version
        return self.compute(pseudo_state)


class VisionIntrinsicCost(BaseIntrinsicCost):
    """Intrinsic cost for vision-based tasks.
    
    Penalizes based on visual complexity and change.
    """

    def __init__(
        self,
        complexity_weight: float = 0.1,
        change_weight: float = 0.5,
    ) -> None:
        """Initialize vision intrinsic cost.
        
        Args:
            complexity_weight: Weight for visual complexity penalty
            change_weight: Weight for visual change penalty
        """
        super().__init__()
        self.complexity_weight = complexity_weight
        self.change_weight = change_weight
        self._last_observation: Observation | None = None

    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute intrinsic cost from visual observation.
        
        Args:
            observation: Visual observation (image tensor)
            
        Returns:
            Computed intrinsic cost
        """
        if isinstance(observation, torch.Tensor):
            obs = observation
        elif isinstance(observation, np.ndarray):
            obs = torch.from_numpy(observation)
        else:
            raise ValueError(f"Unsupported observation type: {type(observation)}")

        # Complexity penalty based on image gradients
        if len(obs.shape) == 3:  # Single image
            obs = obs.unsqueeze(0)
        
        # Sobel edge detection for complexity
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=obs.dtype)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=obs.dtype)
        
        if obs.dim() == 4:  # Batch of images
            # Convert to grayscale if RGB
            if obs.shape[1] == 3:
                obs_gray = 0.299 * obs[:, 0] + 0.587 * obs[:, 1] + 0.114 * obs[:, 2]
            else:
                obs_gray = obs[:, 0]
        else:
            obs_gray = obs
            
        # Simple gradient magnitude as complexity measure
        complexity = torch.std(obs_gray).item()
        complexity_cost = self.complexity_weight * complexity

        # Change penalty if we have previous observation
        change_cost = 0.0
        if self._last_observation is not None:
            if isinstance(self._last_observation, torch.Tensor):
                last_obs = self._last_observation
            else:
                last_obs = torch.from_numpy(self._last_observation)
            
            # MSE between observations as change measure
            change = torch.mean((obs - last_obs) ** 2).item()
            change_cost = self.change_weight * change

        self._last_observation = observation
        
        return complexity_cost + change_cost

    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        """Compute cost from latent representation.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Estimated intrinsic cost based on latent complexity
        """
        if isinstance(latent, torch.Tensor):
            lat = latent
        else:
            lat = torch.tensor(latent)

        # Latent complexity based on spatial variation
        spatial_std = torch.std(lat, dim=(-2, -1)).mean().item()
        return self.complexity_weight * spatial_std


class IntrinsicCostFactory:
    """Factory for creating intrinsic cost functions."""

    _cost_functions = {
        "cartpole": CartPoleIntrinsicCost,
        "vision": VisionIntrinsicCost,
        "doom": None,  # Will be set to DoomIntrinsicCost after class definition
    }

    @classmethod
    def create(
        cls, 
        cost_type: str, 
        config: Dict[str, Any] | None = None
    ) -> BaseIntrinsicCost:
        """Create intrinsic cost function.
        
        Args:
            cost_type: Type of cost function to create
            config: Configuration parameters for the cost function
            
        Returns:
            Created intrinsic cost function
            
        Raises:
            ValueError: If cost_type is not supported
        """
        # Handle doom cost type
        if cost_type == "doom":
            if config is None:
                return DoomIntrinsicCost()
            else:
                # Extract preset and other doom-specific parameters
                preset = config.get("preset", "basic")
                doom_params = {k: v for k, v in config.items() if k != "preset"}
                return DoomIntrinsicCost(preset=preset, **doom_params)
        
        if cost_type not in cls._cost_functions:
            available_types = list(cls._cost_functions.keys()) + ["doom"]
            raise ValueError(
                f"Unknown cost type '{cost_type}'. "
                f"Available types: {available_types}"
            )

        cost_class = cls._cost_functions[cost_type]
        
        if config is None:
            return cost_class()
        else:
            # Remove cost_type from config if present
            config_copy = config.copy()
            config_copy.pop('cost_type', None)
            
            # Filter config to only include valid arguments for the cost class
            import inspect
            valid_params = inspect.signature(cost_class.__init__).parameters.keys()
            filtered_config = {k: v for k, v in config_copy.items() if k in valid_params}
            
            return cost_class(**filtered_config)

    @classmethod
    def register(
        cls, 
        name: str, 
        cost_class: type[BaseIntrinsicCost]
    ) -> None:
        """Register a new intrinsic cost function.
        
        Args:
            name: Name for the cost function
            cost_class: Class implementing the cost function
        """
        cls._cost_functions[name] = cost_class

    @classmethod
    def available_types(cls) -> list[str]:
        """Get list of available cost function types."""
        return list(cls._cost_functions.keys()) + ["doom"]


# ViZDoom-specific intrinsic cost functions with scenario-aware presets
class DoomIntrinsicCost(BaseIntrinsicCost):
    """Intrinsic cost for ViZDoom environments with scenario-aware presets."""
    
    def __init__(
        self,
        w_damage: float = 5.0,
        w_ammo: float = 0.1,
        w_stall: float = 0.01,
        w_position: float = 0.5,
        w_navigation: float = 0.1,
        stall_thresh: float = 0.02,
        damage_scale: float = 0.01,
        ammo_scale: float = 0.1,
        preset: str = "basic"
    ):
        """Initialize ViZDoom intrinsic cost.
        
        Args:
            w_damage: Weight for damage penalty
            w_ammo: Weight for ammo usage penalty
            w_stall: Weight for visual stagnation penalty
            w_position: Weight for position-based penalties
            w_navigation: Weight for navigation penalties
            stall_thresh: Threshold for stagnation detection
            damage_scale: Damage normalization scale
            ammo_scale: Ammo usage normalization scale
            preset: Scenario preset to apply
        """
        super().__init__()
        
        # Apply preset configuration
        if preset in DOOM_IC_PRESETS:
            preset_config = DOOM_IC_PRESETS[preset]
            self.w_damage = preset_config.get("w_damage", w_damage)
            self.w_ammo = preset_config.get("w_ammo", w_ammo)
            self.w_stall = preset_config.get("w_stall", w_stall)
            self.w_position = preset_config.get("w_position", w_position)
            self.w_navigation = preset_config.get("w_navigation", w_navigation)
        else:
            self.w_damage = w_damage
            self.w_ammo = w_ammo
            self.w_stall = w_stall
            self.w_position = w_position
            self.w_navigation = w_navigation
        
        self.stall_thresh = stall_thresh
        self.damage_scale = damage_scale
        self.ammo_scale = ammo_scale
        self.preset = preset
    
    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute cost from observation (requires info dict with ViZDoom data)."""
        if isinstance(observation, dict) and "info" in observation:
            info = observation["info"]
        elif hasattr(observation, 'info'):
            info = observation.info
        else:
            # Fallback: assume observation is the info dict
            info = observation
        
        return self._compute_doom_cost(info)
    
    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        """Compute cost from latent representation.
        
        For ViZDoom, this is a placeholder that returns minimal cost
        since the full implementation would require learned monitors.
        """
        # Placeholder: return small positive cost
        return 0.01
    
    def _compute_doom_cost(self, info: Dict[str, Any]) -> IntrinsicCost:
        """Compute ViZDoom-specific intrinsic cost."""
        cost = 0.0
        
        # Damage penalty (immediate survival cost) - handle both cases
        damage_taken = info.get("damage_taken", info.get("DAMAGE_TAKEN", 0.0))
        cost += self.w_damage * damage_taken * self.damage_scale
        
        # Ammo usage penalty (resource conservation) - handle both cases
        ammo_used = info.get("ammo_used", info.get("AMMO2", 0.0))
        cost += self.w_ammo * ammo_used * self.ammo_scale
        
        # Health penalty (survival cost) - handle both cases
        health = info.get("health", info.get("HEALTH", 100.0))
        if health < 100.0:
            health_penalty = self.w_position * (100.0 - health) * 0.01
            cost += health_penalty
        
        # Kill count bonus (negative cost for kills)
        kill_count = info.get("kill_count", info.get("KILLCOUNT", 0.0))
        if kill_count > 0:
            kill_bonus = -self.w_position * kill_count * 0.1
            cost += kill_bonus
        
        # Visual stagnation penalty (encourages exploration/movement)
        frame_delta = info.get("frame_delta", 0.0)
        # Handle tensor case
        if isinstance(frame_delta, torch.Tensor):
            frame_delta = frame_delta.mean().item()
        if frame_delta < self.stall_thresh:
            stall_penalty = self.w_stall * (self.stall_thresh - frame_delta)
            cost += stall_penalty
        
        # Scenario-specific penalties
        cost += self._scenario_specific_cost(info)
        
        return cost
    
    def __call__(self, info: Dict[str, Any], frame_delta: Optional[torch.Tensor] = None, enemy_logit: Optional[torch.Tensor] = None) -> IntrinsicCost:
        """Callable interface for computing cost.
        
        Args:
            info: Game info dictionary
            frame_delta: Optional frame difference tensor
            enemy_logit: Optional enemy detection logit
            
        Returns:
            Computed intrinsic cost
        """
        # Update info with additional parameters if provided
        if frame_delta is not None:
            if isinstance(frame_delta, torch.Tensor):
                info["frame_delta"] = frame_delta.mean().item()  # Convert to scalar
            else:
                info["frame_delta"] = frame_delta
                
        if enemy_logit is not None:
            if isinstance(enemy_logit, torch.Tensor):
                info["enemy_detected"] = enemy_logit.sigmoid().mean().item()  # Convert to probability
            else:
                info["enemy_detected"] = enemy_logit
                
        return self._compute_doom_cost(info)
    
    @property
    def scenario(self) -> str:
        """Get the scenario preset."""
        return self.preset
        
        return float(cost)
    
    def _scenario_specific_cost(self, info: Dict[str, Any]) -> float:
        """Apply scenario-specific cost components."""
        if self.preset == "defend_center":
            # Penalize leaving center area (simplified position penalty)
            episode_step = info.get("episode_step", 0)
            if episode_step > 10:  # After initial steps
                return self.w_position * 0.1  # Assume movement from center
        
        elif self.preset == "defend_the_line":
            # Similar to defend_center but for line defense
            episode_step = info.get("episode_step", 0)
            if episode_step > 10:
                return self.w_position * 0.05
        
        elif self.preset == "health_gathering":
            # Encourage health pickups (negative cost for health gains)
            health = info.get("health", 100.0)
            prev_health = info.get("prev_health", 100.0)
            health_gain = health - prev_health
            if health_gain > 0:
                return -self.w_position * health_gain * 0.01  # Reward health pickup
        
        elif self.preset in ["my_way_home", "take_cover"]:
            # Navigation scenarios: penalize excessive turning/rapid movements
            frame_delta = info.get("frame_delta", 0.0)
            if frame_delta > 0.3:  # High visual change indicates rapid movement
                return self.w_navigation * frame_delta
        
        return 0.0


# Scenario-specific preset configurations
DOOM_IC_PRESETS = {
    "basic": {
        "w_damage": 2.0,
        "w_ammo": 0.05,
        "w_stall": 0.005,
        "w_position": 0.1,
        "w_navigation": 0.05,
    },
    "deadly_corridor": {
        "w_damage": 8.0,  # Heavy damage penalty for survival
        "w_ammo": 0.05,   # Lower ammo penalty to encourage shooting
        "w_stall": 0.01,  # Encourage lateral movement
        "w_position": 0.2, # Moderate position penalty
        "w_navigation": 0.3, # Higher navigation reward for progress
        "w_aim": -0.05,   # Aim bonus for targeted shooting
        "w_lateral": -0.02, # Lateral movement bonus
        "w_progress": -0.1, # Forward progress bonus
        "w_armor": -0.5,   # Armor collection bonus
    },
    "defend_center": {
        "w_damage": 5.0,
        "w_ammo": 0.1,
        "w_stall": 0.005,
        "w_position": 1.0,  # Heavy penalty for leaving center
        "w_navigation": 0.05,
    },
    "defend_the_line": {
        "w_damage": 5.0,
        "w_ammo": 0.1,
        "w_stall": 0.005,
        "w_position": 0.8,  # Penalty for leaving line
        "w_navigation": 0.05,
    },
    "health_gathering": {
        "w_damage": 3.0,
        "w_ammo": 0.02,    # Minimal ammo usage (mostly no combat)
        "w_stall": 0.01,
        "w_position": 0.2,  # Encourage movement to health packs
        "w_navigation": 0.05,
    },
    "my_way_home": {
        "w_damage": 2.0,
        "w_ammo": 0.02,    # Minimal combat expected
        "w_stall": 0.01,
        "w_position": 0.1,
        "w_navigation": 0.2,  # Penalize excessive turning
    },
    "take_cover": {
        "w_damage": 8.0,   # High survival priority
        "w_ammo": 0.05,
        "w_stall": 0.005,
        "w_position": 0.2,
        "w_navigation": 0.15,  # Smooth movement to cover
    },
}


def doom_ic(
    info: Dict[str, Any], 
    frame_delta: Optional[float] = None,
    enemy_logit: Optional[torch.Tensor] = None,
    weights: Optional[Dict[str, float]] = None,
    preset: str = "basic"
) -> float:
    """Standalone function for ViZDoom intrinsic cost computation.
    
    Args:
        info: Environment info dict with health, ammo, damage data
        frame_delta: Frame change detection value (optional, can be in info)
        enemy_logit: Enemy presence prediction (optional, for future use)
        weights: Custom weight overrides
        preset: Scenario preset name
        
    Returns:
        Intrinsic cost value
    """
    # Create cost instance with preset
    cost_fn = DoomIntrinsicCost(preset=preset)
    
    # Apply custom weights if provided
    if weights:
        for key, value in weights.items():
            if hasattr(cost_fn, key):
                setattr(cost_fn, key, value)
    
    # Add frame_delta to info if provided separately
    if frame_delta is not None:
        info = info.copy()
        info["frame_delta"] = frame_delta
    
    return cost_fn._compute_doom_cost(info)


def doom_ic_deadly_corridor(
    info: Dict[str, Any],
    frame_delta: float,
    enemy_center_logit: float = 0.5,
    w_damage: float = 5.0,
    w_ammo: float = 0.1,
    w_stall: float = 0.01,
    stall_thresh: float = 0.02,
    w_aim: float = -0.02,
    w_lateral: float = -0.02,
    w_progress: float = -0.1,
    w_armor: float = -0.5
) -> float:
    """Enhanced Deadly Corridor specific intrinsic cost function.
    
    Args:
        info: Environment info dict with health, ammo, etc.
        frame_delta: Frame-to-frame movement delta
        enemy_center_logit: Enemy detection logit (0-1)
        w_damage: Weight for damage penalty
        w_ammo: Weight for ammo waste penalty
        w_stall: Weight for stalling penalty
        stall_thresh: Stall threshold
        w_aim: Weight for aim bonus (negative to reward aimed shots)
        w_lateral: Weight for lateral movement bonus
        w_progress: Weight for forward progress bonus
        w_armor: Weight for armor collection bonus
        
    Returns:
        Intrinsic cost value
    """
    cost = 0.0
    
    # Damage penalty
    if 'damage_taken' in info:
        damage = info['damage_taken']
        cost += w_damage * damage
    
    # Ammo waste penalty
    if 'ammo_used' in info:
        ammo_used = info['ammo_used']
        cost += w_ammo * ammo_used
    
    # Stall penalty (not moving)
    stall = max(0, stall_thresh - frame_delta)
    cost += w_stall * stall
    
    # Aim bonus (small negative weight to reward aimed shots)
    aim_bonus = torch.sigmoid(torch.tensor(enemy_center_logit)).item()
    cost += w_aim * aim_bonus
    
    # Lateral movement bonus (encourage strafing)
    if 'lateral_movement' in info:
        lateral_movement = info['lateral_movement']
        cost += w_lateral * lateral_movement
    
    # Forward progress bonus (encourage moving toward armor)
    if 'forward_progress' in info:
        forward_progress = info['forward_progress']
        cost += w_progress * forward_progress
    
    # Armor collection bonus (major reward for reaching armor)
    if 'armor_collected' in info and info['armor_collected']:
        cost += w_armor  # Large negative cost (positive reward)
    
    # Position-based rewards (encourage forward movement)
    if 'position_x' in info and 'prev_position_x' in info:
        position_delta = info['position_x'] - info['prev_position_x']
        if position_delta > 0:  # Moving forward
            cost += w_progress * position_delta
    
    # Health-based adjustments (encourage maintaining health)
    if 'health' in info:
        health = info['health']
        if health < 50:  # Low health penalty
            cost += w_damage * (50 - health) / 50
    
    return cost


# Register DoomIntrinsicCost with the factory
IntrinsicCostFactory._cost_functions["doom"] = DoomIntrinsicCost
