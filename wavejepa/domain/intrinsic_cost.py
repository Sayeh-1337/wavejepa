"""Immutable intrinsic cost functions."""

from abc import ABC, abstractmethod
from typing import Dict, Any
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
    }
    
    @classmethod
    def _get_doom_cost_class(cls):
        """Lazy import of DoomIC to avoid circular imports."""
        try:
            from wavejepa.domain.intrinsic_cost_doom import DoomIC
            return DoomIC
        except ImportError:
            raise ImportError("DoomIC not available. Install doom dependencies.")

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
        # Handle doom cost type with lazy loading
        if cost_type == "doom":
            doom_class = cls._get_doom_cost_class()
            if config is None:
                return doom_class()
            else:
                # Filter config to only include doom-specific parameters
                doom_params = {k: v for k, v in config.items() 
                             if k in ['w_damage', 'w_ammo', 'w_stall', 'stall_thresh']}
                return doom_class(**doom_params)
        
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
            return cost_class(**config)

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
