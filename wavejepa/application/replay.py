"""Experience replay buffer implementations."""

import random
from collections import deque
from typing import Dict, List, Any, Union, Optional
from dataclasses import dataclass

import numpy as np
import torch

from wavejepa.domain.types import Observation, Action, IntrinsicCost


@dataclass
class Experience:
    """Single experience tuple."""
    
    observation: Observation
    action: Action
    intrinsic_cost: IntrinsicCost
    next_observation: Observation
    done: bool


class ReplayBuffer:
    """Generic experience replay buffer."""

    def __init__(
        self,
        capacity: int,
        batch_size: int = 32,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            batch_size: Default batch size for sampling
            seed: Random seed for reproducible sampling
        """
        self.capacity = capacity
        self.batch_size = batch_size
        self.buffer: deque = deque(maxlen=capacity)
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def add(
        self,
        observation: Observation,
        action: Action,
        intrinsic_cost: IntrinsicCost,
        next_observation: Observation,
        done: bool,
    ) -> None:
        """Add experience to buffer.
        
        Args:
            observation: Current observation
            action: Action taken
            intrinsic_cost: Intrinsic cost incurred
            next_observation: Next observation
            done: Whether episode ended
        """
        experience = Experience(
            observation=observation,
            action=action,
            intrinsic_cost=intrinsic_cost,
            next_observation=next_observation,
            done=done,
        )
        self.buffer.append(experience)

    def sample(self, batch_size: Optional[int] = None) -> Dict[str, List[Any]]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Dictionary with batched experiences
            
        Raises:
            ValueError: If buffer doesn't have enough experiences
        """
        if batch_size is None:
            batch_size = self.batch_size
            
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Buffer has {len(self.buffer)} experiences, "
                f"but {batch_size} requested"
            )
        
        experiences = random.sample(self.buffer, batch_size)
        
        return {
            "observations": [exp.observation for exp in experiences],
            "actions": [exp.action for exp in experiences],
            "intrinsic_costs": [exp.intrinsic_cost for exp in experiences],
            "next_observations": [exp.next_observation for exp in experiences],
            "dones": [exp.done for exp in experiences],
        }

    def __len__(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)

    def clear(self) -> None:
        """Clear all experiences from buffer."""
        self.buffer.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get buffer statistics.
        
        Returns:
            Dictionary with buffer statistics
        """
        if not self.buffer:
            return {
                "size": 0,
                "capacity": self.capacity,
                "utilization": 0.0,
                "avg_intrinsic_cost": 0.0,
                "avg_episode_length": 0.0,
            }
        
        intrinsic_costs = [exp.intrinsic_cost for exp in self.buffer]
        done_flags = [exp.done for exp in self.buffer]
        
        # Estimate average episode length
        num_episodes = sum(done_flags) if sum(done_flags) > 0 else 1
        avg_episode_length = len(self.buffer) / num_episodes
        
        return {
            "size": len(self.buffer),
            "capacity": self.capacity,
            "utilization": len(self.buffer) / self.capacity,
            "avg_intrinsic_cost": np.mean(intrinsic_costs),
            "avg_episode_length": avg_episode_length,
            "num_episodes": num_episodes,
        }


class PrioritizedReplayBuffer(ReplayBuffer):
    """Prioritized experience replay buffer.
    
    Samples experiences based on their temporal difference (TD) error
    or other priority metrics.
    """

    def __init__(
        self,
        capacity: int,
        batch_size: int = 32,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            batch_size: Default batch size for sampling
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent (0 = no correction, 1 = full correction)
            beta_increment: Increment for beta annealing
            seed: Random seed for reproducible sampling
        """
        super().__init__(capacity, batch_size, seed)
        
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        
        # Priority storage (using simple list for now, could optimize with segment tree)
        self.priorities: List[float] = []
        self.max_priority = 1.0

    def add(
        self,
        observation: Observation,
        action: Action,
        intrinsic_cost: IntrinsicCost,
        next_observation: Observation,
        done: bool,
        priority: Optional[float] = None,
    ) -> None:
        """Add experience with priority.
        
        Args:
            observation: Current observation
            action: Action taken
            intrinsic_cost: Intrinsic cost incurred
            next_observation: Next observation
            done: Whether episode ended
            priority: Experience priority (defaults to max priority)
        """
        super().add(observation, action, intrinsic_cost, next_observation, done)
        
        if priority is None:
            priority = self.max_priority
        
        if len(self.priorities) < self.capacity:
            self.priorities.append(priority)
        else:
            # Replace oldest priority (circular buffer behavior)
            oldest_idx = len(self.buffer) - 1
            if oldest_idx < len(self.priorities):
                self.priorities[oldest_idx] = priority

    def sample(
        self, 
        batch_size: Optional[int] = None
    ) -> Dict[str, Union[List[Any], np.ndarray]]:
        """Sample batch with prioritized sampling.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Dictionary with batched experiences and importance weights
        """
        if batch_size is None:
            batch_size = self.batch_size
            
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Buffer has {len(self.buffer)} experiences, "
                f"but {batch_size} requested"
            )
        
        # Calculate sampling probabilities
        priorities = np.array(self.priorities[:len(self.buffer)])
        priorities = np.power(priorities, self.alpha)
        probabilities = priorities / np.sum(priorities)
        
        # Sample indices
        indices = np.random.choice(
            len(self.buffer), 
            size=batch_size, 
            p=probabilities
        )
        
        # Sample experiences
        experiences = [self.buffer[idx] for idx in indices]
        
        # Calculate importance sampling weights
        weights = np.power(len(self.buffer) * probabilities[indices], -self.beta)
        weights = weights / np.max(weights)  # Normalize
        
        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return {
            "observations": [exp.observation for exp in experiences],
            "actions": [exp.action for exp in experiences],
            "intrinsic_costs": [exp.intrinsic_cost for exp in experiences],
            "next_observations": [exp.next_observation for exp in experiences],
            "dones": [exp.done for exp in experiences],
            "indices": indices,
            "importance_weights": weights,
        }

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update priorities for sampled experiences.
        
        Args:
            indices: Indices of experiences to update
            priorities: New priority values
        """
        for idx, priority in zip(indices, priorities):
            if 0 <= idx < len(self.priorities):
                self.priorities[idx] = max(priority, 1e-6)  # Avoid zero priorities
                self.max_priority = max(self.max_priority, priority)


class VectorReplayBuffer(ReplayBuffer):
    """Replay buffer optimized for vector observations."""

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        batch_size: int = 32,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize vector replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            observation_dim: Dimension of vector observations
            batch_size: Default batch size for sampling
            seed: Random seed for reproducible sampling
        """
        super().__init__(capacity, batch_size, seed)
        self.observation_dim = observation_dim
        
        # Pre-allocate arrays for efficiency
        self.observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.intrinsic_costs = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, observation_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=bool)
        
        self.ptr = 0
        self.size = 0

    def add(
        self,
        observation: Observation,
        action: Action,
        intrinsic_cost: IntrinsicCost,
        next_observation: Observation,
        done: bool,
    ) -> None:
        """Add experience to buffer.
        
        Args:
            observation: Current observation (vector)
            action: Action taken
            intrinsic_cost: Intrinsic cost incurred
            next_observation: Next observation (vector)
            done: Whether episode ended
        """
        # Convert observations to numpy arrays
        if isinstance(observation, torch.Tensor):
            obs_array = observation.detach().cpu().numpy()
        else:
            obs_array = np.array(observation)
            
        if isinstance(next_observation, torch.Tensor):
            next_obs_array = next_observation.detach().cpu().numpy()
        else:
            next_obs_array = np.array(next_observation)
        
        # Ensure correct shape
        if obs_array.ndim == 0:
            obs_array = obs_array.reshape(1)
        if next_obs_array.ndim == 0:
            next_obs_array = next_obs_array.reshape(1)
            
        # Store in pre-allocated arrays
        self.observations[self.ptr] = obs_array[:self.observation_dim]
        self.actions[self.ptr] = int(action)
        self.intrinsic_costs[self.ptr] = float(intrinsic_cost)
        self.next_observations[self.ptr] = next_obs_array[:self.observation_dim]
        self.dones[self.ptr] = bool(done)
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Dictionary with batched experiences as numpy arrays
        """
        if batch_size is None:
            batch_size = self.batch_size
            
        if self.size < batch_size:
            raise ValueError(
                f"Buffer has {self.size} experiences, "
                f"but {batch_size} requested"
            )
        
        indices = np.random.choice(self.size, size=batch_size, replace=False)
        
        return {
            "observations": self.observations[indices],
            "actions": self.actions[indices],
            "intrinsic_costs": self.intrinsic_costs[indices],
            "next_observations": self.next_observations[indices],
            "dones": self.dones[indices],
        }

    def __len__(self) -> int:
        """Get current buffer size."""
        return self.size

    def clear(self) -> None:
        """Clear all experiences from buffer."""
        self.ptr = 0
        self.size = 0


class ModalityReplayBuffer:
    """Replay buffer that handles multiple modalities."""

    def __init__(
        self,
        capacity: int,
        modality: str,
        batch_size: int = 32,
        **kwargs,
    ) -> None:
        """Initialize modality-specific replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            modality: Type of modality ("vector", "vision", "audio", "signal")
            batch_size: Default batch size for sampling
            **kwargs: Additional arguments for specific buffer types
        """
        self.modality = modality
        
        if modality == "vector":
            observation_dim = kwargs.get("observation_dim", 4)  # Default for CartPole
            self.buffer = VectorReplayBuffer(
                capacity, observation_dim, batch_size, kwargs.get("seed")
            )
        elif modality in ["vision", "audio", "signal"]:
            # For image-like modalities, use standard replay buffer
            self.buffer = ReplayBuffer(capacity, batch_size, kwargs.get("seed"))
        else:
            raise ValueError(f"Unsupported modality: {modality}")

    def add(
        self,
        observation: Observation,
        action: Action,
        intrinsic_cost: IntrinsicCost,
        next_observation: Observation,
        done: bool,
    ) -> None:
        """Add experience to buffer."""
        self.buffer.add(observation, action, intrinsic_cost, next_observation, done)

    def sample(self, batch_size: Optional[int] = None) -> Dict[str, Any]:
        """Sample batch of experiences."""
        return self.buffer.sample(batch_size)

    def __len__(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)

    def clear(self) -> None:
        """Clear all experiences from buffer."""
        self.buffer.clear()

    def get_stats(self) -> Dict[str, Any]:
        """Get buffer statistics."""
        stats = self.buffer.get_stats()
        stats["modality"] = self.modality
        return stats
