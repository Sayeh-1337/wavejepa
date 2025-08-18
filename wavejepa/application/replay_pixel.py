"""Pixel-based replay buffer for vision modality."""

import logging
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class PixelReplayBuffer:
    """Replay buffer optimized for storing pixel observations with frame stacking."""

    def __init__(
        self,
        capacity: int,
        H: int = 96,
        W: int = 96,
        K: int = 4,
        batch_size: int = 32,
        seed: Optional[int] = None,
        multi_binary: bool = False,
        n_buttons: int = 7,
    ) -> None:
        """Initialize pixel replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            H: Frame height
            W: Frame width  
            K: Number of stacked frames
            batch_size: Default batch size for sampling
            seed: Random seed for reproducible sampling
            multi_binary: Whether to use multi-binary action space
            n_buttons: Number of buttons for multi-binary actions
        """
        self.capacity = capacity
        self.H = H
        self.W = W
        self.K = K
        self.batch_size = batch_size
        self.multi_binary = multi_binary
        self.n_buttons = n_buttons
        
        # Pre-allocate arrays for memory efficiency
        # Store as uint8 to save memory, convert to float on sampling
        self.observations = np.zeros((capacity, K, H, W), dtype=np.uint8)
        
        # Action storage depends on action space type
        if multi_binary:
            self.actions = np.zeros((capacity, n_buttons), dtype=np.int32)
        else:
            self.actions = np.zeros(capacity, dtype=np.int32)
            
        self.intrinsic_costs = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, K, H, W), dtype=np.uint8)
        self.dones = np.zeros(capacity, dtype=bool)
        
        # Buffer management
        self.ptr = 0
        self.size = 0
        
        # Random state
        if seed is not None:
            np.random.seed(seed)
        
        logger.info(
            f"PixelReplayBuffer initialized: capacity={capacity}, "
            f"shape=({K},{H},{W}), batch_size={batch_size}"
        )

    def add(
        self,
        observation: np.ndarray,
        action: int,
        intrinsic_cost: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        """Add experience to buffer.
        
        Args:
            observation: Current stacked frames as uint8 (K, H, W)
            action: Action taken (integer)
            intrinsic_cost: Intrinsic cost incurred
            next_observation: Next stacked frames as uint8 (K, H, W)  
            done: Whether episode ended
        """
        # Ensure observations are uint8 numpy arrays
        obs = self._ensure_uint8_array(observation)
        next_obs = self._ensure_uint8_array(next_observation)
        
        # Validate shapes
        expected_shape = (self.K, self.H, self.W)
        if obs.shape != expected_shape:
            raise ValueError(f"Observation shape {obs.shape} != expected {expected_shape}")
        if next_obs.shape != expected_shape:
            raise ValueError(f"Next observation shape {next_obs.shape} != expected {expected_shape}")
        
        # Store in pre-allocated arrays
        self.observations[self.ptr] = obs
        
        # Handle action storage based on action space type
        if self.multi_binary:
            # Ensure action is numpy array of correct shape
            if isinstance(action, np.ndarray):
                if action.shape == (self.n_buttons,):
                    self.actions[self.ptr] = action.astype(np.int32)
                else:
                    # Reshape or pad/truncate to correct size
                    padded_action = np.zeros(self.n_buttons, dtype=np.int32)
                    copy_len = min(action.size, self.n_buttons)  # Use .size instead of len() for numpy arrays
                    padded_action[:copy_len] = action.flatten()[:copy_len].astype(np.int32)
                    self.actions[self.ptr] = padded_action
            elif isinstance(action, (list, tuple)):
                # Handle list/tuple actions
                action_array = np.array(action, dtype=np.int32)
                if action_array.size == self.n_buttons:
                    self.actions[self.ptr] = action_array
                else:
                    # Pad or truncate
                    padded_action = np.zeros(self.n_buttons, dtype=np.int32)
                    copy_len = min(action_array.size, self.n_buttons)
                    padded_action[:copy_len] = action_array[:copy_len]
                    self.actions[self.ptr] = padded_action
            elif isinstance(action, (int, np.integer)):
                # Single discrete action converted to multi-hot
                padded_action = np.zeros(self.n_buttons, dtype=np.int32)
                if 0 <= action < self.n_buttons:
                    padded_action[action] = 1
                self.actions[self.ptr] = padded_action
            else:
                # Convert from other formats (tensor, etc.)
                try:
                    action_array = np.array(action, dtype=np.int32)
                    if action_array.size == self.n_buttons:
                        self.actions[self.ptr] = action_array.reshape(self.n_buttons)
                    else:
                        # Pad or truncate
                        padded_action = np.zeros(self.n_buttons, dtype=np.int32)
                        copy_len = min(action_array.size, self.n_buttons)
                        padded_action[:copy_len] = action_array.flatten()[:copy_len]
                        self.actions[self.ptr] = padded_action
                except (ValueError, TypeError):
                    # Fallback: create zero action
                    self.actions[self.ptr] = np.zeros(self.n_buttons, dtype=np.int32)
        else:
            # Discrete action - convert to scalar int
            if isinstance(action, np.ndarray):
                if action.size == 1:
                    self.actions[self.ptr] = int(action.item())
                else:
                    # Take first element or first active button
                    active_buttons = np.where(action > 0.5)[0]
                    self.actions[self.ptr] = int(active_buttons[0]) if len(active_buttons) > 0 else 0
            else:
                self.actions[self.ptr] = int(action)
                
        self.intrinsic_costs[self.ptr] = float(intrinsic_cost)
        self.next_observations[self.ptr] = next_obs
        self.dones[self.ptr] = bool(done)
        
        # Update pointers
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
        logger.debug(f"Added experience: ptr={self.ptr-1}, size={self.size}")

    def sample(self, batch_size: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """Sample batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Dictionary with batched experiences as float tensors [0, 1]
            
        Raises:
            ValueError: If buffer doesn't have enough experiences
        """
        if batch_size is None:
            batch_size = self.batch_size
            
        if self.size < batch_size:
            raise ValueError(
                f"Buffer has {self.size} experiences, "
                f"but {batch_size} requested"
            )
        
        # Sample random indices
        indices = np.random.choice(self.size, size=batch_size, replace=False)
        
        # Extract batches and convert to float tensors [0, 1]
        batch_obs = torch.from_numpy(self.observations[indices]).float() / 255.0
        
        # Handle action batch based on action space type
        if self.multi_binary:
            batch_actions = torch.from_numpy(self.actions[indices]).float()  # (B, n_buttons) as float
        else:
            batch_actions = torch.from_numpy(self.actions[indices]).long()   # (B,) as long
            
        batch_costs = torch.from_numpy(self.intrinsic_costs[indices]).float()
        batch_next_obs = torch.from_numpy(self.next_observations[indices]).float() / 255.0
        batch_dones = torch.from_numpy(self.dones[indices]).float()
        
        return {
            "observations": batch_obs,  # (B, K, H, W) in [0, 1]
            "actions": batch_actions,   # (B,) as long or (B, n_buttons) as float
            "intrinsic_costs": batch_costs,  # (B,) as float
            "next_observations": batch_next_obs,  # (B, K, H, W) in [0, 1]
            "dones": batch_dones,       # (B,) as float
        }

    def _ensure_uint8_array(self, data: Any) -> np.ndarray:
        """Convert input to uint8 numpy array.
        
        Args:
            data: Input data (tensor, array, etc.)
            
        Returns:
            Uint8 numpy array
        """
        if isinstance(data, torch.Tensor):
            # Convert tensor to numpy
            if data.dtype == torch.float32 or data.dtype == torch.float64:
                # Assume data is in [0, 1] range
                array = (data.detach().cpu().numpy() * 255).astype(np.uint8)
            else:
                array = data.detach().cpu().numpy().astype(np.uint8)
        elif isinstance(data, np.ndarray):
            if data.dtype == np.float32 or data.dtype == np.float64:
                # Assume data is in [0, 1] range
                array = (data * 255).astype(np.uint8)
            else:
                array = data.astype(np.uint8)
        else:
            # Try to convert to numpy array
            array = np.array(data, dtype=np.uint8)
        
        return array

    def __len__(self) -> int:
        """Get current buffer size."""
        return self.size

    def clear(self) -> None:
        """Clear all experiences from buffer."""
        self.ptr = 0
        self.size = 0
        logger.debug("PixelReplayBuffer cleared")

    def get_stats(self) -> Dict[str, Any]:
        """Get buffer statistics.
        
        Returns:
            Dictionary with buffer statistics
        """
        if self.size == 0:
            return {
                "size": 0,
                "capacity": self.capacity,
                "utilization": 0.0,
                "avg_intrinsic_cost": 0.0,
                "avg_episode_length": 0.0,
                "num_episodes": 0,
                "memory_usage_mb": 0.0,
            }
        
        # Calculate statistics from stored data
        costs = self.intrinsic_costs[:self.size]
        dones = self.dones[:self.size]
        
        num_episodes = np.sum(dones) if np.sum(dones) > 0 else 1
        avg_episode_length = self.size / num_episodes
        
        # Estimate memory usage (in MB)
        bytes_per_obs = self.K * self.H * self.W * 1  # uint8 = 1 byte
        total_obs_bytes = self.capacity * bytes_per_obs * 2  # obs + next_obs
        other_bytes = self.capacity * (4 + 4 + 1)  # action + cost + done
        total_bytes = total_obs_bytes + other_bytes
        memory_usage_mb = total_bytes / (1024 * 1024)
        
        return {
            "size": self.size,
            "capacity": self.capacity,
            "utilization": self.size / self.capacity,
            "avg_intrinsic_cost": float(np.mean(costs)),
            "avg_episode_length": avg_episode_length,
            "num_episodes": int(num_episodes),
            "memory_usage_mb": memory_usage_mb,
            "shape": (self.K, self.H, self.W),
        }

    def get_state(self) -> Dict[str, Any]:
        """Get current buffer state for checkpointing.
        
        Returns:
            Dictionary with buffer state information
        """
        return self.get_stats()

    def get_random_batch_tensor(self, batch_size: int) -> torch.Tensor:
        """Get random batch as single tensor for quick testing.
        
        Args:
            batch_size: Batch size
            
        Returns:
            Random batch of observations as tensor (B, K, H, W)
        """
        if self.size < batch_size:
            batch_size = self.size
            
        indices = np.random.choice(self.size, size=batch_size, replace=False)
        batch = self.observations[indices]
        
        return torch.from_numpy(batch).float() / 255.0

    def save_buffer_sample(self, filepath: str, num_samples: int = 100) -> None:
        """Save sample of buffer contents for debugging/analysis.
        
        Args:
            filepath: Path to save sample
            num_samples: Number of samples to save
        """
        if self.size == 0:
            logger.warning("Cannot save sample from empty buffer")
            return
            
        # Sample indices
        sample_size = min(num_samples, self.size)
        indices = np.random.choice(self.size, size=sample_size, replace=False)
        
        # Extract sample data
        sample_data = {
            "observations": self.observations[indices],
            "actions": self.actions[indices],
            "intrinsic_costs": self.intrinsic_costs[indices],
            "next_observations": self.next_observations[indices], 
            "dones": self.dones[indices],
            "metadata": {
                "buffer_size": self.size,
                "buffer_capacity": self.capacity,
                "shape": (self.K, self.H, self.W),
                "sample_size": sample_size,
            }
        }
        
        # Save using numpy
        np.savez_compressed(filepath, **sample_data)
        logger.info(f"Saved buffer sample ({sample_size} experiences) to {filepath}")

    def load_buffer_sample(self, filepath: str) -> None:
        """Load buffer data from saved sample (for testing/debugging).
        
        Args:
            filepath: Path to load sample from
        """
        try:
            data = np.load(filepath, allow_pickle=True)
            
            # Load sample data into buffer
            sample_size = data["observations"].shape[0]
            
            if sample_size > self.capacity:
                logger.warning(
                    f"Sample size {sample_size} > buffer capacity {self.capacity}, "
                    f"truncating to {self.capacity}"
                )
                sample_size = self.capacity
            
            # Clear and load data
            self.clear()
            
            self.observations[:sample_size] = data["observations"][:sample_size]
            self.actions[:sample_size] = data["actions"][:sample_size]
            self.intrinsic_costs[:sample_size] = data["intrinsic_costs"][:sample_size]
            self.next_observations[:sample_size] = data["next_observations"][:sample_size]
            self.dones[:sample_size] = data["dones"][:sample_size]
            
            self.size = sample_size
            self.ptr = sample_size % self.capacity
            
            logger.info(f"Loaded buffer sample ({sample_size} experiences) from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load buffer sample: {e}")
            raise
