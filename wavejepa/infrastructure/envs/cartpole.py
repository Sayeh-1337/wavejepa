"""CartPole environment wrapper and utilities."""

import logging
from typing import Dict, Any, Tuple, Optional

import gymnasium as gym
import numpy as np
import torch

from wavejepa.config.schemas import EnvironmentConfig
from wavejepa.domain.interfaces import Environment
from wavejepa.domain.types import Observation, Action


logger = logging.getLogger(__name__)


class CartPoleWrapper(Environment):
    """Wrapper for CartPole environment with WaveJEPA interface."""

    def __init__(
        self,
        config: EnvironmentConfig,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize CartPole wrapper.
        
        Args:
            config: Environment configuration
            seed: Random seed for environment
        """
        self.config = config
        self.seed_value = seed
        
        # Create underlying gym environment
        self.env = gym.make(
            config.name,
            max_episode_steps=config.max_episode_steps,
            render_mode=config.render_mode,
            **config.env_kwargs
        )
        
        # Environment info
        self._observation_space = self.env.observation_space
        self._action_space = self.env.action_space
        
        # Episode tracking
        self.episode_count = 0
        self.step_count = 0
        self.total_steps = 0
        
        logger.info(f"CartPole environment initialized: {config.name}")
        logger.info(f"Observation space: {self._observation_space}")
        logger.info(f"Action space: {self._action_space}")

    def reset(self, seed: Optional[int] = None) -> Tuple[Observation, Dict[str, Any]]:
        """Reset environment and return initial observation.
        
        Args:
            seed: Optional seed for this episode
            
        Returns:
            Tuple of (initial observation, info)
        """
        # Use provided seed or instance seed
        reset_seed = seed if seed is not None else self.seed_value
        
        obs, info = self.env.reset(seed=reset_seed)
        
        # Reset episode tracking
        self.step_count = 0
        self.episode_count += 1
        
        # Convert observation to standard format
        observation = self._process_observation(obs)
        
        # Add episode info
        info.update({
            "episode": self.episode_count,
            "episode_step": self.step_count,
        })
        
        logger.debug(f"Environment reset - Episode {self.episode_count}")
        
        return observation, info

    def step(self, action: Action) -> Tuple[Observation, float, bool, bool, Dict]:
        """Take environment step.
        
        Args:
            action: Action to take
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Convert action to gym format
        gym_action = self._process_action(action)
        
        # Take step
        obs, reward, terminated, truncated, info = self.env.step(gym_action)
        
        # Update step counters
        self.step_count += 1
        self.total_steps += 1
        
        # Process observation
        observation = self._process_observation(obs)
        
        # Add step info
        info.update({
            "episode_step": self.step_count,
            "total_steps": self.total_steps,
            "episode": self.episode_count,
        })
        
        logger.debug(
            f"Step {self.step_count}: action={action}, reward={reward:.3f}, "
            f"terminated={terminated}, truncated={truncated}"
        )
        
        return observation, reward, terminated, truncated, info

    def _process_observation(self, obs: np.ndarray) -> Observation:
        """Process gym observation to standard format.
        
        Args:
            obs: Raw gym observation
            
        Returns:
            Processed observation
        """
        # For CartPole, observation is already a vector
        # Convert to torch tensor for consistency
        if isinstance(obs, np.ndarray):
            return torch.from_numpy(obs).float()
        else:
            return torch.tensor(obs).float()

    def _process_action(self, action: Action) -> int:
        """Process action to gym format.
        
        Args:
            action: WaveJEPA action
            
        Returns:
            Gym-compatible action
        """
        if isinstance(action, torch.Tensor):
            return int(action.item())
        elif isinstance(action, (int, np.integer)):
            return int(action)
        else:
            return int(action)

    @property
    def observation_space(self) -> gym.Space:
        """Get observation space."""
        return self._observation_space

    @property
    def action_space(self) -> gym.Space:
        """Get action space."""
        return self._action_space

    def render(self) -> None:
        """Render environment if render mode is set."""
        if self.config.render_mode is not None:
            self.env.render()

    def close(self) -> None:
        """Close environment."""
        self.env.close()
        logger.info("Environment closed")

    def get_stats(self) -> Dict[str, Any]:
        """Get environment statistics.
        
        Returns:
            Dictionary with environment statistics
        """
        return {
            "episode_count": self.episode_count,
            "step_count": self.step_count,
            "total_steps": self.total_steps,
            "max_episode_steps": self.config.max_episode_steps,
            "observation_dim": self._observation_space.shape[0],
            "action_dim": self._action_space.n,
        }


class MockVisionEnvironment(Environment):
    """Mock environment for testing vision modality."""

    def __init__(
        self,
        config: EnvironmentConfig,
        image_size: Tuple[int, int] = (64, 64),
        channels: int = 3,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize mock vision environment.
        
        Args:
            config: Environment configuration
            image_size: Size of generated images (height, width)
            channels: Number of image channels
            seed: Random seed
        """
        self.config = config
        self.image_size = image_size
        self.channels = channels
        self.seed_value = seed
        
        # Mock spaces
        self._observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(channels, *image_size),
            dtype=np.uint8
        )
        self._action_space = gym.spaces.Discrete(4)  # Up, Down, Left, Right
        
        # State
        self.episode_count = 0
        self.step_count = 0
        self.total_steps = 0
        self.current_position = np.array([image_size[0] // 2, image_size[1] // 2])
        
        if seed is not None:
            np.random.seed(seed)
        
        logger.info(f"Mock vision environment initialized: {image_size} x {channels}")

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset environment."""
        if seed is not None:
            np.random.seed(seed)
        
        self.step_count = 0
        self.episode_count += 1
        self.current_position = np.array([
            self.image_size[0] // 2, 
            self.image_size[1] // 2
        ])
        
        return self._generate_observation()

    def step(self, action: Action) -> Tuple[Observation, float, bool, bool, Dict]:
        """Take step in mock environment."""
        # Move based on action (0=up, 1=down, 2=left, 3=right)
        action_int = self._process_action(action)
        
        if action_int == 0:  # Up
            self.current_position[0] = max(0, self.current_position[0] - 1)
        elif action_int == 1:  # Down
            self.current_position[0] = min(
                self.image_size[0] - 1, self.current_position[0] + 1
            )
        elif action_int == 2:  # Left
            self.current_position[1] = max(0, self.current_position[1] - 1)
        elif action_int == 3:  # Right
            self.current_position[1] = min(
                self.image_size[1] - 1, self.current_position[1] + 1
            )
        
        self.step_count += 1
        self.total_steps += 1
        
        # Generate reward (higher for staying in center)
        center = np.array([self.image_size[0] // 2, self.image_size[1] // 2])
        distance = np.linalg.norm(self.current_position - center)
        reward = 1.0 / (1.0 + distance)
        
        # Episode ends after max steps or if too far from center
        terminated = distance > min(self.image_size) // 3
        truncated = self.step_count >= self.config.max_episode_steps
        
        obs = self._generate_observation()
        info = {
            "position": self.current_position.copy(),
            "distance_from_center": distance,
        }
        
        return obs, reward, terminated, truncated, info

    def _generate_observation(self) -> Observation:
        """Generate mock visual observation."""
        # Create random background
        obs = np.random.randint(
            0, 50, 
            size=(self.channels, *self.image_size),
            dtype=np.uint8
        )
        
        # Add bright spot at current position
        y, x = self.current_position
        if 0 <= y < self.image_size[0] and 0 <= x < self.image_size[1]:
            obs[:, y, x] = 255
            
            # Add some surrounding brightness
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < self.image_size[0] and 0 <= nx < self.image_size[1]:
                        obs[:, ny, nx] = min(255, obs[:, ny, nx] + 100)
        
        return torch.from_numpy(obs).float() / 255.0  # Normalize to [0, 1]

    def _process_action(self, action: Action) -> int:
        """Process action to integer."""
        if isinstance(action, torch.Tensor):
            return int(action.item())
        elif isinstance(action, (int, np.integer)):
            return int(action)
        else:
            return int(action)

    @property
    def observation_space(self) -> gym.Space:
        """Get observation space."""
        return self._observation_space

    @property
    def action_space(self) -> gym.Space:
        """Get action space."""
        return self._action_space

    def render(self) -> None:
        """Render current state (placeholder)."""
        print(f"Position: {self.current_position}")

    def close(self) -> None:
        """Close environment (placeholder)."""
        pass


def create_environment(config: EnvironmentConfig, seed: Optional[int] = None) -> Environment:
    """Factory function to create environments.
    
    Args:
        config: Environment configuration
        seed: Random seed
        
    Returns:
        Created environment instance
        
    Raises:
        ValueError: If environment name is not supported
    """
    if config.name in ["CartPole-v1", "CartPole-v0"]:
        return CartPoleWrapper(config, seed)
    elif config.name == "MockVision":
        return MockVisionEnvironment(config, seed=seed)
    else:
        # Try to create generic gym environment
        try:
            env = gym.make(config.name, **config.env_kwargs)
            logger.warning(
                f"Using generic gym wrapper for {config.name}. "
                "Some features may not work correctly."
            )
            # Would need a generic wrapper here
            raise NotImplementedError("Generic gym wrapper not implemented")
        except gym.error.UnregisteredEnv:
            raise ValueError(f"Unsupported environment: {config.name}")
