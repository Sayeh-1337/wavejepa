"""Tests for VizDoom environment wrapper."""

import pytest
import numpy as np

try:
    import vizdoom as vzd
    from wavejepa.infrastructure.envs.vizdoom import VizDoomEnv, create_vizdoom_env
    VIZDOOM_AVAILABLE = True
except ImportError:
    VIZDOOM_AVAILABLE = False


@pytest.mark.skipif(not VIZDOOM_AVAILABLE, reason="VizDoom not installed")
class TestVizDoomEnv:
    """Test VizDoom environment wrapper."""

    def test_env_creation(self):
        """Test basic environment creation."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(64, 64),
            frame_skip=1,
            grayscale=True,
            seed=42
        )
        
        assert env.action_space.n == 3  # LEFT, RIGHT, ATTACK
        assert env.observation_space.shape == (64, 64)
        assert env.scenario == "basic.wad"
        assert env.frame_skip == 1
        assert env.grayscale is True
        
        env.close()

    def test_env_reset(self):
        """Test environment reset."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            grayscale=True,
            seed=42
        )
        
        obs, info = env.reset()
        
        # Check observation shape and type
        assert obs.shape == (128, 128)
        assert obs.dtype == np.uint8
        assert 0 <= obs.min() <= obs.max() <= 255
        
        # Check info keys (environment returns additional tracking info)
        expected_keys = {"health", "ammo", "damage_taken", "ammo_used", "frame_delta", 
                        "prev_health", "prev_ammo", "episode_step", "ic_preset"}
        assert set(info.keys()) == expected_keys
        
        # Check initial values
        assert info["health"] >= 0
        assert info["ammo"] >= 0
        assert info["damage_taken"] == 0.0
        assert info["ammo_used"] == 0.0
        assert info["frame_delta"] == 0.0
        
        env.close()

    def test_env_step(self):
        """Test environment step function."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=2,
            grayscale=True,
            seed=42
        )
        
        obs, info = env.reset()
        
        # Test all actions
        for action in range(3):
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            
            # Check observation
            assert next_obs.shape == (128, 128)
            assert next_obs.dtype == np.uint8
            
            # Check reward and done flags
            assert isinstance(reward, (int, float))
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            
            # Check info keys (environment returns additional tracking info)
            expected_keys = {"health", "ammo", "damage_taken", "ammo_used", "frame_delta", 
                            "prev_health", "prev_ammo", "episode_step", "ic_preset"}
            assert set(next_info.keys()) == expected_keys
            
            # Check info values
            assert next_info["health"] >= 0
            assert next_info["ammo"] >= 0
            assert next_info["damage_taken"] >= 0
            assert next_info["ammo_used"] >= 0
            assert next_info["frame_delta"] >= 0
            
            if not (terminated or truncated):
                obs = next_obs
                info = next_info
            else:
                break
        
        env.close()

    def test_random_episode(self):
        """Test running a random episode."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(96, 96),
            frame_skip=4,
            grayscale=True,
            seed=42
        )
        
        obs, info = env.reset()
        
        total_reward = 0
        steps = 0
        max_steps = 100  # Limit steps for test
        
        while steps < max_steps:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            steps += 1
            
            if terminated or truncated:
                break
        
        assert steps > 0
        assert isinstance(total_reward, (int, float))
        
        # Test that we can reset after episode
        obs, info = env.reset()
        assert obs.shape == (96, 96)
        
        env.close()

    def test_frame_delta_calculation(self):
        """Test frame delta calculation."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(64, 64),
            grayscale=True,
            seed=42
        )
        
        obs, info = env.reset()
        assert info["frame_delta"] == 0.0  # First frame has no delta
        
        # Take a few steps and check frame deltas
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(0)  # LEFT action
            
            # Frame delta should be non-negative
            assert info["frame_delta"] >= 0.0
            
            if terminated or truncated:
                break
        
        env.close()

    def test_rgb_mode(self):
        """Test RGB color mode."""
        env = VizDoomEnv(
            scenario="basic.wad",
            resolution=(64, 64),
            grayscale=False,  # RGB mode
            seed=42
        )
        
        assert env.observation_space.shape == (64, 64, 3)
        
        obs, info = env.reset()
        assert obs.shape == (64, 64, 3)
        assert obs.dtype == np.uint8
        
        obs, _, _, _, _ = env.step(0)
        assert obs.shape == (64, 64, 3)
        
        env.close()

    def test_invalid_action(self):
        """Test handling of invalid actions."""
        env = VizDoomEnv(scenario="basic.wad", seed=42)
        
        env.reset()
        
        with pytest.raises((ValueError, TypeError)):
            env.step(-1)  # Invalid action
        
        with pytest.raises((ValueError, TypeError)):
            env.step(3)   # Action out of range
            
        env.close()

    def test_seeding(self):
        """Test environment seeding for reproducibility."""
        # Create two environments with same seed
        env1 = VizDoomEnv(scenario="basic.wad", seed=42)
        env2 = VizDoomEnv(scenario="basic.wad", seed=42)
        
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        
        # Initial observations should be similar (allowing for small differences)
        assert obs1.shape == obs2.shape
        # Note: Exact equality might not hold due to VizDoom internals
        
        # Take same actions and check consistency
        action = 1
        next_obs1, reward1, done1, _, info1 = env1.step(action)
        next_obs2, reward2, done2, _, info2 = env2.step(action)
        
        assert reward1 == reward2
        assert done1 == done2
        assert info1["health"] == info2["health"]
        
        env1.close()
        env2.close()

    def test_factory_function(self):
        """Test factory function for creating VizDoom environments."""
        env = create_vizdoom_env(
            scenario="basic.wad",
            resolution=(128, 128),
            frame_skip=2,
            grayscale=True,
            seed=123
        )
        
        assert isinstance(env, VizDoomEnv)
        assert env.resolution == (128, 128)
        assert env.frame_skip == 2
        assert env.grayscale is True
        
        obs, info = env.reset()
        assert obs.shape == (128, 128)
        
        env.close()


@pytest.mark.skipif(not VIZDOOM_AVAILABLE, reason="VizDoom not installed")
class TestVizDoomIntegration:
    """Integration tests for VizDoom environment."""

    def test_gymnasium_compatibility(self):
        """Test compatibility with Gymnasium API."""
        env = VizDoomEnv(scenario="basic.wad", seed=42)
        
        # Test Gymnasium API compliance
        obs, info = env.reset(seed=42)
        assert hasattr(env, 'action_space')
        assert hasattr(env, 'observation_space')
        assert hasattr(env.action_space, 'sample')
        
        # Test step API
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Check return types
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        
        env.close()

    def test_long_episode(self):
        """Test running a longer episode to check stability."""
        env = VizDoomEnv(
            scenario="basic.wad",
            frame_skip=4,
            seed=42
        )
        
        obs, info = env.reset()
        
        steps = 0
        max_steps = 500
        episode_rewards = []
        
        while steps < max_steps:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_rewards.append(reward)
            steps += 1
            
            # Check that observation is valid
            assert obs.shape == env.observation_space.shape
            assert obs.dtype == np.uint8
            
            if terminated or truncated:
                break
        
        assert len(episode_rewards) > 0
        
        env.close()


# Utility functions for testing
def create_mock_vizdoom_info():
    """Create mock info dict for testing."""
    return {
        "health": 100.0,
        "ammo": 50.0,
        "damage_taken": 0.0,
        "ammo_used": 0.0,
        "frame_delta": 0.02,
    }


def assert_valid_observation(obs, expected_shape, grayscale=True):
    """Assert that observation is valid."""
    assert isinstance(obs, np.ndarray)
    assert obs.shape == expected_shape
    assert obs.dtype == np.uint8
    
    if grayscale:
        assert len(expected_shape) == 2
    else:
        assert len(expected_shape) == 3 and expected_shape[2] == 3
    
    assert 0 <= obs.min() <= obs.max() <= 255


def assert_valid_info(info):
    """Assert that info dict is valid."""
    required_keys = {"health", "ammo", "damage_taken", "ammo_used", "frame_delta"}
    assert set(info.keys()) == required_keys
    
    assert info["health"] >= 0
    assert info["ammo"] >= 0
    assert info["damage_taken"] >= 0
    assert info["ammo_used"] >= 0
    assert info["frame_delta"] >= 0
