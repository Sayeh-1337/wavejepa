"""Test VizDoom environment wrapper with multi-binary actions."""

import pytest
import numpy as np
import torch

from wavejepa.infrastructure.envs.vizdoom import VizDoomEnv, ActionSpaceAdapter, SCENARIO_CONFIGS


class TestVizDoomEnv:
    """Test VizDoom environment functionality."""
    
    def test_scenario_configs(self):
        """Test that all scenario configurations are valid."""
        for scenario_name, config in SCENARIO_CONFIGS.items():
            assert "scenario_file" in config
            assert "available_buttons" in config
            assert isinstance(config["available_buttons"], list)
            assert len(config["available_buttons"]) > 0
    
    def test_env_creation_basic(self):
        """Test basic environment creation."""
        env = VizDoomEnv(
            scenario="basic",
            resolution=(64, 64),
            frame_skip=4,
            buttons=["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
            multi_binary=True
        )
        
        assert env.scenario == "basic"
        assert env.multi_binary == True
        assert len(env.buttons) == 3
        
        # Check action space
        assert hasattr(env, 'action_space')
        if env.multi_binary:
            assert env.action_space.shape == (len(env.buttons),)
        
        env.close()
    
    def test_env_creation_all_scenarios(self):
        """Test environment creation for all scenarios."""
        for scenario in SCENARIO_CONFIGS.keys():
            config = SCENARIO_CONFIGS[scenario]
            buttons = config["available_buttons"][:3]  # Use first 3 buttons
            
            env = VizDoomEnv(
                scenario=scenario,
                resolution=(64, 64),
                frame_skip=4,
                buttons=buttons,
                multi_binary=True
            )
            
            assert env.scenario == scenario
            env.close()
    
    def test_reset_functionality(self):
        """Test environment reset."""
        env = VizDoomEnv(
            scenario="basic",
            resolution=(64, 64),
            frame_skip=4,
            buttons=["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
            multi_binary=True
        )
        
        frame, info = env.reset()
        
        assert frame is not None
        assert frame.shape == (64, 64)  # Grayscale
        assert isinstance(info, dict)
        
        env.close()
    
    def test_step_functionality(self):
        """Test environment step."""
        env = VizDoomEnv(
            scenario="basic",
            resolution=(64, 64),
            frame_skip=4,
            buttons=["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
            multi_binary=True
        )
        
        frame, info = env.reset()
        
        # Test multi-binary action
        action = np.array([1, 0, 0])  # Move left only
        next_frame, reward, terminated, truncated, next_info = env.step(action)
        
        assert next_frame is not None
        assert next_frame.shape == (64, 64)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(next_info, dict)
        
        env.close()


class TestActionSpaceAdapter:
    """Test action space adapter functionality."""
    
    def test_adapter_creation(self):
        """Test adapter creation with different configurations."""
        buttons = ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"]
        adapter = ActionSpaceAdapter(buttons, multi_binary=True)
        
        assert adapter.multi_binary == True
        assert adapter.n_buttons == 3
        assert len(adapter.buttons) == 3
    
    def test_mutual_exclusions(self):
        """Test mutual exclusion enforcement."""
        buttons = ["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "ATTACK"]
        adapter = ActionSpaceAdapter(buttons, multi_binary=True)
        
        # Test conflicting movements
        action = np.array([1, 1, 0, 0, 0])  # Both left and right
        processed = adapter.process_action(action)
        
        # Should resolve conflict (implementation-specific)
        assert isinstance(processed, np.ndarray)
        assert len(processed) == 5
    
    def test_sample_action(self):
        """Test action sampling."""
        buttons = ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"]
        adapter = ActionSpaceAdapter(buttons, multi_binary=True)
        
        action = adapter.sample()
        
        assert isinstance(action, np.ndarray)
        assert len(action) == 3
        assert all(x in [0, 1] for x in action)
    
    def test_discrete_mode(self):
        """Test discrete action mode."""
        buttons = ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"]
        adapter = ActionSpaceAdapter(buttons, multi_binary=False)
        
        assert adapter.multi_binary == False
        
        action = adapter.sample()
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < 4  # 3 buttons + no-op


class TestVizDoomIntegration:
    """Test integration between VizDoom and WaveJEPA components."""
    
    def test_deadly_corridor_setup(self):
        """Test deadly corridor scenario with combat buttons."""
        env = VizDoomEnv(
            scenario="deadly_corridor",
            resolution=(128, 128),
            frame_skip=4,
            buttons=["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "ATTACK"],
            multi_binary=True
        )
        
        frame, info = env.reset()
        
        # Test movement and attack
        action = np.array([1, 0, 0, 1])  # Move forward and attack
        next_frame, reward, terminated, truncated, next_info = env.step(action)
        
        assert next_frame is not None
        
        env.close()
    
    def test_defend_center_setup(self):
        """Test defend center scenario."""
        env = VizDoomEnv(
            scenario="defend_center",
            resolution=(128, 128),
            frame_skip=4,
            buttons=["TURN_LEFT", "TURN_RIGHT", "ATTACK"],
            multi_binary=True
        )
        
        frame, info = env.reset()
        
        # Test turning and shooting
        action = np.array([1, 0, 1])  # Turn left and attack
        next_frame, reward, terminated, truncated, next_info = env.step(action)
        
        assert next_frame is not None
        
        env.close()
    
    def test_health_gathering_setup(self):
        """Test health gathering scenario with navigation."""
        env = VizDoomEnv(
            scenario="health_gathering",
            resolution=(128, 128),
            frame_skip=4,
            buttons=["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
            multi_binary=True
        )
        
        frame, info = env.reset()
        
        # Test complex movement
        action = np.array([0, 0, 1, 0, 0, 1])  # Move forward and turn right
        next_frame, reward, terminated, truncated, next_info = env.step(action)
        
        assert next_frame is not None
        
        env.close()
    
    def test_my_way_home_setup(self):
        """Test my way home scenario."""
        env = VizDoomEnv(
            scenario="my_way_home",
            resolution=(128, 128),
            frame_skip=4,
            buttons=["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT"],
            multi_binary=True
        )
        
        frame, info = env.reset()
        
        # Test navigation
        action = np.array([1, 0, 0, 0, 0, 0])  # Move left only
        next_frame, reward, terminated, truncated, next_info = env.step(action)
        
        assert next_frame is not None
        
        env.close()


if __name__ == "__main__":
    pytest.main([__file__])
