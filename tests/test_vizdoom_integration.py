"""Integration test for enhanced VizDoom environment with superintelligence agent."""

import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch, MagicMock
from typing import List

from wavejepa.infrastructure.envs.vizdoom import (
    VizDoomEnv, WaypointProvider, Waypoint, GameState, 
    create_vizdoom_env, SCENARIO_CONFIGS
)
from wavejepa.application.superintelligence_agent import SuperintelligenceAgent
from wavejepa.domain.interfaces import (
    EnemyKilled, TookDamage, HealthLow, AmmoLow, 
    WaypointReached, ScenarioCompleted
)


class TestVizDoomSuperintelligenceIntegration:
    """Test integration between enhanced VizDoom environment and superintelligence agent."""
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VIZDOOM_AVAILABLE', True)
    @patch('wavejepa.infrastructure.envs.vizdoom.vzd')
    def test_environment_agent_integration(self, mock_vzd):
        """Test integration between VizDoom environment and superintelligence agent."""
        # Mock ViZDoom components
        mock_game = Mock()
        mock_vzd.DoomGame.return_value = mock_game
        mock_vzd.scenarios_path = "/path/to/scenarios"
        mock_vzd.ScreenResolution.RES_128X128 = "RES_128X128"
        mock_vzd.ScreenFormat.GRAY8 = "GRAY8"
        mock_vzd.Button.MOVE_LEFT = "MOVE_LEFT"
        mock_vzd.Button.MOVE_RIGHT = "MOVE_RIGHT"
        mock_vzd.Button.ATTACK = "ATTACK"
        mock_vzd.GameVariable.HEALTH = "HEALTH"
        mock_vzd.GameVariable.AMMO2 = "AMMO2"
        mock_vzd.GameVariable.KILLCOUNT = "KILLCOUNT"
        mock_vzd.GameVariable.POSITION_X = "POSITION_X"
        mock_vzd.GameVariable.POSITION_Y = "POSITION_Y"
        mock_vzd.GameVariable.POSITION_Z = "POSITION_Z"
        mock_vzd.GameVariable.SELECTED_WEAPON = "SELECTED_WEAPON"
        
        # Mock file existence
        with patch('os.path.exists', return_value=True):
            # Create environment
            env = VizDoomEnv(scenario="basic", resolution=128)
            
            # Mock agent components
            mock_encoder = Mock()
            mock_encoder.parameters.return_value = [torch.nn.Parameter(torch.randn(1))]
            mock_encoder.output_shape = (128, 12, 12)
            mock_encoder.encode.return_value = torch.randn(1, 128, 12, 12)
            
            mock_world_model = Mock()
            mock_world_model.parameters.return_value = [torch.nn.Parameter(torch.randn(1))]
            mock_world_model.predict.return_value = torch.randn(1, 128, 12, 12)
            
            mock_intrinsic_cost = Mock()
            mock_intrinsic_cost.compute.return_value = 0.0
            mock_intrinsic_cost.is_immutable = False
            
            mock_critic = Mock()
            mock_critic.parameters.return_value = [torch.nn.Parameter(torch.randn(1))]
            mock_critic.return_value = (0.0, 0.0)
            
            mock_memory = Mock()
            mock_memory.size.return_value = 0
            mock_memory.add_episode = Mock()
            
            mock_planner = Mock()
            mock_planner.propose.return_value = 0
            
            mock_configurator = Mock()
            mock_config = Mock()
            mock_config.world_model.n_buttons = 7
            mock_config.grid.channels = 128
            mock_config.grid.height = 12
            mock_config.grid.width = 12
            mock_config.world_model.action_dim = 7
            mock_config.training.device = "cpu"
            mock_config.training.vit_lr = 1e-4
            mock_config.training.world_model_lr = 1e-4
            mock_config.training.critic_lr = 1e-4
            # Add missing skills config attributes
            mock_config.skills = Mock()
            mock_config.skills.max_skills = 200
            mock_config.skills.skill_length = 5
            
            # Add missing training config attributes
            mock_config.training.aux_weight = 0.1
            mock_config.training.gradient_clip = 1.0
            
            # Add missing critic config attributes
            mock_config.critic = Mock()
            mock_config.critic.gamma = 0.99
            mock_config.critic.value_loss_weight = 1.0
            mock_config.critic.ic_loss_weight = 1.0
            
            # Add missing self_evaluation config attributes
            mock_config.self_evaluation = Mock()
            mock_config.self_evaluation.evaluation_interval = 1000
            
            # Add missing adversarial_evaluation config attributes
            mock_config.adversarial_evaluation = Mock()
            mock_config.adversarial_evaluation.enabled = False
            mock_config.adversarial_evaluation.epsilon = 0.1
            
            # Add missing llm config attributes
            mock_config.llm = Mock()
            mock_config.llm.enabled = False
            
            # Add missing environment config attributes
            mock_config.environment = Mock()
            mock_config.environment.name = "vizdoom"
            mock_config.environment.max_episode_steps = 1000
            
            # Create agent
            agent = SuperintelligenceAgent(
                encoder=mock_encoder,
                world_model=mock_world_model,
                intrinsic_cost=mock_intrinsic_cost,
                critic=mock_critic,
                memory=mock_memory,
                planner=mock_planner,
                configurator=mock_configurator,
                config=mock_config
            )
            
            # Set up environment integration
            agent.setup_environment_integration(env)
            
            # Verify integration
            assert env.event_callback is not None
            assert agent.event_bus is not None
            assert agent.goal_manager is not None
            assert agent.state_machine is not None
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VIZDOOM_AVAILABLE', True)
    @patch('wavejepa.infrastructure.envs.vizdoom.vzd')
    def test_event_flow(self, mock_vzd):
        """Test event flow from environment to agent."""
        # Mock ViZDoom components
        mock_game = Mock()
        mock_vzd.DoomGame.return_value = mock_game
        mock_vzd.scenarios_path = "/path/to/scenarios"
        mock_vzd.ScreenResolution.RES_128X128 = "RES_128X128"
        mock_vzd.ScreenFormat.GRAY8 = "GRAY8"
        mock_vzd.Button.MOVE_LEFT = "MOVE_LEFT"
        mock_vzd.Button.MOVE_RIGHT = "MOVE_RIGHT"
        mock_vzd.Button.ATTACK = "ATTACK"
        mock_vzd.GameVariable.HEALTH = "HEALTH"
        mock_vzd.GameVariable.AMMO2 = "AMMO2"
        mock_vzd.GameVariable.KILLCOUNT = "KILLCOUNT"
        mock_vzd.GameVariable.POSITION_X = "POSITION_X"
        mock_vzd.GameVariable.POSITION_Y = "POSITION_Y"
        mock_vzd.GameVariable.POSITION_Z = "POSITION_Z"
        mock_vzd.GameVariable.SELECTED_WEAPON = "SELECTED_WEAPON"
        
        # Mock file existence
        with patch('os.path.exists', return_value=True):
            # Create environment
            env = VizDoomEnv(scenario="basic", resolution=128)
            
            # Track events received
            events_received = []
            
            def event_callback(event):
                events_received.append(event)
            
            env.set_event_callback(event_callback)
            
            # Simulate game state changes
            env.previous_state = GameState(kill_count=0, health=100.0, ammo=50.0)
            env.current_state = GameState(kill_count=2, health=80.0, ammo=5.0)
            
            # Trigger event emission
            env._check_and_emit_events()
            
            # Verify events were emitted
            assert len(events_received) >= 1
            
            # Check for specific events
            event_types = [type(event) for event in events_received]
            assert EnemyKilled in event_types
            assert TookDamage in event_types
            assert AmmoLow in event_types
    
    def test_waypoint_navigation_integration(self):
        """Test waypoint navigation integration."""
        # Create waypoint provider
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("mid", 50.0, 0.0, 0.0, "Midpoint"),
            Waypoint("end", 100.0, 0.0, 0.0, "End position", is_exit=True)
        ]
        provider = WaypointProvider("test_scenario", waypoints)
        
        # Simulate navigation
        assert provider.get_current_waypoint().id == "start"
        assert provider.get_progress() == 0.0
        
        # Move to first waypoint
        assert provider.is_waypoint_reached((0.0, 0.0, 0.0))
        provider.advance_waypoint()
        
        assert provider.get_current_waypoint().id == "mid"
        assert provider.get_progress() == pytest.approx(1/3, rel=1e-6)
        
        # Move to second waypoint
        assert provider.is_waypoint_reached((50.0, 0.0, 0.0))
        provider.advance_waypoint()
        
        assert provider.get_current_waypoint().id == "end"
        assert provider.get_progress() == pytest.approx(2/3, rel=1e-6)
        
        # Move to final waypoint
        assert provider.is_waypoint_reached((100.0, 0.0, 0.0))
        provider.advance_waypoint()
        
        assert provider.get_current_waypoint() is None
        assert provider.get_progress() == 1.0
    
    def test_scenario_configs_integration(self):
        """Test scenario configurations integration."""
        # Test that all scenarios have proper waypoint configurations
        for scenario_name, config in SCENARIO_CONFIGS.items():
            assert "waypoints" in config
            assert isinstance(config["waypoints"], list)
            assert len(config["waypoints"]) > 0
            
            # Test waypoint provider creation
            provider = WaypointProvider(scenario_name)
            assert provider.scenario == scenario_name
            assert len(provider.waypoints) == len(config["waypoints"])
            
            # Test that first waypoint is always start
            first_waypoint = provider.waypoints[0]
            assert "start" in first_waypoint.id.lower() or first_waypoint.id == "center"
            
            # Test that scenarios with exits have exit waypoints
            if "exit" in scenario_name.lower() or "home" in scenario_name.lower():
                exit_waypoints = [wp for wp in provider.waypoints if wp.is_exit]
                assert len(exit_waypoints) > 0
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VIZDOOM_AVAILABLE', True)
    @patch('wavejepa.infrastructure.envs.vizdoom.vzd')
    def test_game_state_accessors(self, mock_vzd):
        """Test game state accessor methods."""
        # Mock ViZDoom components
        mock_game = Mock()
        mock_vzd.DoomGame.return_value = mock_game
        mock_vzd.scenarios_path = "/path/to/scenarios"
        mock_vzd.ScreenResolution.RES_128X128 = "RES_128X128"
        mock_vzd.ScreenFormat.GRAY8 = "GRAY8"
        mock_vzd.Button.MOVE_LEFT = "MOVE_LEFT"
        mock_vzd.Button.MOVE_RIGHT = "MOVE_RIGHT"
        mock_vzd.Button.ATTACK = "ATTACK"
        mock_vzd.GameVariable.HEALTH = "HEALTH"
        mock_vzd.GameVariable.AMMO2 = "AMMO2"
        mock_vzd.GameVariable.KILLCOUNT = "KILLCOUNT"
        mock_vzd.GameVariable.POSITION_X = "POSITION_X"
        mock_vzd.GameVariable.POSITION_Y = "POSITION_Y"
        mock_vzd.GameVariable.POSITION_Z = "POSITION_Z"
        mock_vzd.GameVariable.SELECTED_WEAPON = "SELECTED_WEAPON"
        
        # Mock file existence
        with patch('os.path.exists', return_value=True):
            env = VizDoomEnv(scenario="basic", resolution=128)
            
            # Set up mock game state
            env.current_state = GameState(
                health=75.0,
                ammo=25.0,
                kill_count=3,
                position=(10.0, 20.0, 30.0),
                selected_weapon=2,
                items={"key_1": 1}
            )
            
            # Test accessors
            assert env.get_health() == 75.0
            assert env.get_ammo() == 25.0
            assert env.get_kill_count() == 3
            assert env.get_position() == (10.0, 20.0, 30.0)
            assert env.get_selected_weapon() == 2
            assert env.get_items() == {"key_1": 1}
            
            # Test waypoint provider access
            waypoint_provider = env.get_waypoint_provider()
            assert waypoint_provider is not None
            assert waypoint_provider.scenario == "basic"


if __name__ == "__main__":
    pytest.main([__file__])
