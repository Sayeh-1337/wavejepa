"""Tests for enhanced VizDoom environment."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from typing import List

from wavejepa.infrastructure.envs.vizdoom import (
    VizDoomEnv, WaypointProvider, Waypoint, GameState, 
    create_vizdoom_env, SCENARIO_CONFIGS
)
from wavejepa.domain.interfaces import (
    EnemyKilled, TookDamage, HealthLow, AmmoLow, 
    WaypointReached, ScenarioCompleted
)


class TestWaypointProvider:
    """Test WaypointProvider functionality."""
    
    def test_waypoint_provider_initialization(self):
        """Test WaypointProvider initialization."""
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("mid", 50.0, 0.0, 0.0, "Midpoint"),
            Waypoint("end", 100.0, 0.0, 0.0, "End position", is_exit=True)
        ]
        provider = WaypointProvider("test_scenario", waypoints)
        
        assert provider.scenario == "test_scenario"
        assert len(provider.waypoints) == 3
        assert provider.current_waypoint_index == 0
        assert len(provider.visited_waypoints) == 0
    
    def test_get_current_waypoint(self):
        """Test getting current waypoint."""
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("end", 100.0, 0.0, 0.0, "End position")
        ]
        provider = WaypointProvider("test", waypoints)
        
        current = provider.get_current_waypoint()
        assert current.id == "start"
        assert current.description == "Starting position"
    
    def test_advance_waypoint(self):
        """Test advancing to next waypoint."""
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("end", 100.0, 0.0, 0.0, "End position")
        ]
        provider = WaypointProvider("test", waypoints)
        
        # Advance to next waypoint
        next_wp = provider.advance_waypoint()
        assert next_wp.id == "end"
        assert "start" in provider.visited_waypoints
        assert provider.current_waypoint_index == 1
    
    def test_is_waypoint_reached(self):
        """Test waypoint reached detection."""
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("target", 50.0, 0.0, 0.0, "Target position")
        ]
        provider = WaypointProvider("test", waypoints)
        
        # At starting waypoint (should be reached)
        assert provider.is_waypoint_reached((0.0, 0.0, 0.0))
        
        # Advance to target waypoint
        provider.advance_waypoint()
        
        # Reached (within threshold) - distance = sqrt((45-50)² + (0-0)² + (0-0)²) = 5.0
        assert provider.is_waypoint_reached((45.0, 0.0, 0.0), threshold=10.0)
        
        # Not reached (outside threshold) - distance = sqrt((35-50)² + (0-0)² + (0-0)²) = 15.0
        assert not provider.is_waypoint_reached((35.0, 0.0, 0.0), threshold=10.0)
    
    def test_can_reach_waypoint(self):
        """Test waypoint accessibility with required keys."""
        waypoint = Waypoint("door", 50.0, 0.0, 0.0, "Door", required_keys=["key_1"])
        provider = WaypointProvider("test", [waypoint])
        
        # Can't reach without key
        assert not provider.can_reach_waypoint(waypoint, {})
        
        # Can reach with key
        assert provider.can_reach_waypoint(waypoint, {"key_1": 1})
    
    def test_get_progress(self):
        """Test progress calculation."""
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("mid", 50.0, 0.0, 0.0, "Midpoint"),
            Waypoint("end", 100.0, 0.0, 0.0, "End position")
        ]
        provider = WaypointProvider("test", waypoints)
        
        # Initial progress
        assert provider.get_progress() == 0.0
        
        # After advancing one waypoint
        provider.advance_waypoint()
        assert provider.get_progress() == pytest.approx(1/3, rel=1e-6)
        
        # After advancing all waypoints
        provider.advance_waypoint()
        provider.advance_waypoint()
        assert provider.get_progress() == 1.0
    
    def test_reset(self):
        """Test waypoint provider reset."""
        waypoints = [
            Waypoint("start", 0.0, 0.0, 0.0, "Starting position"),
            Waypoint("end", 100.0, 0.0, 0.0, "End position")
        ]
        provider = WaypointProvider("test", waypoints)
        
        # Advance and visit waypoints
        provider.advance_waypoint()
        assert provider.current_waypoint_index == 1
        assert len(provider.visited_waypoints) == 1
        
        # Reset
        provider.reset()
        assert provider.current_waypoint_index == 0
        assert len(provider.visited_waypoints) == 0


class TestGameState:
    """Test GameState functionality."""
    
    def test_game_state_initialization(self):
        """Test GameState initialization."""
        state = GameState()
        
        assert state.health == 100.0
        assert state.ammo == 50.0
        assert state.kill_count == 0
        assert state.position == (0.0, 0.0, 0.0)
        assert state.selected_weapon == 0
        assert state.items == {}
        assert state.mission_progress == 0.0
    
    def test_game_state_custom_values(self):
        """Test GameState with custom values."""
        state = GameState(
            health=75.0,
            ammo=25.0,
            kill_count=3,
            position=(10.0, 20.0, 30.0),
            selected_weapon=2,
            items={"key_1": 1, "ammo": 50},
            mission_progress=0.5
        )
        
        assert state.health == 75.0
        assert state.ammo == 25.0
        assert state.kill_count == 3
        assert state.position == (10.0, 20.0, 30.0)
        assert state.selected_weapon == 2
        assert state.items == {"key_1": 1, "ammo": 50}
        assert state.mission_progress == 0.5


class TestVizDoomEnvEnhanced:
    """Test enhanced VizDoom environment."""
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VIZDOOM_AVAILABLE', True)
    @patch('wavejepa.infrastructure.envs.vizdoom.vzd')
    def test_enhanced_env_initialization(self, mock_vzd):
        """Test enhanced environment initialization."""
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
        
        assert env.scenario == "basic"
        assert env.waypoint_provider is not None
        assert len(env.waypoint_provider.waypoints) > 0
        assert env.event_callback is None
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VIZDOOM_AVAILABLE', True)
    @patch('wavejepa.infrastructure.envs.vizdoom.vzd')
    def test_event_callback_integration(self, mock_vzd):
        """Test event callback integration."""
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
            events_received = []
            
            def event_callback(event):
                events_received.append(event)
            
            env = VizDoomEnv(
                scenario="basic", 
                resolution=128,
                event_callback=event_callback
            )
            
            assert env.event_callback == event_callback
    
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
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VIZDOOM_AVAILABLE', True)
    @patch('wavejepa.infrastructure.envs.vizdoom.vzd')
    def test_event_emission(self, mock_vzd):
        """Test event emission functionality."""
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
            events_received = []
            
            def event_callback(event):
                events_received.append(event)
            
            env = VizDoomEnv(
                scenario="basic", 
                resolution=128,
                event_callback=event_callback
            )
            
            # Test enemy killed event
            env.previous_state = GameState(kill_count=0, position=(0.0, 0.0, 0.0))
            env.current_state = GameState(kill_count=2, position=(0.0, 0.0, 0.0))
            env._check_and_emit_events()
            
            # Filter for EnemyKilled events only
            enemy_killed_events = [e for e in events_received if isinstance(e, EnemyKilled)]
            assert len(enemy_killed_events) == 1
            assert enemy_killed_events[0].kill_count == 2
            
            # Test damage taken event
            events_received.clear()
            env.previous_state = GameState(health=100.0, position=(0.0, 0.0, 0.0))
            env.current_state = GameState(health=80.0, position=(0.0, 0.0, 0.0))
            env._check_and_emit_events()
            
            # Filter for TookDamage events only
            damage_events = [e for e in events_received if isinstance(e, TookDamage)]
            assert len(damage_events) == 1
            assert damage_events[0].damage == 20.0
            assert damage_events[0].health == 80.0
            
            # Test low health event
            events_received.clear()
            env.previous_state = GameState(health=35.0, position=(0.0, 0.0, 0.0))
            env.current_state = GameState(health=25.0, position=(0.0, 0.0, 0.0))
            env._check_and_emit_events()
            
            # Filter for HealthLow events only
            health_events = [e for e in events_received if isinstance(e, HealthLow)]
            assert len(health_events) == 1
            assert health_events[0].health == 25.0
            assert health_events[0].threshold == 30.0
            
            # Test low ammo event
            events_received.clear()
            env.previous_state = GameState(ammo=15.0, position=(0.0, 0.0, 0.0))
            env.current_state = GameState(ammo=5.0, position=(0.0, 0.0, 0.0))
            env._check_and_emit_events()
            
            # Filter for AmmoLow events only
            ammo_events = [e for e in events_received if isinstance(e, AmmoLow)]
            assert len(ammo_events) == 1
            assert ammo_events[0].ammo == 5.0
            assert ammo_events[0].threshold == 10


class TestScenarioConfigs:
    """Test scenario configurations."""
    
    def test_scenario_configs_have_waypoints(self):
        """Test that all scenario configs have waypoints defined."""
        for scenario_name, config in SCENARIO_CONFIGS.items():
            assert "waypoints" in config
            assert isinstance(config["waypoints"], list)
            assert len(config["waypoints"]) > 0
            
            # Check that waypoints have required fields
            for waypoint in config["waypoints"]:
                assert hasattr(waypoint, 'id')
                assert hasattr(waypoint, 'x')
                assert hasattr(waypoint, 'y')
                assert hasattr(waypoint, 'z')
                assert hasattr(waypoint, 'description')
    
    def test_waypoint_requirements(self):
        """Test waypoint requirements and dependencies."""
        # Check my_way_home scenario which has key requirements
        my_way_home_config = SCENARIO_CONFIGS["my_way_home"]
        waypoints = my_way_home_config["waypoints"]
        
        # Find waypoints with requirements
        door_waypoint = next(wp for wp in waypoints if wp.id == "door_1")
        assert "key_1" in door_waypoint.required_keys
        
        # Test waypoint provider can handle requirements
        provider = WaypointProvider("my_way_home", waypoints)
        
        # Can't reach door without key
        assert not provider.can_reach_waypoint(door_waypoint, {})
        
        # Can reach door with key
        assert provider.can_reach_waypoint(door_waypoint, {"key_1": 1})


class TestFactoryFunction:
    """Test factory function."""
    
    @patch('wavejepa.infrastructure.envs.vizdoom.VizDoomEnv')
    def test_create_vizdoom_env(self, mock_env_class):
        """Test create_vizdoom_env factory function."""
        mock_env = Mock()
        mock_env_class.return_value = mock_env
        
        # Test basic creation
        env = create_vizdoom_env(scenario="basic", resolution=128)
        mock_env_class.assert_called_once()
        
        # Test with event callback
        events_received = []
        def event_callback(event):
            events_received.append(event)
        
        env = create_vizdoom_env(
            scenario="basic", 
            resolution=128,
            event_callback=event_callback
        )
        
        # Check that event_callback was passed to constructor
        call_args = mock_env_class.call_args
        assert call_args[1]['event_callback'] == event_callback


if __name__ == "__main__":
    pytest.main([__file__])
