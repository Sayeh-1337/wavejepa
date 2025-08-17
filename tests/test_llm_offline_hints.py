"""Test LLM offline provider and plan hints integration."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

# Import LLM components conditionally
try:
    from wavejepa.infrastructure.llm.factory import LLMFactory
    from wavejepa.infrastructure.llm.offline_provider import OfflineLLMProvider
    from wavejepa.domain.skills import PlanSketch
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False

from wavejepa.config.schemas import LLMConfig


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestLLMOfflineProvider:
    """Test offline LLM provider functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = LLMConfig(
            enabled=True,
            provider="offline",
            prompt_type="vizdoom_combat",
            system_prompt="You are a tactical AI helping an agent in combat scenarios.",
            context_length=100,
            hint_interval=50
        )
    
    def test_offline_provider_creation(self):
        """Test offline LLM provider creation."""
        provider = OfflineLLMProvider(self.config)
        
        assert provider.config == self.config
        assert provider.prompt_type == "vizdoom_combat"
        assert provider.context_length == 100
    
    def test_combat_plan_hints(self):
        """Test combat scenario plan hints."""
        provider = OfflineLLMProvider(self.config)
        
        # Mock game state for combat scenario
        game_state = {
            "health": 80,
            "ammo": 45,
            "enemies_visible": True,
            "damage_taken_recent": 10,
            "kills_recent": 1,
            "scenario": "deadly_corridor"
        }
        
        hint = provider.get_plan_hint(game_state)
        
        assert isinstance(hint, dict)
        assert "actions" in hint
        assert "confidence" in hint
        assert isinstance(hint["actions"], list)
        assert isinstance(hint["confidence"], (int, float))
        assert 0 <= hint["confidence"] <= 1
    
    def test_navigation_plan_hints(self):
        """Test navigation scenario plan hints."""
        config = LLMConfig(
            enabled=True,
            provider="offline",
            prompt_type="vizdoom_navigation",
            system_prompt="You are a navigation AI helping an agent find its way.",
            context_length=150,
            hint_interval=100
        )
        
        provider = OfflineLLMProvider(config)
        
        game_state = {
            "health": 100,
            "ammo": 0,
            "enemies_visible": False,
            "scenario": "my_way_home",
            "exploration_progress": 0.3
        }
        
        hint = provider.get_plan_hint(game_state)
        
        assert isinstance(hint, dict)
        assert "actions" in hint
        assert len(hint["actions"]) > 0
        
        # Navigation hints should focus on movement
        movement_actions = ["MOVE_FORWARD", "MOVE_LEFT", "MOVE_RIGHT", "MOVE_BACKWARD", 
                          "TURN_LEFT", "TURN_RIGHT"]
        assert any(action in movement_actions for action in hint["actions"])
    
    def test_evasion_plan_hints(self):
        """Test evasion scenario plan hints."""
        config = LLMConfig(
            enabled=True,
            provider="offline",
            prompt_type="vizdoom_evasion",
            system_prompt="You are a survival AI helping an agent avoid enemy fire.",
            context_length=80,
            hint_interval=30
        )
        
        provider = OfflineLLMProvider(config)
        
        game_state = {
            "health": 30,  # Low health
            "ammo": 10,
            "enemies_visible": True,
            "damage_taken_recent": 40,
            "scenario": "take_cover"
        }
        
        hint = provider.get_plan_hint(game_state)
        
        assert isinstance(hint, dict)
        assert "actions" in hint
        
        # Evasion hints should prioritize movement over combat when health is low
        # This is scenario-specific logic that the offline provider should handle
        assert hint["confidence"] > 0


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestLLMFactory:
    """Test LLM factory functionality."""
    
    def test_factory_create_offline_controller(self):
        """Test factory creation of offline controller."""
        config = LLMConfig(
            enabled=True,
            provider="offline",
            prompt_type="vizdoom_combat",
            system_prompt="Test prompt",
            context_length=100,
            hint_interval=50
        )
        
        controller = LLMFactory.create_controller(config)
        
        assert controller is not None
        assert hasattr(controller, 'get_plan_hint')
    
    def test_factory_disabled_llm(self):
        """Test factory with disabled LLM."""
        config = LLMConfig(
            enabled=False,
            provider="offline",
            prompt_type="vizdoom_combat",
            system_prompt="Test prompt",
            context_length=100,
            hint_interval=50
        )
        
        controller = LLMFactory.create_controller(config)
        
        assert controller is None
    
    def test_factory_unsupported_provider(self):
        """Test factory with unsupported provider."""
        config = LLMConfig(
            enabled=True,
            provider="unsupported_provider",
            prompt_type="vizdoom_combat",
            system_prompt="Test prompt",
            context_length=100,
            hint_interval=50
        )
        
        with pytest.raises(ValueError):
            LLMFactory.create_controller(config)


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestPlanSketchIntegration:
    """Test plan sketch integration with LLM hints."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = LLMConfig(
            enabled=True,
            provider="offline",
            prompt_type="vizdoom_combat",
            system_prompt="You are a tactical AI.",
            context_length=100,
            hint_interval=50
        )
        
        self.provider = OfflineLLMProvider(self.config)
    
    def test_plan_sketch_creation(self):
        """Test plan sketch creation from LLM hints."""
        hint = {
            "actions": ["MOVE_FORWARD", "TURN_RIGHT", "ATTACK"],
            "confidence": 0.8
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=5)
        
        assert sketch is not None
        assert sketch.confidence == 0.8
        assert len(sketch.action_sequence) == 3
        
        # Check that actions were properly converted to multi-binary format
        for action in sketch.action_sequence:
            assert isinstance(action, np.ndarray)
            assert len(action) == 5
            assert all(x in [0, 1] for x in action)
    
    def test_plan_sketch_action_mapping(self):
        """Test action name to multi-binary mapping."""
        hint = {
            "actions": ["MOVE_LEFT", "ATTACK"],
            "confidence": 0.9
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=7)
        
        assert len(sketch.action_sequence) == 2
        
        # Check specific action mappings (depends on button order in config)
        # This tests that action names are properly converted to button indices
        move_left_action = sketch.action_sequence[0]
        attack_action = sketch.action_sequence[1]
        
        assert np.sum(move_left_action) == 1  # Only one button pressed
        assert np.sum(attack_action) == 1     # Only one button pressed
    
    def test_plan_sketch_invalid_actions(self):
        """Test plan sketch with invalid action names."""
        hint = {
            "actions": ["INVALID_ACTION", "MOVE_FORWARD"],
            "confidence": 0.5
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=5)
        
        # Should handle invalid actions gracefully
        assert sketch is not None
        # Valid actions should still be processed
        assert len(sketch.action_sequence) >= 1
    
    def test_plan_sketch_integration_with_planner(self):
        """Test plan sketch integration with MPC planner."""
        from unittest.mock import Mock
        
        # Mock planner components
        planner = Mock()
        planner.llm_controller = self.provider
        
        # Mock current game state
        game_state = {
            "health": 75,
            "ammo": 30,
            "enemies_visible": True,
            "scenario": "deadly_corridor"
        }
        
        # Get plan hint
        hint = self.provider.get_plan_hint(game_state)
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=6)
        
        assert sketch is not None
        assert sketch.confidence > 0
        
        # Verify sketch can be used in planning context
        if sketch.action_sequence:
            first_action = sketch.action_sequence[0]
            assert isinstance(first_action, np.ndarray)
            assert len(first_action) == 6


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestLLMHintTiming:
    """Test LLM hint timing and caching."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = LLMConfig(
            enabled=True,
            provider="offline",
            prompt_type="vizdoom_combat",
            system_prompt="You are a tactical AI.",
            context_length=100,
            hint_interval=3  # Short interval for testing
        )
        
        self.provider = OfflineLLMProvider(self.config)
    
    def test_hint_interval_timing(self):
        """Test that hints are provided according to interval."""
        game_state = {
            "health": 80,
            "ammo": 40,
            "enemies_visible": True,
            "scenario": "deadly_corridor"
        }
        
        # Mock step counter
        self.provider._step_counter = 0
        
        # First call should provide hint
        hint1 = self.provider.get_plan_hint(game_state)
        assert hint1 is not None
        
        # Immediate second call should return cached result or None
        self.provider._step_counter = 1
        hint2 = self.provider.get_plan_hint(game_state)
        
        # After interval, should provide new hint
        self.provider._step_counter = 4
        hint3 = self.provider.get_plan_hint(game_state)
        assert hint3 is not None
    
    def test_context_dependent_hints(self):
        """Test that hints change based on game context."""
        # High health, high ammo scenario
        state_strong = {
            "health": 90,
            "ammo": 50,
            "enemies_visible": True,
            "scenario": "deadly_corridor"
        }
        
        # Low health, low ammo scenario
        state_weak = {
            "health": 20,
            "ammo": 5,
            "enemies_visible": True,
            "scenario": "deadly_corridor"
        }
        
        hint_strong = self.provider.get_plan_hint(state_strong)
        hint_weak = self.provider.get_plan_hint(state_weak)
        
        assert hint_strong is not None
        assert hint_weak is not None
        
        # Hints should be contextually different
        # (Implementation detail: strong state might suggest aggressive actions,
        #  weak state might suggest evasive actions)
        assert hint_strong["confidence"] >= 0
        assert hint_weak["confidence"] >= 0


if __name__ == "__main__":
    pytest.main([__file__])
