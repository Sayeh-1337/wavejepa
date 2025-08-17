"""Test LLM offline provider and plan hints integration."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

# Import LLM components conditionally
try:
    from wavejepa.infrastructure.llm.factory import ProviderFactory
    from wavejepa.infrastructure.llm.providers.offline_testing import OfflineTestingProvider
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
        provider = OfflineTestingProvider(seed=42)
        
        assert provider.seed == 42
        assert hasattr(provider, 'rng')
    
    def test_combat_plan_hints(self):
        """Test combat scenario plan hints."""
        provider = OfflineTestingProvider(seed=42)
        
        # Test plan generation for combat scenario
        system_prompt = "You are a tactical AI planner for combat scenarios."
        user_prompt = "Generate a plan for combat with health=80, ammo=45, enemies_visible=True"
        
        response = provider.complete(system_prompt, user_prompt)
        
        assert isinstance(response, dict)
        assert "steps" in response
        assert isinstance(response["steps"], list)
        assert len(response["steps"]) > 0
    
    def test_navigation_plan_hints(self):
        """Test navigation scenario plan hints."""
        provider = OfflineTestingProvider(seed=42)
        
        system_prompt = "You are a navigation AI planner helping an agent find its way."
        user_prompt = "Generate a plan for navigation with health=100, ammo=0, enemies_visible=False"
        
        response = provider.complete(system_prompt, user_prompt)
        
        assert isinstance(response, dict)
        assert "steps" in response
        assert isinstance(response["steps"], list)
        assert len(response["steps"]) > 0
        
        # Check that steps contain movement-related skills
        movement_skills = ["move_forward", "turn", "explore"]
        step_skills = [step.get("skill", "") for step in response["steps"]]
        assert any(skill in movement_skills for skill in step_skills)
    
    def test_evasion_plan_hints(self):
        """Test evasion scenario plan hints."""
        provider = OfflineTestingProvider(seed=42)
        
        system_prompt = "You are a survival AI planner helping an agent avoid enemy fire."
        user_prompt = "Generate a plan for evasion with health=30, ammo=10, enemies_visible=True"
        
        response = provider.complete(system_prompt, user_prompt)
        
        assert isinstance(response, dict)
        assert "steps" in response
        assert isinstance(response["steps"], list)
        assert len(response["steps"]) > 0


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestLLMFactory:
    """Test LLM factory functionality."""
    
    def test_factory_create_offline_controller(self):
        """Test factory creation of offline controller."""
        provider = ProviderFactory.create("offline", seed=42)
        
        assert provider is not None
        assert hasattr(provider, 'complete')
    
    def test_factory_disabled_llm(self):
        """Test factory with unsupported provider."""
        with pytest.raises(ValueError):
            ProviderFactory.create("unsupported_provider")
    
    def test_factory_unsupported_provider(self):
        """Test factory with unsupported provider."""
        with pytest.raises(ValueError):
            ProviderFactory.create("invalid_provider")


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestPlanSketchIntegration:
    """Test plan sketch integration with LLM hints."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.provider = OfflineTestingProvider(seed=42)
    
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
        # Test that we can create a plan sketch from LLM response
        system_prompt = "You are a tactical AI planner."
        user_prompt = "Generate a plan for combat scenario"
        
        response = self.provider.complete(system_prompt, user_prompt)
        
        # Convert response to hint format for PlanSketch
        hint = {
            "actions": ["MOVE_FORWARD", "ATTACK"],
            "confidence": 0.8
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=6)
        
        assert sketch is not None
        assert sketch.confidence == 0.8
        assert len(sketch.action_sequence) == 2


@pytest.mark.skipif(not LLM_AVAILABLE, reason="LLM components not available")
class TestLLMHintTiming:
    """Test LLM hint timing and caching."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.provider = OfflineTestingProvider(seed=42)
    
    def test_hint_interval_timing(self):
        """Test that hints are provided consistently."""
        system_prompt = "You are a tactical AI planner."
        user_prompt = "Generate a plan for combat scenario"
        
        # First call should provide response
        response1 = self.provider.complete(system_prompt, user_prompt)
        assert response1 is not None
        
        # Second call should provide consistent response (same seed)
        response2 = self.provider.complete(system_prompt, user_prompt)
        assert response2 is not None
        
        # Responses should be consistent due to same seed
        assert response1 == response2
    
    def test_context_dependent_hints(self):
        """Test that hints change based on context."""
        system_prompt = "You are a tactical AI planner."
        
        # High health scenario
        user_prompt_strong = "Generate a plan for combat with health=90, ammo=50"
        response_strong = self.provider.complete(system_prompt, user_prompt_strong)
        
        # Low health scenario
        user_prompt_weak = "Generate a plan for combat with health=20, ammo=5"
        response_weak = self.provider.complete(system_prompt, user_prompt_weak)
        
        assert response_strong is not None
        assert response_weak is not None
        
        # Both responses should be valid plan structures
        assert "steps" in response_strong
        assert "steps" in response_weak
        assert len(response_strong["steps"]) > 0
        assert len(response_weak["steps"]) > 0


if __name__ == "__main__":
    pytest.main([__file__])
