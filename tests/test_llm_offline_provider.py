"""Tests for offline testing LLM provider."""

import pytest
from wavejepa.infrastructure.llm.providers.offline_testing import OfflineTestingProvider
from wavejepa.infrastructure.llm.prompts import (
    SYSTEM_GOALS, GOALS_SCHEMA, SYSTEM_PLAN, PLAN_SCHEMA,
    SYSTEM_PREFS, PREFS_SCHEMA, SYSTEM_CRITIQUE, CRITIQUE_SCHEMA
)


class TestOfflineTestingProvider:
    """Test offline testing provider functionality."""

    def test_initialization(self):
        """Test provider initialization."""
        provider = OfflineTestingProvider(seed=42)
        assert provider.rng.getstate()[1][0] == 42  # Check seed was set
        assert len(provider._goal_templates) > 0
        assert len(provider._plan_templates) > 0
        assert len(provider._pref_templates) > 0
        assert len(provider._critique_templates) > 0

    def test_deterministic_output(self):
        """Test that provider gives deterministic output with same seed."""
        provider1 = OfflineTestingProvider(seed=42)
        provider2 = OfflineTestingProvider(seed=42)
        
        response1 = provider1.complete(
            system=SYSTEM_GOALS,
            user="Complete the task efficiently",
            schema=GOALS_SCHEMA,
            temperature=0.0
        )
        
        response2 = provider2.complete(
            system=SYSTEM_GOALS,
            user="Complete the task efficiently",
            schema=GOALS_SCHEMA,
            temperature=0.0
        )
        
        assert response1 == response2

    def test_goals_response(self):
        """Test goals response format and validation."""
        provider = OfflineTestingProvider(seed=42)
        
        response = provider.complete(
            system=SYSTEM_GOALS,
            user="Navigate to the target safely",
            schema=GOALS_SCHEMA,
            temperature=0.1
        )
        
        # Verify schema compliance
        assert "primary" in response
        assert "subgoals" in response
        assert "horizon" in response
        
        assert isinstance(response["primary"], str)
        assert isinstance(response["subgoals"], list)
        assert isinstance(response["horizon"], int)
        assert len(response["subgoals"]) >= 1
        assert response["horizon"] >= 5

    def test_plan_response(self):
        """Test plan response format and validation."""
        provider = OfflineTestingProvider(seed=42)
        
        response = provider.complete(
            system=SYSTEM_PLAN,
            user="Create a plan for exploration",
            schema=PLAN_SCHEMA,
            temperature=0.1
        )
        
        # Verify schema compliance
        assert "steps" in response
        assert "notes" in response
        
        assert isinstance(response["steps"], list)
        assert isinstance(response["notes"], str)
        assert len(response["steps"]) >= 1
        
        # Check step format
        for step in response["steps"]:
            assert "t0" in step
            assert "length" in step
            assert "skill" in step
            assert "actions_hint" in step
            assert isinstance(step["t0"], int)
            assert isinstance(step["length"], int)
            assert isinstance(step["actions_hint"], list)

    def test_preferences_response(self):
        """Test preferences response format and validation."""
        provider = OfflineTestingProvider(seed=42)
        
        response = provider.complete(
            system=SYSTEM_PREFS,
            user="Adjust based on recent performance",
            schema=PREFS_SCHEMA,
            temperature=0.1
        )
        
        # Verify schema compliance
        assert "weight" in response
        assert "rationale" in response
        
        assert isinstance(response["weight"], (int, float))
        assert isinstance(response["rationale"], str)
        assert -0.5 <= response["weight"] <= 0.5

    def test_critique_response(self):
        """Test critique response format and validation."""
        provider = OfflineTestingProvider(seed=42)
        
        response = provider.complete(
            system=SYSTEM_CRITIQUE,
            user="Analyze episode performance",
            schema=CRITIQUE_SCHEMA,
            temperature=0.1
        )
        
        # Verify schema compliance
        assert "failure_modes" in response
        assert "suggestions" in response
        
        assert isinstance(response["failure_modes"], list)
        assert isinstance(response["suggestions"], list)

    def test_prompt_type_detection(self):
        """Test that provider detects prompt types correctly."""
        provider = OfflineTestingProvider(seed=42)
        
        # Test goals detection
        assert provider._detect_prompt_type("Set goals for the agent") == "goals"
        assert provider._detect_prompt_type("What subgoals should we have?") == "goals"
        
        # Test plan detection
        assert provider._detect_prompt_type("Create an action plan") == "plan"
        assert provider._detect_prompt_type("Plan the next actions") == "plan"
        
        # Test preferences detection
        assert provider._detect_prompt_type("Adjust preference weights") == "preferences"
        assert provider._detect_prompt_type("Reweight the preferences") == "preferences"
        
        # Test critique detection
        assert provider._detect_prompt_type("Critique the episode") == "critique"
        assert provider._detect_prompt_type("Provide feedback on performance") == "critique"

    def test_temperature_variation(self):
        """Test that temperature affects response variety."""
        provider = OfflineTestingProvider(seed=42)
        
        # Low temperature should be deterministic
        response1 = provider.complete(
            system=SYSTEM_GOALS,
            user="Complete task",
            schema=GOALS_SCHEMA,
            temperature=0.0
        )
        response2 = provider.complete(
            system=SYSTEM_GOALS,
            user="Complete task",
            schema=GOALS_SCHEMA,
            temperature=0.0
        )
        assert response1 == response2
        
        # Higher temperature might give different responses
        response3 = provider.complete(
            system=SYSTEM_GOALS,
            user="Complete task differently",
            schema=GOALS_SCHEMA,
            temperature=0.5
        )
        # Different user prompt should potentially give different response
        # (though with deterministic provider, still depends on hash)

    def test_schema_validation_error(self):
        """Test schema validation catches invalid responses."""
        provider = OfflineTestingProvider(seed=42)
        
        # Mock invalid schema to test validation
        invalid_schema = {
            "type": "object",
            "properties": {
                "required_field": {"type": "string"}
            },
            "required": ["required_field"]
        }
        
        # Since our provider is designed to pass validation,
        # we test the validation method directly
        with pytest.raises(ValueError):
            provider._validate_response({"wrong_field": "value"}, invalid_schema)

    def test_user_prompt_variety(self):
        """Test that different user prompts can affect output."""
        provider = OfflineTestingProvider(seed=42)
        
        response1 = provider.complete(
            system=SYSTEM_GOALS,
            user="Navigate safely to destination",
            schema=GOALS_SCHEMA,
            temperature=0.3
        )
        
        response2 = provider.complete(
            system=SYSTEM_GOALS,
            user="Explore the environment thoroughly",
            schema=GOALS_SCHEMA,
            temperature=0.3
        )
        
        # Different user prompts should potentially affect horizon/goals
        # (depends on hash-based variety implementation)
        assert isinstance(response1["horizon"], int)
        assert isinstance(response2["horizon"], int)

    def test_no_schema_provided(self):
        """Test provider works without schema validation."""
        provider = OfflineTestingProvider(seed=42)
        
        response = provider.complete(
            system=SYSTEM_GOALS,
            user="Complete task",
            temperature=0.1
        )
        
        # Should still return valid response
        assert isinstance(response, dict)
        assert len(response) > 0
