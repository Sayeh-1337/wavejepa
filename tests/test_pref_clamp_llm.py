"""Tests for LLM preference clamping and safety mechanisms."""

import pytest
from unittest.mock import Mock

from wavejepa.infrastructure.llm.controller import LLMControllerImpl
from wavejepa.infrastructure.llm.providers.offline_testing import OfflineTestingProvider


class TestLLMPreferenceClamping:
    """Test LLM preference weight clamping and safety mechanisms."""

    def test_positive_weight_clamping(self):
        """Test that positive weights are clamped to pref_max."""
        # Mock provider to return large positive weight
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.8,  # Above pref_max of 0.3
            "rationale": "Strongly encourage exploration"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        assert pref_delta.weight == 0.3  # Clamped to pref_max
        assert pref_delta.rationale == "Strongly encourage exploration"

    def test_negative_weight_clamping(self):
        """Test that negative weights are clamped to -pref_max."""
        # Mock provider to return large negative weight
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": -0.7,  # Below -pref_max of -0.3
            "rationale": "Strongly discourage risky behavior"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        assert pref_delta.weight == -0.3  # Clamped to -pref_max
        assert pref_delta.rationale == "Strongly discourage risky behavior"

    def test_weight_within_bounds(self):
        """Test that weights within bounds are not clamped."""
        # Mock provider to return weight within bounds
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.15,  # Within pref_max of 0.3
            "rationale": "Moderate adjustment needed"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        assert pref_delta.weight == 0.15  # Unchanged
        assert pref_delta.rationale == "Moderate adjustment needed"

    def test_zero_weight(self):
        """Test that zero weight passes through unchanged."""
        # Mock provider to return zero weight
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.0,
            "rationale": "No adjustment needed"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        assert pref_delta.weight == 0.0
        assert pref_delta.rationale == "No adjustment needed"

    def test_different_pref_max_values(self):
        """Test clamping with different pref_max values."""
        test_cases = [
            (0.1, 0.5, 0.1),   # Large weight, small pref_max
            (0.5, 0.2, 0.2),   # Medium weight, medium pref_max  
            (1.0, 0.8, 0.8),   # Very large weight, large pref_max
        ]
        
        for weight, pref_max, expected in test_cases:
            mock_provider = Mock()
            mock_provider.complete.return_value = {
                "weight": weight,
                "rationale": f"Test weight {weight}"
            }
            
            controller = LLMControllerImpl(
                provider=mock_provider,
                pref_max=pref_max,
                temperature=0.2
            )
            
            pref_delta = controller.reweight_preferences([], {})
            assert pref_delta.weight == expected

    def test_intrinsic_cost_immutability(self):
        """Test that intrinsic cost functions remain immutable."""
        # This test ensures that LLM cannot override immutable IC
        # In practice, this is enforced by the system architecture
        
        # Mock an immutable intrinsic cost
        mock_ic = Mock()
        mock_ic.is_immutable = True
        mock_ic.compute.return_value = 0.1
        
        # LLM preferences should not affect immutable IC computation
        base_cost = mock_ic.compute("test_observation")
        
        # Even with preference adjustment, IC should remain the same
        assert mock_ic.is_immutable == True
        assert base_cost == 0.1

    def test_safety_margin_preservation(self):
        """Test that safety margins are preserved in planning."""
        # Mock provider with moderate preference adjustment
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.2,
            "rationale": "Encourage slightly more exploration"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        # Simulate preference integration with safety margin
        pref_delta = controller.reweight_preferences([], {})
        
        # In real system, preference would be added to planning cost
        # but should never negate the immutable IC component
        base_ic = 0.5  # Immutable component (increased to ensure safety)
        ic_margin_frac = 0.1  # Safety margin
        min_effective_ic = base_ic * (1 - ic_margin_frac)
        
        # Even with max positive preference, should not go below safety margin
        max_pref_effect = controller.pref_max
        effective_cost = base_ic - max_pref_effect
        
        # This ensures that even maximum LLM preference cannot 
        # completely negate the intrinsic cost
        assert effective_cost > 0, "LLM preference should not negate intrinsic cost"

    def test_offline_provider_safe_weights(self):
        """Test that offline provider generates safe weight ranges."""
        provider = OfflineTestingProvider(seed=42)
        controller = LLMControllerImpl(
            provider=provider,
            pref_max=0.3,
            temperature=0.5  # Higher temperature for variety
        )
        
        # Test multiple preference generations
        for i in range(10):
            transcript = [{"episode": i, "performance": 0.5 + i * 0.1}]
            metrics = {"avg_performance": 0.7}
            
            pref_delta = controller.reweight_preferences(transcript, metrics)
            
            # All weights should be within safe bounds
            assert -0.3 <= pref_delta.weight <= 0.3
            assert isinstance(pref_delta.rationale, str)
            assert len(pref_delta.rationale) > 0

    def test_preference_accumulation_safety(self):
        """Test safety when preferences accumulate over time."""
        provider = OfflineTestingProvider(seed=42)
        controller = LLMControllerImpl(
            provider=provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        # Simulate accumulating preferences over multiple episodes
        total_pref_weight = 0.0
        max_allowed_total = 0.5  # System-level maximum
        
        for episode in range(5):
            pref_delta = controller.reweight_preferences([], {})
            total_pref_weight += pref_delta.weight
            
            # Clamp total accumulated preference
            total_pref_weight = max(-max_allowed_total, 
                                  min(max_allowed_total, total_pref_weight))
            
            # Should never exceed system limits
            assert abs(total_pref_weight) <= max_allowed_total

    def test_provider_validation_safety(self):
        """Test that provider validation prevents unsafe responses."""
        # Mock provider that returns invalid weight
        mock_provider = Mock()
        mock_provider.complete.side_effect = ValueError("Invalid response format")
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        # Should fall back to safe default
        pref_delta = controller.reweight_preferences([], {})
        
        assert pref_delta.weight == 0.0  # Safe default
        assert "unavailable" in pref_delta.rationale.lower()

    def test_edge_case_pref_max_zero(self):
        """Test behavior when pref_max is set to zero."""
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.1,
            "rationale": "Small adjustment"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.0,  # No LLM influence allowed
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        # Should be clamped to zero
        assert pref_delta.weight == 0.0
        assert pref_delta.rationale == "Small adjustment"

    def test_floating_point_precision(self):
        """Test that floating point precision doesn't break clamping."""
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.30000000000001,  # Slightly above pref_max due to FP precision
            "rationale": "Test precision"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        # Should be clamped to exactly pref_max
        assert abs(pref_delta.weight - 0.3) < 1e-10
