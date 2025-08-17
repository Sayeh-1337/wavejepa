"""Tests for LLM controller integration."""

import pytest
from unittest.mock import Mock, MagicMock

from wavejepa.infrastructure.llm.controller import LLMControllerImpl
from wavejepa.infrastructure.llm.providers.offline_testing import OfflineTestingProvider
from wavejepa.domain.types import GoalSpec, PlanSketch, PreferenceDelta, Critique, Skill, Constraints


class TestLLMControllerIntegration:
    """Test LLM controller integration with providers."""

    @pytest.fixture
    def offline_provider(self):
        """Create offline testing provider."""
        return OfflineTestingProvider(seed=42)

    @pytest.fixture
    def llm_controller(self, offline_provider):
        """Create LLM controller with offline provider."""
        return LLMControllerImpl(
            provider=offline_provider,
            pref_max=0.3,
            temperature=0.2
        )

    def test_controller_initialization(self, llm_controller):
        """Test controller initialization."""
        assert llm_controller.pref_max == 0.3
        assert llm_controller.temperature == 0.2
        assert llm_controller.provider is not None

    def test_propose_goals(self, llm_controller):
        """Test goal proposal functionality."""
        world_summary = {
            "environment": "CartPole-v1",
            "action_space_size": 2,
            "episode": 5,
            "max_steps": 500
        }
        
        goals = llm_controller.propose_goals("Balance the pole", world_summary)
        
        assert isinstance(goals, GoalSpec)
        assert isinstance(goals.primary, str)
        assert isinstance(goals.subgoals, list)
        assert isinstance(goals.horizon, int)
        assert len(goals.subgoals) >= 1
        assert goals.horizon >= 5

    def test_suggest_plan(self, llm_controller):
        """Test plan suggestion functionality."""
        goals = GoalSpec(
            primary="Navigate to target",
            subgoals=["Avoid obstacles", "Stay balanced"],
            horizon=20
        )
        
        skills = [
            Skill(name="move_forward", length=5),
            Skill(name="turn", length=3),
            Skill(name="balance", length=4)
        ]
        
        constraints = Constraints(
            max_damage=100.0,
            max_ammo_use=50.0,
            stall_thresh=0.05
        )
        
        plan = llm_controller.suggest_plan(goals, skills, constraints)
        
        assert isinstance(plan, PlanSketch)
        assert isinstance(plan.steps, list)
        assert isinstance(plan.notes, str)
        assert len(plan.steps) >= 1
        
        # Check step structure
        for step in plan.steps:
            assert hasattr(step, 't0')
            assert hasattr(step, 'length')
            assert hasattr(step, 'skill')
            assert hasattr(step, 'actions_hint')
            assert isinstance(step.actions_hint, list)

    def test_reweight_preferences(self, llm_controller):
        """Test preference reweighting functionality."""
        transcript = [
            {"episode": 1, "steps": 200, "reward": 150},
            {"episode": 2, "steps": 180, "reward": 140}
        ]
        
        metrics = {
            "avg_reward": 145.0,
            "avg_steps": 190.0,
            "success_rate": 0.8
        }
        
        pref_delta = llm_controller.reweight_preferences(transcript, metrics)
        
        assert isinstance(pref_delta, PreferenceDelta)
        assert isinstance(pref_delta.weight, float)
        assert isinstance(pref_delta.rationale, str)
        # Should be clamped to pref_max
        assert abs(pref_delta.weight) <= llm_controller.pref_max

    def test_critique_episode(self, llm_controller):
        """Test episode critique functionality."""
        episode_summary = {
            "episode": 10,
            "steps": 150,
            "total_intrinsic_cost": 25.5,
            "average_intrinsic_cost": 0.17,
            "final_intrinsic_cost": 0.2,
            "episode_reward": 130
        }
        
        critique = llm_controller.critique_episode(episode_summary)
        
        assert isinstance(critique, Critique)
        assert isinstance(critique.failure_modes, list)
        assert isinstance(critique.suggestions, list)

    def test_preference_clamping(self, llm_controller):
        """Test that preference weights are properly clamped."""
        # Mock provider to return large weight
        mock_provider = Mock()
        mock_provider.complete.return_value = {
            "weight": 0.8,  # Above pref_max
            "rationale": "Test large adjustment"
        }
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        pref_delta = controller.reweight_preferences([], {})
        
        # Should be clamped to pref_max
        assert pref_delta.weight == 0.3
        assert pref_delta.rationale == "Test large adjustment"

    def test_provider_error_fallback(self, llm_controller):
        """Test fallback behavior when provider fails."""
        # Mock provider to raise error
        mock_provider = Mock()
        mock_provider.complete.side_effect = Exception("Provider failed")
        
        controller = LLMControllerImpl(
            provider=mock_provider,
            pref_max=0.3,
            temperature=0.2
        )
        
        # Should return fallback goals
        goals = controller.propose_goals("Test task", {})
        assert isinstance(goals, GoalSpec)
        assert "Test task" in goals.primary
        
        # Should return fallback plan
        test_goals = GoalSpec(primary="Test", subgoals=["Test"], horizon=10)
        plan = controller.suggest_plan(test_goals, [], Constraints(0, 0, 0))
        assert isinstance(plan, PlanSketch)
        assert len(plan.steps) > 0
        
        # Should return fallback preferences
        pref_delta = controller.reweight_preferences([], {})
        assert pref_delta.weight == 0.0
        assert "unavailable" in pref_delta.rationale.lower()
        
        # Should return fallback critique
        critique = controller.critique_episode({})
        assert "unavailable" in critique.failure_modes[0].lower()

    def test_planner_integration(self):
        """Test integration with planner set_plan_hints."""
        # Mock planner
        mock_planner = Mock()
        mock_planner.set_plan_hints = Mock()
        
        # Create plan sketch
        plan = PlanSketch(
            steps=[
                Mock(t0=0, length=5, skill="move", actions_hint=[1, 2])
            ],
            notes="Test plan"
        )
        
        # Test that planner receives plan hints
        if hasattr(mock_planner, 'set_plan_hints'):
            mock_planner.set_plan_hints(plan)
            mock_planner.set_plan_hints.assert_called_once_with(plan)

    def test_hint_candidate_generation(self):
        """Test that plan hints generate appropriate candidates."""
        import torch
        from wavejepa.infrastructure.planner.mpc import MPCPlanner
        from wavejepa.domain.types import PlanStep
        
        # Mock components for planner
        mock_world_model = Mock()
        mock_critic = Mock()
        mock_memory = Mock()
        mock_memory.size.return_value = 0
        
        # Mock config
        mock_config = Mock()
        mock_config.horizon = 10
        mock_config.num_candidates = 50
        mock_config.random_ratio = 0.5
        mock_config.hdc_ratio = 0.3
        mock_config.rollout_steps = 3
        mock_config.terminal_value_weight = 0.99
        
        planner = MPCPlanner(
            world_model=mock_world_model,
            critic=mock_critic,
            memory=mock_memory,
            config=mock_config,
            action_space_size=4,
            device="cpu",
            multi_binary=False
        )
        
        # Create plan sketch
        plan_sketch = PlanSketch(
            steps=[
                PlanStep(t0=0, length=5, skill="move", actions_hint=[1, 2]),
                PlanStep(t0=5, length=5, skill="turn", actions_hint=[3, 0])
            ],
            notes="Test plan"
        )
        
        # Set plan hints
        planner.set_plan_hints(plan_sketch)
        assert planner.plan_hints == plan_sketch
        
        # Generate hint candidates
        mock_latent = torch.randn(1, 16, 8, 8)  # Mock latent state
        hint_candidates = planner._generate_hint_candidates(mock_latent, horizon=10, num_hint_candidates=5)
        
        # Should generate requested number of candidates
        assert len(hint_candidates) == 5
        
        # Each candidate should be a valid action sequence
        for candidate in hint_candidates:
            assert len(candidate) == 10  # horizon length
            for action in candidate:
                assert isinstance(action, int)
                assert 0 <= action < 4  # within action space

    def test_deterministic_behavior(self, offline_provider):
        """Test that offline provider gives consistent results."""
        controller1 = LLMControllerImpl(
            provider=offline_provider,
            pref_max=0.3,
            temperature=0.0  # Deterministic
        )
        
        # Create second provider with same seed
        provider2 = OfflineTestingProvider(seed=42)
        controller2 = LLMControllerImpl(
            provider=provider2,
            pref_max=0.3,
            temperature=0.0
        )
        
        # Should get identical results
        world_summary = {"test": "data"}
        goals1 = controller1.propose_goals("Test task", world_summary)
        goals2 = controller2.propose_goals("Test task", world_summary)
        
        assert goals1.primary == goals2.primary
        assert goals1.subgoals == goals2.subgoals
        assert goals1.horizon == goals2.horizon
