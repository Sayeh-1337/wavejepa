"""Test MPC planner with multi-binary actions and CEM optimization."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, MagicMock

from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.config.schemas import PlannerConfig
from wavejepa.domain.skills import SkillLibrary


class TestMPCPlannerMultiBinary:
    """Test MPC planner with multi-binary action support."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.device = "cpu"
        self.seed = 42
        self.n_buttons = 5
        
        # Mock components
        self.world_model = Mock()
        self.critic = Mock()
        self.memory = Mock()
        
        # Mock world model rollout
        self.world_model.rollout.return_value = (
            torch.randn(10, 16, 8, 8),  # states
            torch.randn(10, 1)          # costs
        )
        
        # Mock critic evaluation
        self.critic.forward.return_value = torch.randn(10, 1)
        
        # Create config
        self.config = PlannerConfig(
            horizon=8,
            num_candidates=32,
            use_cem=True,
            cem_iterations=3,
            cem_elite_frac=0.2,
            use_skills=False
        )
    
    def test_planner_creation_multi_binary(self):
        """Test planner creation with multi-binary actions."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons
        )
        
        assert planner.multi_binary == True
        assert planner.n_buttons == self.n_buttons
        assert planner.action_space_size == self.n_buttons
    
    def test_planner_creation_discrete(self):
        """Test planner creation with discrete actions."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=3,
            device=self.device,
            seed=self.seed,
            multi_binary=False,
            n_buttons=None
        )
        
        assert planner.multi_binary == False
        assert planner.n_buttons is None
        assert planner.action_space_size == 3
    
    def test_action_sampling_multi_binary(self):
        """Test action sampling for multi-binary mode."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons
        )
        
        actions = planner._sample_actions(16, 5)
        
        assert actions.shape == (16, 5, self.n_buttons)
        assert torch.all((actions >= 0) & (actions <= 1))
        assert actions.dtype == torch.float32
    
    def test_action_sampling_discrete(self):
        """Test action sampling for discrete mode."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=3,
            device=self.device,
            seed=self.seed,
            multi_binary=False,
            n_buttons=None
        )
        
        actions = planner._sample_actions(16, 5)
        
        assert actions.shape == (16, 5)
        assert torch.all((actions >= 0) & (actions < 3))
        assert actions.dtype == torch.long


class TestCEMOptimization:
    """Test Cross-Entropy Method optimization."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.device = "cpu"
        self.seed = 42
        self.n_buttons = 4
        
        # Mock components
        self.world_model = Mock()
        self.critic = Mock()
        self.memory = Mock()
        
        # Mock world model rollout with deterministic costs
        def mock_rollout(state, actions):
            batch_size, horizon = actions.shape[:2]
            states = torch.randn(batch_size, 16, 8, 8)
            # Create costs that favor certain action patterns
            if len(actions.shape) == 3:  # Multi-binary
                costs = torch.sum(actions[:, :, 0], dim=1, keepdim=True)  # Favor first button
            else:  # Discrete
                costs = torch.sum(actions == 0, dim=1, keepdim=True).float()  # Favor action 0
            return states, costs
        
        self.world_model.rollout.side_effect = mock_rollout
        self.critic.forward.return_value = torch.zeros(32, 1)
        
        # Create config with CEM enabled
        self.config = PlannerConfig(
            horizon=4,
            num_candidates=32,
            use_cem=True,
            cem_iterations=3,
            cem_elite_frac=0.25,
            use_skills=False
        )
    
    def test_cem_multi_binary(self):
        """Test CEM optimization with multi-binary actions."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons
        )
        
        current_state = torch.randn(1, 16, 8, 8)
        action = planner.plan(current_state)
        
        assert action.shape == (self.n_buttons,)
        assert torch.all((action >= 0) & (action <= 1))
        
        # Verify CEM was called (world model rollout multiple times)
        assert self.world_model.rollout.call_count >= self.config.cem_iterations
    
    def test_cem_discrete(self):
        """Test CEM optimization with discrete actions."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=3,
            device=self.device,
            seed=self.seed,
            multi_binary=False,
            n_buttons=None
        )
        
        current_state = torch.randn(1, 16, 8, 8)
        action = planner.plan(current_state)
        
        assert action.shape == ()
        assert 0 <= action < 3
        
        # Verify CEM was called
        assert self.world_model.rollout.call_count >= self.config.cem_iterations
    
    def test_cem_elite_selection(self):
        """Test that CEM selects elite candidates properly."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons
        )
        
        # Mock evaluation to return deterministic scores
        def mock_evaluate(actions):
            # Prefer actions with first button pressed
            if len(actions.shape) == 3:
                scores = torch.sum(actions[:, :, 0], dim=1)
            else:
                scores = torch.sum(actions == 0, dim=1).float()
            return -scores  # Negative because we minimize
        
        planner._evaluate_candidates = mock_evaluate
        
        current_state = torch.randn(1, 16, 8, 8)
        action = planner.plan(current_state)
        
        # Should favor pressing the first button
        assert action[0] > action[1:]  # First button should have higher probability


class TestSkillsIntegration:
    """Test skills integration with MPC planner."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.device = "cpu"
        self.seed = 42
        self.n_buttons = 4
        
        # Mock components
        self.world_model = Mock()
        self.critic = Mock()
        self.memory = Mock()
        
        self.world_model.rollout.return_value = (
            torch.randn(16, 16, 8, 8),
            torch.randn(16, 1)
        )
        self.critic.forward.return_value = torch.randn(16, 1)
        
        # Create skills library
        self.skills_library = SkillLibrary(max_skills=10, skill_length=3)
        
        # Add some test skills
        skill1 = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]])  # Move forward, then turn
        skill2 = np.array([[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]])  # Attack sequence
        self.skills_library.add_skill(skill1)
        self.skills_library.add_skill(skill2)
        
        # Create config with skills enabled
        self.config = PlannerConfig(
            horizon=6,
            num_candidates=32,
            use_cem=False,
            use_skills=True,
            skill_len=3,
            max_skills=10,
            p_use_skill=0.5
        )
    
    def test_planner_with_skills(self):
        """Test planner creation with skills library."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons,
            skills_library=self.skills_library
        )
        
        assert planner.skills_library is not None
        assert planner.config.use_skills == True
        assert planner.config.p_use_skill == 0.5
    
    def test_skill_based_planning(self):
        """Test planning with skill-based action sequences."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons,
            skills_library=self.skills_library
        )
        
        current_state = torch.randn(1, 16, 8, 8)
        action = planner.plan(current_state)
        
        assert action.shape == (self.n_buttons,)
        assert torch.all((action >= 0) & (action <= 1))
        
        # Verify world model was called with skill-aware candidates
        self.world_model.rollout.assert_called()


class TestPlanHints:
    """Test plan hints integration."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.device = "cpu"
        self.seed = 42
        self.n_buttons = 4
        
        # Mock components
        self.world_model = Mock()
        self.critic = Mock()
        self.memory = Mock()
        
        self.world_model.rollout.return_value = (
            torch.randn(16, 16, 8, 8),
            torch.randn(16, 1)
        )
        self.critic.forward.return_value = torch.randn(16, 1)
        
        # Mock LLM controller
        self.llm_controller = Mock()
        self.llm_controller.get_plan_hint.return_value = {
            "actions": ["MOVE_FORWARD", "TURN_RIGHT", "ATTACK"],
            "confidence": 0.8
        }
        
        self.config = PlannerConfig(
            horizon=6,
            num_candidates=32,
            use_cem=False,
            use_skills=False
        )
    
    def test_planner_with_llm_hints(self):
        """Test planner with LLM plan hints."""
        planner = MPCPlanner(
            world_model=self.world_model,
            critic=self.critic,
            memory=self.memory,
            config=self.config,
            action_space_size=self.n_buttons,
            device=self.device,
            seed=self.seed,
            multi_binary=True,
            n_buttons=self.n_buttons,
            llm_controller=self.llm_controller
        )
        
        assert planner.llm_controller is not None
        
        current_state = torch.randn(1, 16, 8, 8)
        action = planner.plan(current_state)
        
        assert action.shape == (self.n_buttons,)
        
        # Verify LLM was queried for hints
        self.llm_controller.get_plan_hint.assert_called()


if __name__ == "__main__":
    pytest.main([__file__])
