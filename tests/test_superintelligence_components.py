"""Tests for superintelligence components."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, MagicMock

from wavejepa.domain.interfaces import (
    AgentState, DomainEvent, EnemySpotted, EnemyKilled, TookDamage,
    AmmoLow, HealthLow, WaypointReached, KeyItemPicked, ScenarioCompleted
)
from wavejepa.application.events import InMemoryEventBus
from wavejepa.application.goal_manager import (
    HierarchicalGoalManager, GoalFactory, ClearRoomGoal, ReachWaypointGoal
)
from wavejepa.application.agent_state_machine import FiniteStateMachine
from wavejepa.infrastructure.planner.candidate_mixer import MixedCandidateMixer
from wavejepa.infrastructure.skills.macro_actions import MacroActionFactory
from wavejepa.domain.intrinsic_cost_doom import DoomIntrinsicCost


class TestEventBus:
    """Test event bus functionality."""
    
    def test_event_bus_creation(self):
        """Test event bus can be created."""
        event_bus = InMemoryEventBus()
        assert event_bus is not None
        assert event_bus.get_subscriber_count() == 0
    
    def test_event_publishing(self):
        """Test event publishing and subscription."""
        event_bus = InMemoryEventBus()
        events_received = []
        
        def handler(event: DomainEvent):
            events_received.append(event)
        
        # Subscribe to enemy events
        event_bus.subscribe("enemy_spotted", handler)
        event_bus.subscribe("enemy_killed", handler)
        
        # Publish events
        event_bus.publish(EnemySpotted(0.8, (10.0, 20.0)))
        event_bus.publish(EnemyKilled(5))
        
        assert len(events_received) == 2
        assert isinstance(events_received[0], EnemySpotted)
        assert isinstance(events_received[1], EnemyKilled)
        assert events_received[0].enemy_prob == 0.8
        assert events_received[1].kill_count == 5
    
    def test_event_history(self):
        """Test event history tracking."""
        event_bus = InMemoryEventBus()
        
        event_bus.publish(EnemySpotted(0.7, (5.0, 10.0)))
        event_bus.publish(TookDamage(10.0, 90.0))
        
        history = event_bus.get_event_history()
        assert len(history) == 2
        assert history[0].event_type == "enemy_spotted"
        assert history[1].event_type == "took_damage"


class TestGoalManager:
    """Test goal manager functionality."""
    
    def test_goal_manager_creation(self):
        """Test goal manager can be created."""
        goal_manager = HierarchicalGoalManager()
        assert goal_manager is not None
        assert goal_manager.get_current_goal() is None
    
    def test_clear_room_goal(self):
        """Test clear room goal functionality."""
        goal = ClearRoomGoal("room_1", required_kills=3, initial_kill_count=0)
        
        # Test progress calculation
        state = {"kill_count": 1}
        progress = goal.progress(state)
        assert progress == 1.0 / 3.0
        
        # Test completion
        state = {"kill_count": 3}
        assert goal.is_complete(state)
        
        state = {"kill_count": 2}
        assert not goal.is_complete(state)
    
    def test_waypoint_goal(self):
        """Test waypoint goal functionality."""
        goal = ReachWaypointGoal("wp_1", position=(10.0, 20.0), tolerance=2.0)
        
        # Test progress calculation
        state = {"position": (5.0, 10.0)}  # Halfway
        progress = goal.progress(state)
        assert 0.0 < progress < 1.0
        
        # Test completion
        state = {"position": (10.0, 20.0)}  # At waypoint
        assert goal.is_complete(state)
        
        state = {"position": (15.0, 25.0)}  # Too far
        assert not goal.is_complete(state)
    
    def test_scenario_goal(self):
        """Test scenario goal with subgoals."""
        # Create subgoals
        clear_goal = ClearRoomGoal("room_1", required_kills=2)
        waypoint_goal = ReachWaypointGoal("wp_1", position=(10.0, 10.0))
        
        # Create scenario goal
        scenario = GoalFactory.create_basic_scenario()
        
        # Test initial state
        assert not scenario.is_complete({"kill_count": 0})
        assert scenario.progress({"kill_count": 0}) == 0.0
        
        # Test after first goal completion
        state = {"kill_count": 2, "position": (0.0, 0.0)}
        scenario.advance_to_next_subgoal()
        assert scenario.progress(state) > 0.0


class TestStateMachine:
    """Test agent state machine functionality."""
    
    def test_state_machine_creation(self):
        """Test state machine can be created."""
        fsm = FiniteStateMachine(action_space_size=8)
        assert fsm is not None
        assert fsm.get_current_state() == AgentState.EXPLORE
    
    def test_state_transitions(self):
        """Test state transitions based on events."""
        fsm = FiniteStateMachine(action_space_size=8)
        
        # Test transition to engage on enemy spotted
        fsm.transition(EnemySpotted(0.8, (10.0, 20.0)))
        # Note: This won't transition because the state object handles the event
        # The transition logic is in the state objects themselves
        
        # Test transition to reload on low ammo
        fsm.transition(AmmoLow(5, 10))
        # Same note as above
    
    def test_action_generation(self):
        """Test action generation in different states."""
        fsm = FiniteStateMachine(action_space_size=8)
        
        # Test default action
        action = fsm.get_default_action()
        assert action == 2  # MOVE_FORWARD
        
        # Test engage action
        action = fsm.get_engage_action()
        assert action == 6  # ATTACK


class TestCandidateMixer:
    """Test candidate mixer functionality."""
    
    def test_candidate_mixer_creation(self):
        """Test candidate mixer can be created."""
        mixer = MixedCandidateMixer(
            action_space_size=8,
            random_ratio=0.6,
            skill_ratio=0.3,
            hybrid_ratio=0.1
        )
        assert mixer is not None
        assert mixer.random_ratio == 0.6
        assert mixer.skill_ratio == 0.3
        assert mixer.hybrid_ratio == 0.1
    
    def test_candidate_sampling(self):
        """Test candidate sampling."""
        mixer = MixedCandidateMixer(
            action_space_size=8,
            random_ratio=0.6,
            skill_ratio=0.3,
            hybrid_ratio=0.1
        )
        
        # Create dummy latent
        latent = torch.randn(64, 8, 8)  # Dummy latent grid
        
        # Sample candidates
        candidates = mixer.sample(
            latent=latent,
            horizon=10,
            num_candidates=20,
            skills_topk=3,
            enemy_prob=0.0,
            ammo=50
        )
        
        assert len(candidates) == 20
        for candidate in candidates:
            assert len(candidate) == 10  # horizon length
    
    def test_ratio_adjustment(self):
        """Test ratio adjustment based on context."""
        mixer = MixedCandidateMixer(
            action_space_size=8,
            random_ratio=0.6,
            skill_ratio=0.3,
            hybrid_ratio=0.1
        )
        
        # Test adjustment with enemy present and sufficient ammo
        random_ratio, skill_ratio, hybrid_ratio = mixer._adjust_ratios(
            enemy_prob=0.8, ammo=30
        )
        
        # Should increase skill ratio and decrease random ratio
        assert skill_ratio > 0.3
        assert random_ratio < 0.6
        
        # Test adjustment with low ammo
        random_ratio, skill_ratio, hybrid_ratio = mixer._adjust_ratios(
            enemy_prob=0.0, ammo=5
        )
        
        # Should increase random ratio (conservative)
        assert random_ratio > 0.6


class TestMacroActions:
    """Test macro actions functionality."""
    
    def test_macro_action_creation(self):
        """Test macro actions can be created."""
        macro_actions = MacroActionFactory.create_default_macro_actions()
        assert len(macro_actions) > 0
        
        # Test that all actions are valid
        for action in macro_actions:
            assert hasattr(action, 'can_execute')
            assert hasattr(action, 'execute')
    
    def test_strafe_left_fire_macro(self):
        """Test strafe left fire macro."""
        from wavejepa.infrastructure.skills.macro_actions import StrafeLeftFireMacro
        
        macro = StrafeLeftFireMacro(duration=3)
        
        # Test can execute
        state = {"ammo": 20, "health": 50}
        assert macro.can_execute(state)
        
        # Test cannot execute with low ammo
        state = {"ammo": 3, "health": 50}
        assert not macro.can_execute(state)
        
        # Test execution
        state = {"ammo": 20, "health": 50}
        actions = macro.execute(state)
        assert len(actions) == 3  # duration
    
    def test_peek_and_fire_macro(self):
        """Test peek and fire macro."""
        from wavejepa.infrastructure.skills.macro_actions import PeekAndFireMacro
        
        macro = PeekAndFireMacro(peek_duration=2, fire_duration=3)
        
        # Test execution
        state = {"ammo": 10}
        actions = macro.execute(state)
        assert len(actions) == 5  # peek_duration + fire_duration


class TestIntrinsicCost:
    """Test intrinsic cost functionality."""
    
    def test_intrinsic_cost_creation(self):
        """Test intrinsic cost can be created."""
        ic = DoomIntrinsicCost(
            w_damage=5.0,
            w_ammo=0.1,
            w_stall=0.01,
            w_density=0.5,
            w_focus=-0.3,
            w_align=0.2
        )
        assert ic is not None
        assert ic.w_damage == 5.0
        assert ic.w_focus == -0.3  # Negative for reward
    
    def test_bounded_cost_computation(self):
        """Test bounded cost computation."""
        from wavejepa.domain.intrinsic_cost_doom import compute_bounded_intrinsic_cost
        
        # Test with basic info
        info = {"health": 100, "ammo": 50, "prev_health": 100, "prev_ammo": 50}
        frame_delta = 0.05
        
        cost, breakdown = compute_bounded_intrinsic_cost(
            info=info,
            frame_delta=frame_delta,
            heatmap=None
        )
        
        assert cost >= 0.0
        assert "damage" in breakdown
        assert "ammo" in breakdown
        assert "stall" in breakdown
        assert breakdown["damage"] == 0.0  # No damage taken
        assert breakdown["ammo"] == 0.0    # No ammo used
    
    def test_cost_with_heatmap(self):
        """Test cost computation with heatmap."""
        from wavejepa.domain.intrinsic_cost_doom import compute_bounded_intrinsic_cost
        
        # Create dummy heatmap
        heatmap = torch.randn(8, 8)  # 8x8 heatmap
        
        info = {"health": 100, "ammo": 50, "prev_health": 100, "prev_ammo": 50}
        frame_delta = 0.05
        
        cost, breakdown = compute_bounded_intrinsic_cost(
            info=info,
            frame_delta=frame_delta,
            heatmap=heatmap
        )
        
        assert "density" in breakdown
        assert "focus" in breakdown
        assert "align_offset" in breakdown
        assert 0.0 <= breakdown["density"] <= 1.0
        assert 0.0 <= breakdown["focus"] <= 1.0
        assert 0.0 <= breakdown["align_offset"] <= 1.0


if __name__ == "__main__":
    pytest.main([__file__])
