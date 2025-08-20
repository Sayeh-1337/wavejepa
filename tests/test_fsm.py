"""Tests for the finite state machine."""

import pytest
import time
from unittest.mock import Mock

from wavejepa.application.fsm import AgentStateMachine, FSMConfig
from wavejepa.domain.interfaces import AgentState
from wavejepa.domain.events import (
    EnemySpottedEvent, EnemyKilledEvent, TookDamageEvent,
    AmmoLowEvent, HealthLowEvent, WaypointReachedEvent,
    EventType
)


class TestFSM:
    """Test cases for the finite state machine."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = FSMConfig(
            engage_threshold=0.6,
            ammo_min_threshold=3,
            engage_cooldown_frames=6,
            health_critical_threshold=30.0,
            ammo_low_threshold=10
        )
        self.fsm = AgentStateMachine(self.config)
    
    def test_initial_state(self):
        """Test that FSM starts in EXPLORE state."""
        assert self.fsm.get_current_state() == AgentState.EXPLORE
    
    def test_enemy_spotted_transition(self):
        """Test transition from EXPLORE to ENGAGE when enemy spotted."""
        # Create enemy spotted event with high probability
        event = EnemySpottedEvent(
            event_type=EventType.ENEMY_SPOTTED,
            timestamp=time.time(),
            metadata={},
            enemy_prob=0.8,
            position=(100.0, 50.0),
            distance=50.0
        )
        
        # Mock ammo attribute
        event.ammo = 10
        
        # Trigger transition
        self.fsm.transition(event)
        
        # Should transition to ENGAGE
        assert self.fsm.get_current_state() == AgentState.ENGAGE
    
    def test_enemy_killed_transition(self):
        """Test transition from ENGAGE to NAVIGATE when enemy killed."""
        # First transition to ENGAGE
        self.fsm._transition_to(AgentState.ENGAGE)
        assert self.fsm.get_current_state() == AgentState.ENGAGE
        
        # Create enemy killed event
        event = EnemyKilledEvent(
            event_type=EventType.ENEMY_KILLED,
            timestamp=time.time(),
            metadata={},
            kill_count=1,
            total_kills=1,
            weapon_used="pistol"
        )
        
        # Trigger transition (this sets the cooldown)
        self.fsm.transition(event)
        
        # Should transition to NAVIGATE after cooldown
        # Simulate cooldown frames with a different event
        from wavejepa.domain.events import EnemySpottedEvent
        
        cooldown_event = EnemySpottedEvent(
            event_type=EventType.ENEMY_SPOTTED,
            timestamp=time.time(),
            metadata={},
            enemy_prob=0.3,  # Low probability to avoid re-engaging
            position=(50.0, 50.0),
            distance=100.0
        )
        
        # Simulate cooldown frames
        # Need 6 calls: cooldown starts at 5, decrements to 0
        for _ in range(6):
            self.fsm.transition(cooldown_event)
        
        # Now should transition to NAVIGATE
        assert self.fsm.get_current_state() == AgentState.NAVIGATE
    
    def test_health_low_transition(self):
        """Test transition to EVADE when health is low."""
        # Create health low event
        event = HealthLowEvent(
            event_type=EventType.HEALTH_LOW,
            timestamp=time.time(),
            metadata={},
            health=20.0,
            threshold=30.0,
            max_health=100.0
        )
        
        # Trigger transition
        self.fsm.transition(event)
        
        # Should transition to EVADE
        assert self.fsm.get_current_state() == AgentState.EVADE
    
    def test_ammo_low_transition(self):
        """Test transition to RELOAD when ammo is low."""
        # Create ammo low event
        event = AmmoLowEvent(
            event_type=EventType.AMMO_LOW,
            timestamp=time.time(),
            metadata={},
            ammo=5,
            threshold=10,
            weapon="pistol"
        )
        
        # Trigger transition
        self.fsm.transition(event)
        
        # Should transition to RELOAD
        assert self.fsm.get_current_state() == AgentState.RELOAD
    
    def test_waypoint_reached_transition(self):
        """Test transition from NAVIGATE to EXPLORE when waypoint reached."""
        # First transition to NAVIGATE
        self.fsm._transition_to(AgentState.NAVIGATE)
        assert self.fsm.get_current_state() == AgentState.NAVIGATE
        
        # Create waypoint reached event
        event = WaypointReachedEvent(
            event_type=EventType.WAYPOINT_REACHED,
            timestamp=time.time(),
            metadata={},
            waypoint_id="waypoint_1",
            position=(50.0, 25.0),
            waypoint_type="checkpoint"
        )
        
        # Trigger transition
        self.fsm.transition(event)
        
        # Should transition to EXPLORE
        assert self.fsm.get_current_state() == AgentState.EXPLORE
    
    def test_should_use_mode1(self):
        """Test Mode-1 decision logic."""
        # Should use Mode-1 when in ENGAGE state
        self.fsm._transition_to(AgentState.ENGAGE)
        assert self.fsm.should_use_mode1(enemy_prob=0.0, ammo=50) == True
        
        # Should use Mode-1 when enemy present and ammo sufficient
        self.fsm._transition_to(AgentState.EXPLORE)
        assert self.fsm.should_use_mode1(enemy_prob=0.7, ammo=10) == True
        
        # Should not use Mode-1 when enemy present but no ammo
        assert self.fsm.should_use_mode1(enemy_prob=0.7, ammo=1) == False
        
        # Should not use Mode-1 when no enemy and not in ENGAGE
        assert self.fsm.should_use_mode1(enemy_prob=0.3, ammo=50) == False
    
    def test_state_duration(self):
        """Test state duration tracking."""
        # Record initial time
        initial_time = time.time()
        
        # Wait a bit
        time.sleep(0.1)
        
        # Check duration
        duration = self.fsm.get_state_duration()
        assert duration > 0.09  # Should be at least 0.09 seconds
        
        # Transition to new state
        self.fsm._transition_to(AgentState.ENGAGE)
        
        # Duration should reset
        new_duration = self.fsm.get_state_duration()
        assert new_duration < 0.01  # Should be very small
    
    def test_state_info(self):
        """Test state information retrieval."""
        info = self.fsm.get_state_info()
        
        assert "current_state" in info
        assert "previous_state" in info
        assert "state_duration" in info
        assert "enemy_kill_cooldown" in info
        assert "last_enemy_kill_time" in info
        assert "state_history_length" in info
        
        assert info["current_state"] == "explore"
        assert info["previous_state"] == "explore"
        assert info["state_history_length"] == 0
    
    def test_reset(self):
        """Test FSM reset functionality."""
        # Transition to some state
        self.fsm._transition_to(AgentState.ENGAGE)
        assert self.fsm.get_current_state() == AgentState.ENGAGE
        
        # Reset
        self.fsm.reset()
        
        # Should be back to EXPLORE
        assert self.fsm.get_current_state() == AgentState.EXPLORE
        assert self.fsm.enemy_kill_cooldown == 0
        assert len(self.fsm.state_history) == 0
    
    def test_no_transition_from_complete(self):
        """Test that no transitions occur from COMPLETE state."""
        # Transition to COMPLETE
        self.fsm._transition_to(AgentState.COMPLETE)
        assert self.fsm.get_current_state() == AgentState.COMPLETE
        
        # Try various events
        events = [
            EnemySpottedEvent(EventType.ENEMY_SPOTTED, time.time(), {}, 0.8, (100, 50), 50),
            HealthLowEvent(EventType.HEALTH_LOW, time.time(), {}, 20, 30, 100),
            AmmoLowEvent(EventType.AMMO_LOW, time.time(), {}, 5, 10, "pistol")
        ]
        
        for event in events:
            self.fsm.transition(event)
            # Should still be in COMPLETE state
            assert self.fsm.get_current_state() == AgentState.COMPLETE
    
    def test_state_history(self):
        """Test state history recording."""
        # Make some transitions
        self.fsm._transition_to(AgentState.ENGAGE, "test_transition")
        self.fsm._transition_to(AgentState.EVADE, "test_transition_2")
        
        # Check history
        assert len(self.fsm.state_history) == 2
        assert self.fsm.state_history[0].old_state == "explore"
        assert self.fsm.state_history[0].new_state == "engage"
        assert self.fsm.state_history[1].old_state == "engage"
        assert self.fsm.state_history[1].new_state == "evade"
