"""Finite State Machine for agent behavior control."""

import time
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass

from wavejepa.domain.interfaces import AgentState, DomainEvent
from wavejepa.domain.events import (
    EnemySpottedEvent, EnemyKilledEvent, TookDamageEvent, 
    AmmoLowEvent, HealthLowEvent, WaypointReachedEvent,
    StateChangedEvent, EventType
)


@dataclass
class FSMConfig:
    """Configuration for the FSM."""
    engage_threshold: float = 0.6
    ammo_min_threshold: int = 3
    engage_cooldown_frames: int = 6
    health_critical_threshold: float = 30.0
    ammo_low_threshold: int = 10


class AgentStateMachine:
    """Finite state machine for agent behavior control."""
    
    def __init__(self, config: FSMConfig):
        self.config = config
        self.current_state = AgentState.EXPLORE
        self.previous_state = AgentState.EXPLORE
        self.state_entry_time = time.time()
        self.enemy_kill_cooldown = 0
        self.last_enemy_kill_time = 0.0
        self.state_history: List[StateChangedEvent] = []
        
        # State transition handlers
        self._transition_handlers: Dict[AgentState, Callable[[DomainEvent], None]] = {
            AgentState.EXPLORE: self._handle_explore_transitions,
            AgentState.ENGAGE: self._handle_engage_transitions,
            AgentState.EVADE: self._handle_evade_transitions,
            AgentState.RELOAD: self._handle_reload_transitions,
            AgentState.NAVIGATE: self._handle_navigate_transitions,
            AgentState.COMPLETE: self._handle_complete_transitions,
        }
    
    def get_current_state(self) -> AgentState:
        """Get current agent state."""
        return self.current_state
    
    def get_state_duration(self) -> float:
        """Get duration of current state in seconds."""
        return time.time() - self.state_entry_time
    
    def transition(self, event: DomainEvent) -> None:
        """Transition based on domain event."""
        if event.event_type == EventType.ENEMY_KILLED:
            self.last_enemy_kill_time = time.time()
            self.enemy_kill_cooldown = self.config.engage_cooldown_frames
        
        # Handle state-specific transitions
        handler = self._transition_handlers.get(self.current_state)
        if handler:
            handler(event)
        
        # Decrement cooldown after handling transitions
        if self.enemy_kill_cooldown > 0:
            self.enemy_kill_cooldown -= 1
            
        # Check for cooldown-based transitions
        if (self.current_state == AgentState.ENGAGE and 
            self.enemy_kill_cooldown <= 0 and 
            self.last_enemy_kill_time > 0):
            self._transition_to(AgentState.NAVIGATE, "enemy_killed_cooldown_expired")
    
    def _transition_to(self, new_state: AgentState, trigger_event: Optional[str] = None) -> None:
        """Transition to a new state."""
        if new_state != self.current_state:
            self.previous_state = self.current_state
            self.current_state = new_state
            self.state_entry_time = time.time()
            
            # Record state change event
            state_event = StateChangedEvent(
                event_type=EventType.STATE_CHANGED,
                timestamp=time.time(),
                metadata={},
                old_state=self.previous_state.value,
                new_state=new_state.value,
                trigger_event=trigger_event
            )
            self.state_history.append(state_event)
    
    def _handle_explore_transitions(self, event: DomainEvent) -> None:
        """Handle transitions from EXPLORE state."""
        if event.event_type == EventType.ENEMY_SPOTTED:
            enemy_event = event  # type: EnemySpottedEvent
            if (enemy_event.enemy_prob > self.config.engage_threshold and 
                hasattr(event, 'ammo') and event.ammo > self.config.ammo_min_threshold):
                self._transition_to(AgentState.ENGAGE, "enemy_spotted")
        
        elif event.event_type == EventType.HEALTH_LOW:
            self._transition_to(AgentState.EVADE, "health_low")
        
        elif event.event_type == EventType.AMMO_LOW:
            self._transition_to(AgentState.RELOAD, "ammo_low")
    
    def _handle_engage_transitions(self, event: DomainEvent) -> None:
        """Handle transitions from ENGAGE state."""
        if event.event_type == EventType.ENEMY_KILLED:
            # Don't transition immediately - let cooldown handle it
            pass
        
        elif event.event_type == EventType.HEALTH_LOW:
            self._transition_to(AgentState.EVADE, "health_low")
        
        elif event.event_type == EventType.AMMO_LOW:
            self._transition_to(AgentState.RELOAD, "ammo_low")
        
        elif event.event_type == EventType.ENEMY_SPOTTED:
            enemy_event = event  # type: EnemySpottedEvent
            if enemy_event.enemy_prob < self.config.engage_threshold * 0.5:
                self._transition_to(AgentState.NAVIGATE, "enemy_prob_low")
    
    def _handle_evade_transitions(self, event: DomainEvent) -> None:
        """Handle transitions from EVADE state."""
        if event.event_type == EventType.HEALTH_LOW:
            health_event = event  # type: HealthLowEvent
            if health_event.health > self.config.health_critical_threshold * 1.5:
                self._transition_to(AgentState.EXPLORE, "health_recovered")
        
        elif event.event_type == EventType.ENEMY_SPOTTED:
            enemy_event = event  # type: EnemySpottedEvent
            if enemy_event.enemy_prob > self.config.engage_threshold:
                self._transition_to(AgentState.ENGAGE, "enemy_spotted")
    
    def _handle_reload_transitions(self, event: DomainEvent) -> None:
        """Handle transitions from RELOAD state."""
        if event.event_type == EventType.AMMO_LOW:
            ammo_event = event  # type: AmmoLowEvent
            if ammo_event.ammo > self.config.ammo_low_threshold:
                self._transition_to(AgentState.EXPLORE, "ammo_recovered")
        
        elif event.event_type == EventType.ENEMY_SPOTTED:
            enemy_event = event  # type: EnemySpottedEvent
            if (enemy_event.enemy_prob > self.config.engage_threshold and 
                hasattr(event, 'ammo') and event.ammo > self.config.ammo_min_threshold):
                self._transition_to(AgentState.ENGAGE, "enemy_spotted")
    
    def _handle_navigate_transitions(self, event: DomainEvent) -> None:
        """Handle transitions from NAVIGATE state."""
        if event.event_type == EventType.ENEMY_SPOTTED:
            enemy_event = event  # type: EnemySpottedEvent
            if (enemy_event.enemy_prob > self.config.engage_threshold and 
                hasattr(event, 'ammo') and event.ammo > self.config.ammo_min_threshold):
                self._transition_to(AgentState.ENGAGE, "enemy_spotted")
        
        elif event.event_type == EventType.WAYPOINT_REACHED:
            self._transition_to(AgentState.EXPLORE, "waypoint_reached")
        
        elif event.event_type == EventType.HEALTH_LOW:
            self._transition_to(AgentState.EVADE, "health_low")
    
    def _handle_complete_transitions(self, event: DomainEvent) -> None:
        """Handle transitions from COMPLETE state."""
        # No transitions from COMPLETE state
        pass
    
    def should_use_mode1(self, enemy_prob: float, ammo: int) -> bool:
        """Determine if Mode-1 (reactive policy) should be used."""
        if self.current_state == AgentState.ENGAGE:
            return True
        
        if (enemy_prob > self.config.engage_threshold and 
            ammo > self.config.ammo_min_threshold):
            return True
        
        return False
    
    def get_state_info(self) -> Dict[str, Any]:
        """Get information about current state."""
        return {
            "current_state": self.current_state.value,
            "previous_state": self.previous_state.value,
            "state_duration": self.get_state_duration(),
            "enemy_kill_cooldown": self.enemy_kill_cooldown,
            "last_enemy_kill_time": self.last_enemy_kill_time,
            "state_history_length": len(self.state_history)
        }
    
    def reset(self) -> None:
        """Reset the FSM to initial state."""
        self.current_state = AgentState.EXPLORE
        self.previous_state = AgentState.EXPLORE
        self.state_entry_time = time.time()
        self.enemy_kill_cooldown = 0
        self.last_enemy_kill_time = 0.0
        self.state_history.clear()
