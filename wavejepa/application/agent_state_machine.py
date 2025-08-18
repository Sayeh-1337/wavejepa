"""Agent state machine implementation using State pattern."""

import logging
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

from wavejepa.domain.interfaces import (
    AgentState, AgentStateMachine, DomainEvent, Observation, Action
)
from wavejepa.domain.interfaces import (
    EnemySpotted, EnemyKilled, TookDamage, AmmoLow, HealthLow, 
    WaypointReached, KeyItemPicked, ScenarioCompleted
)

logger = logging.getLogger(__name__)


class AgentStateBase(ABC):
    """Base class for agent states."""
    
    def __init__(self, state_machine: 'FiniteStateMachine'):
        """Initialize state.
        
        Args:
            state_machine: Reference to the state machine
        """
        self.state_machine = state_machine
    
    @abstractmethod
    def on_enter(self) -> None:
        """Called when entering this state."""
        pass
    
    @abstractmethod
    def on_event(self, event: DomainEvent) -> None:
        """Handle domain event.
        
        Args:
            event: Domain event
        """
        pass
    
    @abstractmethod
    def act(self, observation: Observation) -> Action:
        """Act based on current state.
        
        Args:
            observation: Current observation
            
        Returns:
            Action to take
        """
        pass
    
    def on_exit(self) -> None:
        """Called when exiting this state."""
        pass


class ExploreState(AgentStateBase):
    """Explore state - search for enemies and objectives."""
    
    def __init__(self, state_machine: 'FiniteStateMachine'):
        super().__init__(state_machine)
        self.explore_counter = 0
        self.turn_direction = 1  # 1 for right, -1 for left
    
    def on_enter(self) -> None:
        """Enter explore state."""
        logger.debug("Entering EXPLORE state")
        self.explore_counter = 0
    
    def on_event(self, event: DomainEvent) -> None:
        """Handle events in explore state."""
        if isinstance(event, EnemySpotted):
            if event.enemy_prob > 0.3:  # Lower threshold for more aggressive engagement
                self.state_machine.transition_to(AgentState.ENGAGE)
        elif isinstance(event, AmmoLow):
            self.state_machine.transition_to(AgentState.RELOAD)
        elif isinstance(event, HealthLow):
            self.state_machine.transition_to(AgentState.EVADE)
    
    def act(self, observation: Observation) -> Action:
        """Act in explore state - move forward and look around."""
        self.explore_counter += 1
        
        # Check for enemies in observation (simplified detection)
        # In a real implementation, this would use the perception system
        enemy_detected = False
        if hasattr(observation, 'get') and callable(observation.get):
            enemy_prob = observation.get('enemy_prob', 0.0)
            if enemy_prob > 0.3:
                enemy_detected = True
                self.state_machine.transition_to(AgentState.ENGAGE)
                return 6  # ATTACK immediately
        
        # If no enemies, explore with movement and occasional turning
        if self.explore_counter % 20 == 0:  # Turn every 20 frames
            if self.turn_direction == 1:
                action = 5  # TURN_RIGHT
                self.turn_direction = -1
            else:
                action = 4  # TURN_LEFT
                self.turn_direction = 1
        else:
            # Move forward while exploring
            action = 2  # MOVE_FORWARD
        
        return action


class EngageState(AgentStateBase):
    """Engage state - fight enemies."""
    
    def __init__(self, state_machine: 'FiniteStateMachine'):
        super().__init__(state_machine)
        self.enemy_killed_frames = 0
        self.enemy_prob_threshold = 0.1
        self.strafe_direction = 1  # 1 for right, -1 for left
        self.strafe_counter = 0
        self.attack_counter = 0
    
    def on_enter(self) -> None:
        """Enter engage state."""
        logger.debug("Entering ENGAGE state")
        self.enemy_killed_frames = 0
        self.strafe_counter = 0
        self.attack_counter = 0
    
    def on_event(self, event: DomainEvent) -> None:
        """Handle events in engage state."""
        if isinstance(event, EnemyKilled):
            self.enemy_killed_frames = 0  # Reset counter
        elif isinstance(event, AmmoLow):
            self.state_machine.transition_to(AgentState.RELOAD)
        elif isinstance(event, HealthLow):
            self.state_machine.transition_to(AgentState.EVADE)
    
    def act(self, observation: Observation) -> Action:
        """Act in engage state - strafe and attack enemies."""
        # Check if we should transition to navigate (enemy killed and no more enemies)
        if hasattr(observation, 'get') and callable(observation.get):
            enemy_prob = observation.get('enemy_prob', 0.0)
            if enemy_prob < self.enemy_prob_threshold:
                self.enemy_killed_frames += 1
                if self.enemy_killed_frames >= 5:  # Wait 5 frames to confirm
                    self.state_machine.transition_to(AgentState.NAVIGATE_TO_GOAL)
            else:
                self.enemy_killed_frames = 0
        
        # Implement strafe-and-attack behavior
        self.strafe_counter += 1
        self.attack_counter += 1
        
        # Strafe every 2-4 frames
        if self.strafe_counter >= 3:
            self.strafe_counter = 0
            # Alternate strafe direction
            if self.strafe_direction == 1:
                action = 1  # MOVE_RIGHT
                self.strafe_direction = -1
            else:
                action = 0  # MOVE_LEFT
                self.strafe_direction = 1
        # Attack every 1-2 frames when not strafing
        elif self.attack_counter >= 2:
            self.attack_counter = 0
            action = 6  # ATTACK
        else:
            # Move forward while engaging
            action = 2  # MOVE_FORWARD
        
        return action


class EvadeState(AgentStateBase):
    """Evade state - avoid enemies and find cover."""
    
    def __init__(self, state_machine: 'FiniteStateMachine'):
        super().__init__(state_machine)
        self.evade_counter = 0
        self.strafe_direction = 1  # 1 for right, -1 for left
    
    def on_enter(self) -> None:
        """Enter evade state."""
        logger.debug("Entering EVADE state")
        self.evade_counter = 0
    
    def on_event(self, event: DomainEvent) -> None:
        """Handle events in evade state."""
        if isinstance(event, HealthLow):
            # Stay in evade if health is still low
            pass
        elif isinstance(event, AmmoLow):
            self.state_machine.transition_to(AgentState.RELOAD)
        else:
            # If health recovered, go back to explore
            self.state_machine.transition_to(AgentState.EXPLORE)
    
    def act(self, observation: Observation) -> Action:
        """Act in evade state - move away from threats with strafing."""
        self.evade_counter += 1
        
        # Evasion pattern: strafe while backing away
        if self.evade_counter % 4 == 0:  # Strafe every 4 frames
            if self.strafe_direction == 1:
                action = 1  # MOVE_RIGHT
                self.strafe_direction = -1
            else:
                action = 0  # MOVE_LEFT
                self.strafe_direction = 1
        elif self.evade_counter % 2 == 0:  # Back away every 2 frames
            action = 3  # MOVE_BACKWARD
        else:
            # Occasionally turn to look for cover
            action = 4  # TURN_LEFT
        
        return action


class ReloadState(AgentStateBase):
    """Reload state - find ammo or wait for reload."""
    
    def on_enter(self) -> None:
        """Enter reload state."""
        logger.debug("Entering RELOAD state")
    
    def on_event(self, event: DomainEvent) -> None:
        """Handle events in reload state."""
        if isinstance(event, AmmoLow):
            # Stay in reload if still low on ammo
            pass
        else:
            # Ammo recovered, go back to explore
            self.state_machine.transition_to(AgentState.EXPLORE)
    
    def act(self, observation: Observation) -> Action:
        """Act in reload state - look for ammo or wait."""
        return self.state_machine.get_reload_action()


class NavigateToGoalState(AgentStateBase):
    """Navigate to goal state - move towards objective."""
    
    def on_enter(self) -> None:
        """Enter navigate state."""
        logger.debug("Entering NAVIGATE_TO_GOAL state")
    
    def on_event(self, event: DomainEvent) -> None:
        """Handle events in navigate state."""
        if isinstance(event, EnemySpotted):
            if event.enemy_prob > 0.5:  # Medium confidence enemy detection
                self.state_machine.transition_to(AgentState.ENGAGE)
        elif isinstance(event, WaypointReached):
            # Waypoint reached, check if scenario is complete
            if self.state_machine.is_scenario_complete():
                self.state_machine.transition_to(AgentState.COMPLETE)
            else:
                self.state_machine.transition_to(AgentState.EXPLORE)
        elif isinstance(event, AmmoLow):
            self.state_machine.transition_to(AgentState.RELOAD)
        elif isinstance(event, HealthLow):
            self.state_machine.transition_to(AgentState.EVADE)
    
    def act(self, observation: Observation) -> Action:
        """Act in navigate state - move towards goal."""
        return self.state_machine.get_navigate_action()


class CompleteState(AgentStateBase):
    """Complete state - scenario finished."""
    
    def on_enter(self) -> None:
        """Enter complete state."""
        logger.debug("Entering COMPLETE state")
    
    def on_event(self, event: DomainEvent) -> None:
        """Handle events in complete state."""
        # No transitions from complete state
        pass
    
    def act(self, observation: Observation) -> Action:
        """Act in complete state - no action needed."""
        return self.state_machine.get_noop_action()


class FiniteStateMachine(AgentStateMachine):
    """Finite state machine for agent behavior."""
    
    def __init__(self, action_space_size: int = 8):
        """Initialize the state machine.
        
        Args:
            action_space_size: Size of the action space
        """
        self.action_space_size = action_space_size
        self.current_state: AgentState = AgentState.EXPLORE
        self.state_objects: Dict[AgentState, AgentStateBase] = {}
        
        # Initialize state objects
        self.state_objects[AgentState.EXPLORE] = ExploreState(self)
        self.state_objects[AgentState.ENGAGE] = EngageState(self)
        self.state_objects[AgentState.EVADE] = EvadeState(self)
        self.state_objects[AgentState.RELOAD] = ReloadState(self)
        self.state_objects[AgentState.NAVIGATE_TO_GOAL] = NavigateToGoalState(self)
        self.state_objects[AgentState.COMPLETE] = CompleteState(self)
        
        # Enter initial state
        self.state_objects[self.current_state].on_enter()
        
        logger.info("FiniteStateMachine initialized")
    
    def get_current_state(self) -> AgentState:
        """Get current agent state."""
        return self.current_state
    
    def transition(self, event: DomainEvent) -> None:
        """Transition based on domain event."""
        current_state_obj = self.state_objects[self.current_state]
        current_state_obj.on_event(event)
    
    def transition_to(self, new_state: AgentState) -> None:
        """Transition to a new state.
        
        Args:
            new_state: New state to transition to
        """
        if new_state != self.current_state:
            # Exit current state
            self.state_objects[self.current_state].on_exit()
            
            # Update state
            old_state = self.current_state
            self.current_state = new_state
            
            # Enter new state
            self.state_objects[self.current_state].on_enter()
            
            logger.debug(f"State transition: {old_state.value} -> {new_state.value}")
    
    def act(self, observation: Observation) -> Action:
        """Act based on current state."""
        return self.state_objects[self.current_state].act(observation)
    
    def is_scenario_complete(self) -> bool:
        """Check if scenario is complete."""
        # This should be implemented by the agent that owns this FSM
        return False
    
    # Action generation methods (to be overridden by agent)
    def get_default_action(self) -> Action:
        """Get default action (move forward)."""
        # Default: move forward
        return 2  # MOVE_FORWARD
    
    def get_engage_action(self) -> Action:
        """Get engage action (strafe and fire)."""
        # Default: attack
        return 6  # ATTACK
    
    def get_evade_action(self) -> Action:
        """Get evade action (move backward)."""
        # Default: move backward
        return 3  # MOVE_BACKWARD
    
    def get_reload_action(self) -> Action:
        """Get reload action (use)."""
        # Default: use (reload)
        return 7  # USE
    
    def get_navigate_action(self) -> Action:
        """Get navigate action (move forward)."""
        # Default: move forward
        return 2  # MOVE_FORWARD
    
    def get_noop_action(self) -> Action:
        """Get no-op action."""
        # Default: no action
        return 0  # No action
    
    def set_action_generators(self, generators: Dict[str, callable]) -> None:
        """Set custom action generators.
        
        Args:
            generators: Dictionary mapping action names to generator functions
        """
        if 'default' in generators:
            self.get_default_action = generators['default']
        if 'engage' in generators:
            self.get_engage_action = generators['engage']
        if 'evade' in generators:
            self.get_evade_action = generators['evade']
        if 'reload' in generators:
            self.get_reload_action = generators['reload']
        if 'navigate' in generators:
            self.get_navigate_action = generators['navigate']
        if 'noop' in generators:
            self.get_noop_action = generators['noop']
