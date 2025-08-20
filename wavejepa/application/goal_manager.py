"""Goal manager for hierarchical goal management."""

import time
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass

from wavejepa.domain.interfaces import GoalManager, DomainEvent
from wavejepa.domain.goals import (
    Goal, GoalState, GoalType, GoalStatus,
    KillEnemiesGoal, ReachWaypointGoal, CollectItemGoal, 
    SurviveGoal, CompleteScenarioGoal
)
from wavejepa.domain.events import (
    EnemyKilledEvent, WaypointReachedEvent, KeyItemPickedEvent,
    ScenarioCompletedEvent, GoalAdvancedEvent, EventType
)


@dataclass
class GoalManagerConfig:
    """Configuration for the goal manager."""
    scenario_name: str
    waypoints: List[Tuple[str, Tuple[float, float]]]
    target_kills: int
    required_items: List[str]
    max_time: float
    health_threshold: float = 30.0
    ammo_threshold: int = 10


class ConcreteGoalManager:
    """Concrete implementation of goal manager."""
    
    def __init__(self, config: GoalManagerConfig):
        self.config = config
        self.goals: List[Goal] = []
        self.current_goal_index = 0
        self.goal_history: List[GoalAdvancedEvent] = []
        self.scenario_complete = False
        self.start_time = time.time()
        
        # Initialize goals based on scenario
        self._initialize_goals()
    
    def _initialize_goals(self) -> None:
        """Initialize goals based on scenario configuration."""
        # Add waypoint goals
        for waypoint_id, position in self.config.waypoints:
            waypoint_goal = ReachWaypointGoal(
                goal_id=f"waypoint_{waypoint_id}",
                waypoint_id=waypoint_id,
                position=position
            )
            self.goals.append(waypoint_goal)
        
        # Add kill enemies goal
        if self.config.target_kills > 0:
            kill_goal = KillEnemiesGoal(
                goal_id="kill_enemies",
                target_kills=self.config.target_kills,
                priority=2  # Higher priority than waypoints
            )
            self.goals.append(kill_goal)
        
        # Add collect item goals
        for item_name in self.config.required_items:
            item_goal = CollectItemGoal(
                goal_id=f"collect_{item_name}",
                item_name=item_name
            )
            self.goals.append(item_goal)
        
        # Add survive goal
        survive_goal = SurviveGoal(
            goal_id="survive",
            duration=self.config.max_time
        )
        self.goals.append(survive_goal)
        
        # Add complete scenario goal
        complete_goal = CompleteScenarioGoal(
            goal_id="complete_scenario",
            priority=3  # Highest priority
        )
        self.goals.append(complete_goal)
    
    def get_current_goal(self) -> Optional[Goal]:
        """Get the current active goal."""
        if self.current_goal_index < len(self.goals):
            return self.goals[self.current_goal_index]
        return None
    
    def advance_goal(self, event: DomainEvent) -> None:
        """Advance goals based on domain events."""
        current_goal = self.get_current_goal()
        if not current_goal:
            return
        
        # Update current goal based on event
        if event.event_type == EventType.ENEMY_KILLED:
            if isinstance(current_goal, KillEnemiesGoal):
                self._update_goal_progress(current_goal, event)
        
        elif event.event_type == EventType.WAYPOINT_REACHED:
            waypoint_event = event  # type: WaypointReachedEvent
            if (isinstance(current_goal, ReachWaypointGoal) and 
                current_goal.waypoint_id == waypoint_event.waypoint_id):
                self._update_goal_progress(current_goal, event)
        
        elif event.event_type == EventType.KEY_ITEM_PICKED:
            item_event = event  # type: KeyItemPickedEvent
            if (isinstance(current_goal, CollectItemGoal) and 
                current_goal.item_name == item_event.item_name):
                self._update_goal_progress(current_goal, event)
        
        elif event.event_type == EventType.SCENARIO_COMPLETED:
            if isinstance(current_goal, CompleteScenarioGoal):
                self._update_goal_progress(current_goal, event)
        
        # Check if current goal is complete and advance
        self._check_and_advance_goals()
    
    def _update_goal_progress(self, goal: Goal, event: DomainEvent) -> None:
        """Update goal progress and record event."""
        old_progress = goal.progress
        
        # Create goal state from event
        goal_state = self._create_goal_state_from_event(event)
        goal.update(goal_state)
        
        # Record goal advancement event
        goal_event = GoalAdvancedEvent(
            event_type=EventType.GOAL_ADVANCED,
            timestamp=time.time(),
            metadata={},
            goal_id=goal.goal_id,
            old_progress=old_progress,
            new_progress=goal.progress,
            completed=goal.status == GoalStatus.COMPLETED
        )
        self.goal_history.append(goal_event)
    
    def _create_goal_state_from_event(self, event: DomainEvent) -> GoalState:
        """Create goal state from domain event."""
        # This is a simplified version - in practice, you'd maintain
        # a more comprehensive state object
        return GoalState(
            health=100.0,  # Default values - should be updated from actual state
            ammo=50,
            position=(0.0, 0.0),
            kill_count=0,
            waypoints_visited=[],
            items_collected=[],
            enemy_positions=[],
            time_elapsed=time.time() - self.start_time,
            scenario_complete=False
        )
    
    def _check_and_advance_goals(self) -> None:
        """Check if current goal is complete and advance to next."""
        current_goal = self.get_current_goal()
        if not current_goal:
            return
        
        # Check if current goal is complete
        if current_goal.status == GoalStatus.COMPLETED:
            # Get next subgoal or advance to next goal
            next_subgoal = current_goal.next_subgoal()
            if next_subgoal:
                self.goals[self.current_goal_index] = next_subgoal
            else:
                # Advance to next goal in sequence
                self.current_goal_index += 1
                
                # Check if all goals are complete
                if self.current_goal_index >= len(self.goals):
                    self.scenario_complete = True
    
    def is_scenario_complete(self) -> bool:
        """Check if the entire scenario is complete."""
        return self.scenario_complete
    
    def get_goal_progress(self) -> Dict[str, Any]:
        """Get progress information for all goals."""
        progress_info = {
            "current_goal_index": self.current_goal_index,
            "total_goals": len(self.goals),
            "scenario_complete": self.scenario_complete,
            "goals": []
        }
        
        for i, goal in enumerate(self.goals):
            goal_info = {
                "goal_id": goal.goal_id,
                "goal_type": goal.goal_type.value,
                "status": goal.status.value,
                "progress": goal.progress,
                "priority": goal.priority,
                "is_current": i == self.current_goal_index
            }
            progress_info["goals"].append(goal_info)
        
        return progress_info
    
    def update_state(self, state: GoalState) -> None:
        """Update all goals with current state."""
        for goal in self.goals:
            old_progress = goal.progress
            goal.update(state)
            
            # Record progress changes
            if goal.progress != old_progress:
                goal_event = GoalAdvancedEvent(
                    event_type=EventType.GOAL_ADVANCED,
                    timestamp=time.time(),
                    metadata={},
                    goal_id=goal.goal_id,
                    old_progress=old_progress,
                    new_progress=goal.progress,
                    completed=goal.status == GoalStatus.COMPLETED
                )
                self.goal_history.append(goal_event)
        
        # Check for goal advancement
        self._check_and_advance_goals()
    
    def reset(self) -> None:
        """Reset the goal manager."""
        self.current_goal_index = 0
        self.goal_history.clear()
        self.scenario_complete = False
        self.start_time = time.time()
        
        # Reset all goals
        for goal in self.goals:
            goal.status = GoalStatus.PENDING
            goal.progress = 0.0
            goal.start_time = None
            goal.completion_time = None
