"""Goal management for the WaveJEPA domain."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
from enum import Enum


class GoalType(Enum):
    """Types of goals in the system."""
    KILL_ENEMIES = "kill_enemies"
    REACH_WAYPOINT = "reach_waypoint"
    COLLECT_ITEM = "collect_item"
    SURVIVE = "survive"
    COMPLETE_SCENARIO = "complete_scenario"


class GoalStatus(Enum):
    """Status of a goal."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class GoalState:
    """State information for goal evaluation."""
    health: float
    ammo: int
    position: Tuple[float, float]
    kill_count: int
    waypoints_visited: List[str]
    items_collected: List[str]
    enemy_positions: List[Tuple[float, float]]
    time_elapsed: float
    scenario_complete: bool


class Goal(ABC):
    """Abstract goal interface."""
    
    def __init__(self, goal_id: str, goal_type: GoalType, priority: int = 1):
        self.goal_id = goal_id
        self.goal_type = goal_type
        self.priority = priority
        self.status = GoalStatus.PENDING
        self.progress = 0.0
        self.start_time: Optional[float] = None
        self.completion_time: Optional[float] = None
    
    @abstractmethod
    def is_applicable(self, state: GoalState) -> bool:
        """Check if this goal is applicable in the current state.
        
        Args:
            state: Current goal state
            
        Returns:
            True if goal is applicable
        """
        pass
    
    @abstractmethod
    def evaluate_progress(self, state: GoalState) -> float:
        """Evaluate progress towards this goal [0, 1].
        
        Args:
            state: Current goal state
            
        Returns:
            Progress value between 0 and 1
        """
        pass
    
    @abstractmethod
    def is_complete(self, state: GoalState) -> bool:
        """Check if this goal is complete.
        
        Args:
            state: Current goal state
            
        Returns:
            True if goal is complete
        """
        pass
    
    @abstractmethod
    def next_subgoal(self) -> Optional['Goal']:
        """Get the next subgoal if this one is complete.
        
        Returns:
            Next subgoal or None if no more subgoals
        """
        pass
    
    def update(self, state: GoalState) -> None:
        """Update goal status based on current state."""
        if self.start_time is None:
            self.start_time = state.time_elapsed
        
        if self.is_applicable(state):
            if self.status == GoalStatus.PENDING:
                self.status = GoalStatus.IN_PROGRESS
            
            self.progress = self.evaluate_progress(state)
            
            if self.is_complete(state):
                self.status = GoalStatus.COMPLETED
                self.completion_time = state.time_elapsed


class KillEnemiesGoal(Goal):
    """Goal to kill a specific number of enemies."""
    
    def __init__(self, goal_id: str, target_kills: int, priority: int = 1):
        super().__init__(goal_id, GoalType.KILL_ENEMIES, priority)
        self.target_kills = target_kills
        self.initial_kills = 0
    
    def is_applicable(self, state: GoalState) -> bool:
        return len(state.enemy_positions) > 0 or state.kill_count < self.target_kills
    
    def evaluate_progress(self, state: GoalState) -> float:
        if self.initial_kills == 0:
            self.initial_kills = state.kill_count
        
        kills_achieved = state.kill_count - self.initial_kills
        return min(kills_achieved / self.target_kills, 1.0)
    
    def is_complete(self, state: GoalState) -> bool:
        if self.initial_kills == 0:
            self.initial_kills = state.kill_count
        
        kills_achieved = state.kill_count - self.initial_kills
        return kills_achieved >= self.target_kills
    
    def next_subgoal(self) -> Optional[Goal]:
        return None


class ReachWaypointGoal(Goal):
    """Goal to reach a specific waypoint."""
    
    def __init__(self, goal_id: str, waypoint_id: str, position: Tuple[float, float], 
                 tolerance: float = 50.0, priority: int = 1):
        super().__init__(goal_id, GoalType.REACH_WAYPOINT, priority)
        self.waypoint_id = waypoint_id
        self.target_position = position
        self.tolerance = tolerance
    
    def is_applicable(self, state: GoalState) -> bool:
        return self.waypoint_id not in state.waypoints_visited
    
    def evaluate_progress(self, state: GoalState) -> float:
        distance = self._calculate_distance(state.position, self.target_position)
        max_distance = 1000.0  # Assume max reasonable distance
        return max(0.0, 1.0 - distance / max_distance)
    
    def is_complete(self, state: GoalState) -> bool:
        distance = self._calculate_distance(state.position, self.target_position)
        return distance <= self.tolerance
    
    def next_subgoal(self) -> Optional[Goal]:
        return None
    
    def _calculate_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        return ((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2) ** 0.5


class CollectItemGoal(Goal):
    """Goal to collect a specific item."""
    
    def __init__(self, goal_id: str, item_name: str, priority: int = 1):
        super().__init__(goal_id, GoalType.COLLECT_ITEM, priority)
        self.item_name = item_name
    
    def is_applicable(self, state: GoalState) -> bool:
        return self.item_name not in state.items_collected
    
    def evaluate_progress(self, state: GoalState) -> float:
        return 1.0 if self.item_name in state.items_collected else 0.0
    
    def is_complete(self, state: GoalState) -> bool:
        return self.item_name in state.items_collected
    
    def next_subgoal(self) -> Optional[Goal]:
        return None


class SurviveGoal(Goal):
    """Goal to survive for a certain duration."""
    
    def __init__(self, goal_id: str, duration: float, priority: int = 1):
        super().__init__(goal_id, GoalType.SURVIVE, priority)
        self.duration = duration
    
    def is_applicable(self, state: GoalState) -> bool:
        return state.health > 0
    
    def evaluate_progress(self, state: GoalState) -> float:
        if self.start_time is None:
            return 0.0
        
        elapsed = state.time_elapsed - self.start_time
        return min(elapsed / self.duration, 1.0)
    
    def is_complete(self, state: GoalState) -> bool:
        if self.start_time is None:
            return False
        
        elapsed = state.time_elapsed - self.start_time
        return elapsed >= self.duration
    
    def next_subgoal(self) -> Optional[Goal]:
        return None


class CompleteScenarioGoal(Goal):
    """Goal to complete the entire scenario."""
    
    def __init__(self, goal_id: str, priority: int = 1):
        super().__init__(goal_id, GoalType.COMPLETE_SCENARIO, priority)
    
    def is_applicable(self, state: GoalState) -> bool:
        return True  # Always applicable
    
    def evaluate_progress(self, state: GoalState) -> float:
        return 1.0 if state.scenario_complete else 0.0
    
    def is_complete(self, state: GoalState) -> bool:
        return state.scenario_complete
    
    def next_subgoal(self) -> Optional[Goal]:
        return None


class GoalTerminationPredicate:
    """Predicates for determining when goals should terminate."""
    
    @staticmethod
    def health_critical(state: GoalState, threshold: float = 10.0) -> bool:
        """Check if health is critically low."""
        return state.health <= threshold
    
    @staticmethod
    def ammo_exhausted(state: GoalState, threshold: int = 0) -> bool:
        """Check if ammo is exhausted."""
        return state.ammo <= threshold
    
    @staticmethod
    def time_expired(state: GoalState, max_time: float) -> bool:
        """Check if maximum time has expired."""
        return state.time_elapsed >= max_time
    
    @staticmethod
    def scenario_failed(state: GoalState) -> bool:
        """Check if scenario has failed."""
        return state.health <= 0
    
    @staticmethod
    def no_enemies_remaining(state: GoalState, cooldown_frames: int = 30) -> bool:
        """Check if no enemies are remaining for a cooldown period."""
        # This would need to be implemented with frame counting logic
        return len(state.enemy_positions) == 0
