"""Goal manager for hierarchical goal management."""

import logging
from typing import Dict, Any, Optional, List, Tuple
from abc import ABC, abstractmethod

from wavejepa.domain.interfaces import Goal, GoalManager, DomainEvent
from wavejepa.domain.interfaces import (
    EnemyKilled, WaypointReached, KeyItemPicked, ScenarioCompleted
)

logger = logging.getLogger(__name__)


class ClearRoomGoal(Goal):
    """Goal to clear a room of enemies."""
    
    def __init__(self, room_id: str, required_kills: int, initial_kill_count: int = 0):
        """Initialize clear room goal.
        
        Args:
            room_id: Identifier for the room
            required_kills: Number of enemies to kill
            initial_kill_count: Starting kill count
        """
        self.room_id = room_id
        self.required_kills = required_kills
        self.initial_kill_count = initial_kill_count
        self._next_subgoal: Optional[Goal] = None
    
    def is_applicable(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is applicable."""
        return True  # Always applicable until complete
    
    def progress(self, state: Dict[str, Any]) -> float:
        """Get progress towards clearing the room."""
        current_kills = state.get("kill_count", 0) - self.initial_kill_count
        return min(1.0, max(0.0, current_kills / self.required_kills))
    
    def is_complete(self, state: Dict[str, Any]) -> bool:
        """Check if room is cleared."""
        current_kills = state.get("kill_count", 0) - self.initial_kill_count
        return current_kills >= self.required_kills
    
    def next_subgoal(self) -> Optional[Goal]:
        """Get next subgoal."""
        return self._next_subgoal
    
    def set_next_subgoal(self, goal: Goal) -> None:
        """Set the next subgoal."""
        self._next_subgoal = goal


class ReachWaypointGoal(Goal):
    """Goal to reach a specific waypoint."""
    
    def __init__(self, waypoint_id: str, position: Tuple[float, float], tolerance: float = 2.0):
        """Initialize waypoint goal.
        
        Args:
            waypoint_id: Identifier for the waypoint
            position: Target position (x, y)
            tolerance: Distance tolerance for completion
        """
        self.waypoint_id = waypoint_id
        self.position = position
        self.tolerance = tolerance
        self._next_subgoal: Optional[Goal] = None
    
    def is_applicable(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is applicable."""
        return True  # Always applicable until complete
    
    def progress(self, state: Dict[str, Any]) -> float:
        """Get progress towards waypoint."""
        agent_pos = state.get("position", (0.0, 0.0))
        distance = ((agent_pos[0] - self.position[0])**2 + 
                   (agent_pos[1] - self.position[1])**2)**0.5
        
        # Assume max distance of 100 units for progress calculation
        max_distance = 100.0
        return max(0.0, 1.0 - distance / max_distance)
    
    def is_complete(self, state: Dict[str, Any]) -> bool:
        """Check if waypoint is reached."""
        agent_pos = state.get("position", (0.0, 0.0))
        distance = ((agent_pos[0] - self.position[0])**2 + 
                   (agent_pos[1] - self.position[1])**2)**0.5
        return distance <= self.tolerance
    
    def next_subgoal(self) -> Optional[Goal]:
        """Get next subgoal."""
        return self._next_subgoal
    
    def set_next_subgoal(self, goal: Goal) -> None:
        """Set the next subgoal."""
        self._next_subgoal = goal


class AcquireKeyGoal(Goal):
    """Goal to acquire a specific key item."""
    
    def __init__(self, key_name: str):
        """Initialize key acquisition goal.
        
        Args:
            key_name: Name of the key to acquire
        """
        self.key_name = key_name
        self._next_subgoal: Optional[Goal] = None
    
    def is_applicable(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is applicable."""
        return True  # Always applicable until complete
    
    def progress(self, state: Dict[str, Any]) -> float:
        """Get progress towards key acquisition."""
        inventory = state.get("inventory", {})
        return 1.0 if self.key_name in inventory else 0.0
    
    def is_complete(self, state: Dict[str, Any]) -> bool:
        """Check if key is acquired."""
        inventory = state.get("inventory", {})
        return self.key_name in inventory
    
    def next_subgoal(self) -> Optional[Goal]:
        """Get next subgoal."""
        return self._next_subgoal
    
    def set_next_subgoal(self, goal: Goal) -> None:
        """Set the next subgoal."""
        self._next_subgoal = goal


class ExitLevelGoal(Goal):
    """Goal to exit the level."""
    
    def __init__(self):
        """Initialize exit level goal."""
        self._next_subgoal: Optional[Goal] = None
    
    def is_applicable(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is applicable."""
        return True  # Always applicable until complete
    
    def progress(self, state: Dict[str, Any]) -> float:
        """Get progress towards level exit."""
        # This is typically binary - either at exit or not
        return 1.0 if state.get("at_exit", False) else 0.0
    
    def is_complete(self, state: Dict[str, Any]) -> bool:
        """Check if level is exited."""
        return state.get("at_exit", False)
    
    def next_subgoal(self) -> Optional[Goal]:
        """Get next subgoal."""
        return self._next_subgoal
    
    def set_next_subgoal(self, goal: Goal) -> None:
        """Set the next subgoal."""
        self._next_subgoal = goal


class ScenarioGoal(Goal):
    """Top-level scenario goal that manages subgoals."""
    
    def __init__(self, scenario_name: str, subgoals: List[Goal]):
        """Initialize scenario goal.
        
        Args:
            scenario_name: Name of the scenario
            subgoals: List of subgoals to complete in order
        """
        self.scenario_name = scenario_name
        self.subgoals = subgoals
        self.current_subgoal_idx = 0
        
        # Link subgoals
        for i in range(len(subgoals) - 1):
            subgoals[i].set_next_subgoal(subgoals[i + 1])
    
    def is_applicable(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is applicable."""
        return self.current_subgoal_idx < len(self.subgoals)
    
    def progress(self, state: Dict[str, Any]) -> float:
        """Get overall scenario progress."""
        if not self.subgoals:
            return 1.0
        
        completed = self.current_subgoal_idx
        current_progress = 0.0
        
        if self.current_subgoal_idx < len(self.subgoals):
            current_goal = self.subgoals[self.current_subgoal_idx]
            current_progress = current_goal.progress(state)
        
        total_progress = (completed + current_progress) / len(self.subgoals)
        return min(1.0, max(0.0, total_progress))
    
    def is_complete(self, state: Dict[str, Any]) -> bool:
        """Check if scenario is complete."""
        return self.current_subgoal_idx >= len(self.subgoals)
    
    def next_subgoal(self) -> Optional[Goal]:
        """Get next subgoal."""
        if self.current_subgoal_idx < len(self.subgoals):
            return self.subgoals[self.current_subgoal_idx]
        return None
    
    def advance_to_next_subgoal(self) -> None:
        """Advance to the next subgoal."""
        if self.current_subgoal_idx < len(self.subgoals):
            self.current_subgoal_idx += 1
            logger.info(f"Advanced to subgoal {self.current_subgoal_idx}/{len(self.subgoals)}")


class HierarchicalGoalManager(GoalManager):
    """Hierarchical goal manager implementation."""
    
    def __init__(self, scenario_goal: Optional[ScenarioGoal] = None):
        """Initialize goal manager.
        
        Args:
            scenario_goal: Initial scenario goal
        """
        self.scenario_goal = scenario_goal
        self.current_state: Dict[str, Any] = {}
        
        logger.info("HierarchicalGoalManager initialized")
    
    def get_current_goal(self) -> Optional[Goal]:
        """Get the current active goal."""
        if self.scenario_goal is None:
            return None
        
        if self.scenario_goal.is_complete(self.current_state):
            return None
        
        return self.scenario_goal.next_subgoal()
    
    def advance_goal(self, event: DomainEvent) -> None:
        """Advance goals based on domain events."""
        if self.scenario_goal is None:
            return
        
        current_goal = self.get_current_goal()
        if current_goal is None:
            return
        
        # Check if current goal is complete
        if current_goal.is_complete(self.current_state):
            logger.info(f"Goal completed: {type(current_goal).__name__}")
            
            # Advance scenario goal
            self.scenario_goal.advance_to_next_subgoal()
            
            # Check if scenario is complete
            if self.scenario_goal.is_complete(self.current_state):
                logger.info("Scenario completed!")
    
    def is_scenario_complete(self) -> bool:
        """Check if the entire scenario is complete."""
        if self.scenario_goal is None:
            return True
        return self.scenario_goal.is_complete(self.current_state)
    
    def update_state(self, state: Dict[str, Any]) -> None:
        """Update the current agent state.
        
        Args:
            state: New agent state
        """
        self.current_state.update(state)
    
    def set_scenario_goal(self, scenario_goal: ScenarioGoal) -> None:
        """Set a new scenario goal.
        
        Args:
            scenario_goal: New scenario goal
        """
        self.scenario_goal = scenario_goal
        logger.info(f"Set new scenario goal: {scenario_goal.scenario_name}")
    
    def get_progress(self) -> float:
        """Get overall scenario progress."""
        if self.scenario_goal is None:
            return 1.0
        return self.scenario_goal.progress(self.current_state)
    
    def get_state(self) -> Dict[str, Any]:
        """Get current goal manager state for intrinsic cost computation.
        
        Returns:
            Dictionary containing goal state information
        """
        state = {
            "current_goal_type": "none",
            "goal_progress": 0.0,
            "scenario_progress": 0.0,
            "subgoal_index": 0,
            "total_subgoals": 0,
        }
        
        if self.scenario_goal is not None:
            state["scenario_progress"] = self.scenario_goal.progress(self.current_state)
            state["total_subgoals"] = len(self.scenario_goal.subgoals)
            state["subgoal_index"] = self.scenario_goal.current_subgoal_idx
            
            current_goal = self.get_current_goal()
            if current_goal is not None:
                state["current_goal_type"] = type(current_goal).__name__
                state["goal_progress"] = current_goal.progress(self.current_state)
        
        return state


class GoalFactory:
    """Factory for creating goals from configuration."""
    
    @staticmethod
    def create_scenario_goal(scenario_name: str, waypoint_provider) -> ScenarioGoal:
        """Create a scenario goal based on scenario name and waypoint provider.
        
        Args:
            scenario_name: Name of the scenario
            waypoint_provider: Waypoint provider for the scenario
            
        Returns:
            Scenario goal
        """
        if scenario_name == "basic":
            return GoalFactory.create_basic_scenario()
        elif scenario_name == "deadly_corridor":
            return GoalFactory.create_deadly_corridor_scenario()
        else:
            # Create a generic scenario based on waypoints
            subgoals = []
            if waypoint_provider and waypoint_provider.waypoints:
                for i, waypoint in enumerate(waypoint_provider.waypoints):
                    if i == 0:  # First waypoint - clear room
                        subgoals.append(ClearRoomGoal(f"room_{i}", required_kills=1))
                    else:  # Subsequent waypoints - reach waypoint
                        subgoals.append(ReachWaypointGoal(
                            waypoint.id, 
                            position=(waypoint.x, waypoint.y)
                        ))
                
                # Add exit goal if last waypoint is marked as exit
                if waypoint_provider.waypoints and waypoint_provider.waypoints[-1].is_exit:
                    subgoals.append(ExitLevelGoal())
            
            return ScenarioGoal(scenario_name, subgoals)
    
    @staticmethod
    def create_scenario_from_config(config: Dict[str, Any]) -> ScenarioGoal:
        """Create a scenario goal from configuration.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            Scenario goal
        """
        scenario_name = config.get("name", "default_scenario")
        subgoals_config = config.get("subgoals", [])
        
        subgoals = []
        for subgoal_config in subgoals_config:
            goal_type = subgoal_config.get("type")
            
            if goal_type == "clear_room":
                goal = ClearRoomGoal(
                    room_id=subgoal_config["room_id"],
                    required_kills=subgoal_config["required_kills"],
                    initial_kill_count=subgoal_config.get("initial_kill_count", 0)
                )
            elif goal_type == "reach_waypoint":
                goal = ReachWaypointGoal(
                    waypoint_id=subgoal_config["waypoint_id"],
                    position=tuple(subgoal_config["position"]),
                    tolerance=subgoal_config.get("tolerance", 2.0)
                )
            elif goal_type == "acquire_key":
                goal = AcquireKeyGoal(
                    key_name=subgoal_config["key_name"]
                )
            elif goal_type == "exit_level":
                goal = ExitLevelGoal()
            else:
                raise ValueError(f"Unknown goal type: {goal_type}")
            
            subgoals.append(goal)
        
        return ScenarioGoal(scenario_name, subgoals)
    
    @staticmethod
    def create_deadly_corridor_scenario() -> ScenarioGoal:
        """Create the deadly corridor scenario."""
        subgoals = [
            ClearRoomGoal("corridor_1", required_kills=3),
            ReachWaypointGoal("waypoint_1", position=(50.0, 25.0)),
            ClearRoomGoal("corridor_2", required_kills=5),
            ReachWaypointGoal("waypoint_2", position=(100.0, 50.0)),
            AcquireKeyGoal("red_key"),
            ExitLevelGoal()
        ]
        
        return ScenarioGoal("deadly_corridor", subgoals)
    
    @staticmethod
    def create_basic_scenario() -> ScenarioGoal:
        """Create a basic scenario for testing."""
        subgoals = [
            ClearRoomGoal("room_1", required_kills=2),
            ReachWaypointGoal("exit", position=(25.0, 25.0)),
            ExitLevelGoal()
        ]
        
        return ScenarioGoal("basic_test", subgoals)
