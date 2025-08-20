"""Domain events for the WaveJEPA system."""

from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple
from enum import Enum


class EventType(Enum):
    """Types of domain events."""
    ENEMY_SPOTTED = "enemy_spotted"
    ENEMY_KILLED = "enemy_killed"
    TOOK_DAMAGE = "took_damage"
    AMMO_LOW = "ammo_low"
    HEALTH_LOW = "health_low"
    WAYPOINT_REACHED = "waypoint_reached"
    KEY_ITEM_PICKED = "key_item_picked"
    SCENARIO_COMPLETED = "scenario_completed"
    STATE_CHANGED = "state_changed"
    GOAL_ADVANCED = "goal_advanced"


@dataclass
class BaseEvent:
    """Base class for all domain events."""
    event_type: EventType
    timestamp: float
    metadata: Dict[str, Any]


@dataclass
class EnemySpottedEvent(BaseEvent):
    """Event when an enemy is detected."""
    enemy_prob: float
    position: Tuple[float, float]
    distance: float


@dataclass
class EnemyKilledEvent(BaseEvent):
    """Event when an enemy is killed."""
    kill_count: int
    total_kills: int
    weapon_used: str


@dataclass
class TookDamageEvent(BaseEvent):
    """Event when the agent takes damage."""
    damage: float
    health: float
    max_health: float
    damage_source: Optional[str] = None


@dataclass
class AmmoLowEvent(BaseEvent):
    """Event when ammo is low."""
    ammo: int
    threshold: int
    weapon: str


@dataclass
class HealthLowEvent(BaseEvent):
    """Event when health is low."""
    health: float
    threshold: float
    max_health: float


@dataclass
class WaypointReachedEvent(BaseEvent):
    """Event when a waypoint is reached."""
    waypoint_id: str
    position: Tuple[float, float]
    waypoint_type: str


@dataclass
class KeyItemPickedEvent(BaseEvent):
    """Event when a key item is picked up."""
    item_name: str
    item_type: str
    position: Tuple[float, float]


@dataclass
class ScenarioCompletedEvent(BaseEvent):
    """Event when the scenario is completed."""
    score: float
    total_time: float
    kills: int
    items_collected: int


@dataclass
class StateChangedEvent(BaseEvent):
    """Event when agent state changes."""
    old_state: str
    new_state: str
    trigger_event: Optional[str] = None


@dataclass
class GoalAdvancedEvent(BaseEvent):
    """Event when a goal is advanced."""
    goal_id: str
    old_progress: float
    new_progress: float
    completed: bool
