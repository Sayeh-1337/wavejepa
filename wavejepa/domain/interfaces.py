"""Core interfaces and protocols for the WaveJEPA domain."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple, Protocol, Callable
from enum import Enum
import torch

from wavejepa.domain.types import (
    Action,
    ActionSequence,
    CandidateSequence,
    HyperVector,
    IntrinsicCost,
    LatentGrid,
    Observation,
    Tensor,
    TimeStep,
    Value,
    # LLM types
    GoalSpec,
    Constraints,
    PlanSketch,
    PreferenceDelta,
    Critique,
    Skill,
)


class AgentState(Enum):
    """Agent behavior states for the FSM."""
    EXPLORE = "explore"
    ENGAGE = "engage"
    EVADE = "evade"
    RELOAD = "reload"
    NAVIGATE = "navigate"
    COMPLETE = "complete"


class DomainEvent(ABC):
    """Base class for domain events."""
    
    @property
    @abstractmethod
    def event_type(self) -> str:
        """Get the event type identifier."""
        pass


class EnemySpotted(DomainEvent):
    """Event when an enemy is detected."""
    
    def __init__(self, enemy_prob: float, position: Tuple[float, float]):
        self.enemy_prob = enemy_prob
        self.position = position
    
    @property
    def event_type(self) -> str:
        return "enemy_spotted"


class EnemyKilled(DomainEvent):
    """Event when an enemy is killed."""
    
    def __init__(self, kill_count: int):
        self.kill_count = kill_count
    
    @property
    def event_type(self) -> str:
        return "enemy_killed"


class TookDamage(DomainEvent):
    """Event when the agent takes damage."""
    
    def __init__(self, damage: float, health: float):
        self.damage = damage
        self.health = health
    
    @property
    def event_type(self) -> str:
        return "took_damage"


class AmmoLow(DomainEvent):
    """Event when ammo is low."""
    
    def __init__(self, ammo: int, threshold: int = 10):
        self.ammo = ammo
        self.threshold = threshold
    
    @property
    def event_type(self) -> str:
        return "ammo_low"


class HealthLow(DomainEvent):
    """Event when health is low."""
    
    def __init__(self, health: float, threshold: float = 30.0):
        self.health = health
        self.threshold = threshold
    
    @property
    def event_type(self) -> str:
        return "health_low"


class WaypointReached(DomainEvent):
    """Event when a waypoint is reached."""
    
    def __init__(self, waypoint_id: str, position: Tuple[float, float]):
        self.waypoint_id = waypoint_id
        self.position = position
    
    @property
    def event_type(self) -> str:
        return "waypoint_reached"


class KeyItemPicked(DomainEvent):
    """Event when a key item is picked up."""
    
    def __init__(self, item_name: str):
        self.item_name = item_name
    
    @property
    def event_type(self) -> str:
        return "key_item_picked"


class ScenarioCompleted(DomainEvent):
    """Event when the scenario is completed."""
    
    def __init__(self, score: float):
        self.score = score
    
    @property
    def event_type(self) -> str:
        return "scenario_completed"


class EventBus(Protocol):
    """Event bus for domain events (Observer pattern)."""
    
    def subscribe(self, event_type: str, handler: Callable[[DomainEvent], None]) -> None:
        """Subscribe to an event type.
        
        Args:
            event_type: Type of event to subscribe to
            handler: Callback function to handle the event
        """
        ...
    
    def publish(self, event: DomainEvent) -> None:
        """Publish an event to all subscribers.
        
        Args:
            event: Domain event to publish
        """
        ...
    
    def unsubscribe(self, event_type: str, handler: Callable[[DomainEvent], None]) -> None:
        """Unsubscribe from an event type.
        
        Args:
            event_type: Type of event to unsubscribe from
            handler: Callback function to remove
        """
        ...


class Policy(Protocol):
    """Reactive policy for Mode-1 control (APPO-style)."""
    
    def act(self, latent: LatentGrid, deterministic: bool = False) -> Tuple[Action, Dict[str, Any]]:
        """Sample action from policy.
        
        Args:
            latent: Current latent state
            deterministic: Whether to use deterministic action selection
            
        Returns:
            Tuple of (action, info_dict)
        """
        ...
    
    def log_prob(self, latent: LatentGrid, action: Action) -> Tensor:
        """Get log probability of action under policy.
        
        Args:
            latent: Current latent state
            action: Action taken
            
        Returns:
            Log probability tensor
        """
        ...
    
    def value(self, latent: LatentGrid) -> Value:
        """Get value estimate for latent state.
        
        Args:
            latent: Current latent state
            
        Returns:
            Value estimate
        """
        ...
    
    def entropy(self, latent: LatentGrid) -> float:
        """Get policy entropy for latent state.
        
        Args:
            latent: Current latent state
            
        Returns:
            Policy entropy
        """
        ...


class CoreRNN(Protocol):
    """RNN core for temporal processing in Mode-1."""
    
    def forward(self, latent: LatentGrid, hidden_state: Optional[Tensor] = None) -> Tuple[LatentGrid, Tensor]:
        """Process latent through RNN core.
        
        Args:
            latent: Current latent state
            hidden_state: Previous hidden state (optional)
            
        Returns:
            Tuple of (processed_latent, new_hidden_state)
        """
        ...
    
    def reset_hidden(self, batch_size: int) -> Tensor:
        """Reset hidden state for new episode.
        
        Args:
            batch_size: Batch size for hidden state
            
        Returns:
            Initial hidden state
        """
        ...
    
    @property
    def hidden_size(self) -> int:
        """Get hidden state size."""
        ...


class Goal(ABC):
    """Abstract goal interface."""
    
    @abstractmethod
    def is_applicable(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is applicable in the current state.
        
        Args:
            state: Current agent state
            
        Returns:
            True if goal is applicable
        """
        pass
    
    @abstractmethod
    def progress(self, state: Dict[str, Any]) -> float:
        """Get progress towards this goal [0, 1].
        
        Args:
            state: Current agent state
            
        Returns:
            Progress value between 0 and 1
        """
        pass
    
    @abstractmethod
    def is_complete(self, state: Dict[str, Any]) -> bool:
        """Check if this goal is complete.
        
        Args:
            state: Current agent state
            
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


class GoalManager(Protocol):
    """Goal manager for hierarchical goal management."""
    
    def get_current_goal(self) -> Optional[Goal]:
        """Get the current active goal.
        
        Returns:
            Current goal or None if no active goals
        """
        ...
    
    def advance_goal(self, event: DomainEvent) -> None:
        """Advance goals based on domain events.
        
        Args:
            event: Domain event that may trigger goal advancement
        """
        ...
    
    def is_scenario_complete(self) -> bool:
        """Check if the entire scenario is complete.
        
        Returns:
            True if scenario is complete
        """
        ...


class CandidateMixer(Protocol):
    """Strategy for mixing different types of planning candidates."""
    
    def sample(
        self, 
        latent: LatentGrid, 
        horizon: int, 
        num_candidates: int,
        skills_topk: int = 3,
        enemy_prob: float = 0.0,
        ammo: int = 50
    ) -> List[ActionSequence]:
        """Sample mixed candidates for planning.
        
        Args:
            latent: Current latent state
            horizon: Planning horizon
            num_candidates: Number of candidates to generate
            skills_topk: Top-k skills to consider
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            List of action sequences
        """
        ...


class MacroAction(ABC):
    """Abstract macro-action (Command pattern)."""
    
    @abstractmethod
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro-action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of primitive actions
        """
        pass
    
    @abstractmethod
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro-action can be executed.
        
        Args:
            state: Current agent state
            
        Returns:
            True if macro-action can be executed
        """
        pass


class Option(ABC):
    """Option interface for hierarchical skills."""
    
    @abstractmethod
    def initiation_set(self, latent: LatentGrid) -> bool:
        """Check if option can be initiated in this state.
        
        Args:
            latent: Current latent state
            
        Returns:
            True if option can be initiated
        """
        pass
    
    @abstractmethod
    def policy(self, latent: LatentGrid) -> ActionSequence:
        """Get action sequence for this option.
        
        Args:
            latent: Current latent state
            
        Returns:
            Sequence of actions
        """
        pass
    
    @abstractmethod
    def termination(self, latent: LatentGrid) -> bool:
        """Check if option should terminate.
        
        Args:
            latent: Current latent state
            
        Returns:
            True if option should terminate
        """
        pass


class AgentStateMachine(Protocol):
    """Finite state machine for agent behavior."""
    
    def get_current_state(self) -> AgentState:
        """Get current agent state.
        
        Returns:
            Current agent state
        """
        ...
    
    def transition(self, event: DomainEvent) -> None:
        """Transition based on domain event.
        
        Args:
            event: Domain event that may trigger transition
        """
        ...
    
    def act(self, observation: Observation) -> Action:
        """Act based on current state.
        
        Args:
            observation: Current observation
            
        Returns:
            Action to take
        """
        ...


class Encoder(Protocol):
    """Encodes observations into latent grid representations."""

    def encode(self, observation: Observation) -> LatentGrid:
        """Encode observation to latent grid.
        
        Args:
            observation: Raw observation from environment
            
        Returns:
            Latent grid representation of shape (C, H, W)
        """
        ...

    @property
    def output_shape(self) -> Tuple[int, int, int]:
        """Get the output latent grid shape (C, H, W)."""
        ...


class WorldModel(Protocol):
    """Predicts future latent states given current state and actions."""

    def predict(
        self, 
        latent: LatentGrid, 
        action: Action, 
        steps: int = 1
    ) -> LatentGrid:
        """Predict future latent state.
        
        Args:
            latent: Current latent state (C, H, W)
            action: Action to apply
            steps: Number of prediction steps
            
        Returns:
            Predicted future latent state (C, H, W)
        """
        ...

    def rollout(
        self, 
        latent: LatentGrid, 
        actions: ActionSequence
    ) -> List[LatentGrid]:
        """Rollout sequence of actions.
        
        Args:
            latent: Initial latent state
            actions: Sequence of actions to apply
            
        Returns:
            List of predicted latent states
        """
        ...


class IntrinsicCost(ABC):
    """Immutable intrinsic cost function."""

    @abstractmethod
    def compute(self, observation: Observation) -> IntrinsicCost:
        """Compute intrinsic cost from observation.
        
        Args:
            observation: Environment observation
            
        Returns:
            Intrinsic cost value
        """
        pass

    @abstractmethod
    def compute_from_latent(self, latent: LatentGrid) -> IntrinsicCost:
        """Compute intrinsic cost from latent representation.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Intrinsic cost value
        """
        pass

    @property
    @abstractmethod
    def is_immutable(self) -> bool:
        """Whether this cost function is immutable (no learnable parameters)."""
        pass


class Critic(Protocol):
    """Value function and immediate intrinsic cost prediction."""

    def value(self, latent: LatentGrid) -> Value:
        """Predict discounted value from latent state.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Predicted discounted value
        """
        ...

    def immediate_ic(self, latent: LatentGrid) -> IntrinsicCost:
        """Predict immediate intrinsic cost from latent state.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Predicted immediate intrinsic cost
        """
        ...

    def forward(self, latent: LatentGrid) -> Tuple[Value, IntrinsicCost]:
        """Predict both value and immediate intrinsic cost.
        
        Args:
            latent: Latent grid representation
            
        Returns:
            Tuple of (value, immediate_intrinsic_cost)
        """
        ...


class Memory(Protocol):
    """Episodic memory for storing and retrieving experience."""

    def add_episode(
        self, 
        latents: List[LatentGrid], 
        actions: ActionSequence
    ) -> None:
        """Store an episode in memory.
        
        Args:
            latents: Sequence of latent states
            actions: Sequence of actions taken
        """
        ...

    def retrieve(
        self, 
        latent: LatentGrid, 
        horizon: int, 
        top_k: int = 5
    ) -> List[ActionSequence]:
        """Retrieve similar episodes for planning.
        
        Args:
            latent: Current latent state
            horizon: Planning horizon
            top_k: Number of sequences to retrieve
            
        Returns:
            List of action sequences from similar episodes
        """
        ...

    def clear(self) -> None:
        """Clear all stored episodes."""
        ...


class Planner(Protocol):
    """Plans actions using model rollouts and value estimation."""

    def propose(self, latent: LatentGrid) -> Action:
        """Propose next action given current latent state.
        
        Args:
            latent: Current latent state
            
        Returns:
            Proposed action
        """
        ...

    def plan(
        self, 
        latent: LatentGrid, 
        horizon: int,
        num_candidates: int = 100
    ) -> ActionSequence:
        """Plan action sequence.
        
        Args:
            latent: Current latent state
            horizon: Planning horizon
            num_candidates: Number of candidate sequences to evaluate
            
        Returns:
            Planned action sequence
        """
        ...


class Configurator(Protocol):
    """Adapts planning parameters over time."""

    def update_horizon(self, episode: int, performance: float) -> int:
        """Update planning horizon based on progress.
        
        Args:
            episode: Current episode number
            performance: Recent performance metric
            
        Returns:
            Updated planning horizon
        """
        ...

    def update_candidates(self, episode: int, performance: float) -> int:
        """Update number of planning candidates.
        
        Args:
            episode: Current episode number
            performance: Recent performance metric
            
        Returns:
            Updated number of candidates
        """
        ...


class Environment(Protocol):
    """Environment interface for agent interaction."""

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset environment and return initial observation."""
        ...

    def step(self, action: Action) -> Tuple[Observation, float, bool, bool, Dict]:
        """Take environment step and return (obs, reward, terminated, truncated, info)."""
        ...

    @property
    def observation_space(self) -> object:
        """Get observation space."""
        ...

    @property
    def action_space(self) -> object:
        """Get action space."""
        ...


class ModalityAdapter(Protocol):
    """Adapts different modalities to common tensor format."""

    def adapt(self, raw_input: object) -> Tensor:
        """Adapt raw input to tensor format suitable for encoders.
        
        Args:
            raw_input: Raw input from environment or sensor
            
        Returns:
            Adapted tensor ready for encoder
        """
        ...

    @property
    def output_shape(self) -> Tuple[int, ...]:
        """Get output tensor shape."""
        ...


class LLMController(Protocol):
    """High-level LLM controller for structured guidance."""

    def propose_goals(self, task_hint: str, world_summary: Dict[str, Any]) -> GoalSpec:
        """Propose goals and subgoals based on task description and world state.
        
        Args:
            task_hint: High-level task description
            world_summary: Summary of current world state
            
        Returns:
            Goal specification with primary goal, subgoals, and horizon
        """
        ...

    def suggest_plan(self, goals: GoalSpec, skills: Sequence[Skill], constraints: Constraints) -> PlanSketch:
        """Suggest a high-level plan sketch for achieving goals.
        
        Args:
            goals: Goal specification from propose_goals
            skills: Available skills library
            constraints: Planning constraints
            
        Returns:
            Plan sketch with timesteps, skills, and action hints
        """
        ...

    def reweight_preferences(self, transcript: Sequence[Dict[str, Any]], metrics: Dict[str, Any]) -> PreferenceDelta:
        """Adjust preference weights based on episode transcripts and metrics.
        
        Args:
            transcript: Sequence of episode data with states, actions, outcomes
            metrics: Performance metrics and statistics
            
        Returns:
            Preference weight delta with rationale
        """
        ...

    def critique_episode(self, episode_summary: Dict[str, Any]) -> Critique:
        """Provide critique and suggestions for episode performance.
        
        Args:
            episode_summary: Summary of episode performance and outcomes
            
        Returns:
            Critique with failure modes and improvement suggestions
        """
        ...
