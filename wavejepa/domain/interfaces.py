"""Core interfaces and protocols for the WaveJEPA domain."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple, Protocol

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
