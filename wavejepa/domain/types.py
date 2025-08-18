"""Type definitions for the WaveJEPA domain."""

from dataclasses import dataclass
from typing import Any, Dict, List, NewType, Optional, Protocol, Sequence, Tuple, Union

import torch
import numpy as np


# Core tensor types
Tensor = torch.Tensor
Array = np.ndarray

# Latent grid representation: (channels, height, width)
LatentGrid = NewType("LatentGrid", Tensor)

# Observation types
Observation = Union[Tensor, Array, Dict[str, Any]]
Action = Union[int, Tensor, Array]
ActionSequence = List[Action]

# HDC types
HyperVector = NewType("HyperVector", Tensor)
ActionToken = NewType("ActionToken", Tensor)

# Value types
Value = float
IntrinsicCost = float
Reward = float

# Batch dimensions
BatchSize = int
SequenceLength = int
Horizon = int

# Configuration types
class DeviceType(Protocol):
    """Protocol for torch device types."""
    
    def __str__(self) -> str: ...


# Episode data
class EpisodeData(Protocol):
    """Protocol for episode data storage."""
    
    observations: List[Observation]
    actions: List[Action]
    latents: List[LatentGrid]
    intrinsic_costs: List[IntrinsicCost]
    rewards: List[Reward]
    done: bool


# Planning types
CandidateSequence = Tuple[ActionSequence, Value]
PlanningState = Dict[str, Any]

# Memory types
MemoryKey = NewType("MemoryKey", Tensor)
MemoryBundle = NewType("MemoryBundle", Tensor)

# Grid dimensions
GridChannels = int
GridHeight = int
GridWidth = int
GridShape = Tuple[GridChannels, GridHeight, GridWidth]

# Time step types
TimeStep = int
DeltaTime = int

# Loss types
JEPALoss = float
CriticLoss = float
TotalLoss = float

# Model update types
class ModelWeights(Protocol):
    """Protocol for model weight dictionaries."""
    
    def state_dict(self) -> Dict[str, Tensor]: ...
    def load_state_dict(self, state_dict: Dict[str, Tensor]) -> None: ...


# LLM types (new for LLM integration)
@dataclass
class GoalSpec:
    """Specification of goals and subgoals for LLM guidance."""
    primary: str
    subgoals: List[str]
    horizon: int

@dataclass
class Constraints:
    """Planning constraints for LLM guidance."""
    max_damage: float
    max_ammo_use: float
    stall_thresh: float

@dataclass
class PlanStep:
    """Single step in an LLM-suggested plan sketch."""
    t0: int
    length: int
    skill: Optional[str]
    actions_hint: List[int]

@dataclass
class PlanSketch:
    """High-level plan sketch from LLM."""
    steps: List[PlanStep]
    notes: str

@dataclass
class PreferenceDelta:
    """Preference weight adjustment from LLM."""
    weight: float
    rationale: str

@dataclass
class Critique:
    """Episode critique from LLM."""
    failure_modes: List[str]
    suggestions: List[str]

@dataclass
class Skill:
    """Skill representation for LLM guidance."""
    name: str
    length: int
    # Optional fields for discovered skills in the skill library
    embedding: Optional[Array] = None
    actions: Optional[List[Action]] = None
    latents: Optional[List[LatentGrid]] = None


# Configuration protocols
class EnvConfig(Protocol):
    """Environment configuration protocol."""
    
    name: str
    max_episode_steps: int
    seed: int


class TrainingConfig(Protocol):
    """Training configuration protocol."""
    
    max_episodes: int
    batch_size: int
    learning_rate: float
    gamma: float
    tau: float  # EMA update rate
