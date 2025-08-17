"""Type definitions for the WaveJEPA domain."""

from typing import Any, Dict, List, NewType, Protocol, Tuple, Union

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
