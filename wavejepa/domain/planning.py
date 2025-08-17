"""Planning domain types and utilities."""

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional, Protocol, TypedDict
from abc import ABC, abstractmethod
import numpy as np

from wavejepa.domain.types import Action, ActionSequence, Value, LatentGrid


class CEMState(TypedDict):
    """State for Cross-Entropy Method planning."""
    
    probs: Optional[List[List[float]]]  # per-step categorical (discrete)
    means: Optional[np.ndarray]        # for continuous, if later
    elites_idx: List[int]              # indices of elite candidates


@dataclass
class PlanningResult:
    """Result of a planning operation."""
    
    best_action: Action
    best_sequence: ActionSequence
    best_value: Value
    all_candidates: List[Tuple[ActionSequence, Value]]
    planning_time: float
    metadata: Dict[str, Any]


@dataclass
class CandidateSequence:
    """A candidate action sequence with its evaluated value."""
    
    actions: ActionSequence
    value: Value
    source: str  # "random", "hdc", "cem", etc.
    metadata: Dict[str, Any]


class PlanningStrategy(ABC):
    """Abstract base class for planning strategies."""

    @abstractmethod
    def generate_candidates(
        self,
        initial_state: LatentGrid,
        horizon: int,
        num_candidates: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Generate candidate action sequences.
        
        Args:
            initial_state: Starting latent state
            horizon: Planning horizon
            num_candidates: Number of candidates to generate
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            List of candidate action sequences
        """
        pass

    @abstractmethod
    def update(
        self,
        candidates: List[CandidateSequence],
        iteration: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Update candidates based on evaluation results.
        
        Args:
            candidates: Previously evaluated candidates
            iteration: Current iteration number
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            Updated list of candidate action sequences
        """
        pass


class RandomShootingStrategy(PlanningStrategy):
    """Random shooting planning strategy."""

    def __init__(
        self,
        action_space_size: int,
        seed: Optional[int] = None
    ) -> None:
        """Initialize random shooting strategy.
        
        Args:
            action_space_size: Number of possible actions
            seed: Random seed for reproducibility
        """
        self.action_space_size = action_space_size
        self.seed = seed
        
        if seed is not None:
            import random
            random.seed(seed)

    def generate_candidates(
        self,
        initial_state: LatentGrid,
        horizon: int,
        num_candidates: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Generate random action sequences.
        
        Args:
            initial_state: Starting latent state (unused for random shooting)
            horizon: Planning horizon
            num_candidates: Number of candidates to generate
            **kwargs: Unused additional parameters
            
        Returns:
            List of random action sequences
        """
        import random
        
        candidates = []
        for _ in range(num_candidates):
            sequence = [
                random.randint(0, self.action_space_size - 1)
                for _ in range(horizon)
            ]
            candidates.append(sequence)
        
        return candidates

    def update(
        self,
        candidates: List[CandidateSequence],
        iteration: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Random shooting doesn't update candidates between iterations.
        
        Args:
            candidates: Previously evaluated candidates (unused)
            iteration: Current iteration (unused)
            **kwargs: Unused additional parameters
            
        Returns:
            Empty list (no updates for random shooting)
        """
        return []


class CEMStrategy(PlanningStrategy):
    """Cross-Entropy Method (CEM) planning strategy."""

    def __init__(
        self,
        action_space_size: int,
        elite_ratio: float = 0.1,
        noise_std: float = 0.1,
        seed: Optional[int] = None
    ) -> None:
        """Initialize CEM strategy.
        
        Args:
            action_space_size: Number of possible actions
            elite_ratio: Fraction of candidates to use as elites
            noise_std: Standard deviation for action noise
            seed: Random seed for reproducibility
        """
        self.action_space_size = action_space_size
        self.elite_ratio = elite_ratio
        self.noise_std = noise_std
        self.seed = seed
        
        # CEM parameters (mean and std for each action at each timestep)
        self.mean: Optional[List[List[float]]] = None
        self.std: Optional[List[List[float]]] = None
        
        if seed is not None:
            import random
            import numpy as np
            random.seed(seed)
            np.random.seed(seed)

    def generate_candidates(
        self,
        initial_state: LatentGrid,
        horizon: int,
        num_candidates: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Generate candidates using current CEM distribution.
        
        Args:
            initial_state: Starting latent state (unused)
            horizon: Planning horizon
            num_candidates: Number of candidates to generate
            **kwargs: Unused additional parameters
            
        Returns:
            List of action sequences sampled from CEM distribution
        """
        import numpy as np
        
        # Initialize uniform distribution if not set
        if self.mean is None or self.std is None:
            self._initialize_distribution(horizon)

        candidates = []
        for _ in range(num_candidates):
            sequence = []
            for t in range(horizon):
                # Sample action probabilities from Gaussian
                action_logits = np.random.normal(
                    self.mean[t], self.std[t]
                )
                # Convert to action via argmax (with noise for exploration)
                action = int(np.argmax(action_logits))
                action = max(0, min(action, self.action_space_size - 1))
                sequence.append(action)
            
            candidates.append(sequence)
        
        return candidates

    def update(
        self,
        candidates: List[CandidateSequence],
        iteration: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Update CEM distribution based on elite candidates.
        
        Args:
            candidates: Evaluated candidates with values
            iteration: Current iteration number
            **kwargs: Unused additional parameters
            
        Returns:
            Empty list (CEM updates internal distribution)
        """
        import numpy as np
        
        if not candidates:
            return []

        # Sort candidates by value (higher is better)
        sorted_candidates = sorted(
            candidates, key=lambda x: x.value, reverse=True
        )
        
        # Select elite candidates
        num_elites = max(1, int(len(sorted_candidates) * self.elite_ratio))
        elites = sorted_candidates[:num_elites]
        
        # Extract elite action sequences
        elite_sequences = [elite.actions for elite in elites]
        
        # Update distribution parameters
        horizon = len(elite_sequences[0])
        self._initialize_distribution(horizon)
        
        for t in range(horizon):
            # Get actions at timestep t from all elites
            elite_actions_t = [seq[t] for seq in elite_sequences]
            
            # Convert to one-hot and compute statistics
            action_counts = np.zeros(self.action_space_size)
            for action in elite_actions_t:
                action_counts[action] += 1
            
            # Update mean (action probabilities)
            self.mean[t] = action_counts / len(elite_actions_t)
            
            # Update std (reduce over iterations)
            decay_factor = 0.9 ** iteration
            self.std[t] = [
                max(0.01, self.noise_std * decay_factor)
                for _ in range(self.action_space_size)
            ]
        
        return []

    def _initialize_distribution(self, horizon: int) -> None:
        """Initialize uniform distribution over actions.
        
        Args:
            horizon: Planning horizon
        """
        if self.mean is None:
            # Initialize with uniform distribution
            uniform_prob = 1.0 / self.action_space_size
            self.mean = [
                [uniform_prob] * self.action_space_size
                for _ in range(horizon)
            ]
        
        if self.std is None:
            self.std = [
                [self.noise_std] * self.action_space_size
                for _ in range(horizon)
            ]

    def reset(self) -> None:
        """Reset CEM distribution to uniform."""
        self.mean = None
        self.std = None


class HybridPlanningStrategy(PlanningStrategy):
    """Hybrid strategy combining multiple planning approaches."""

    def __init__(
        self,
        strategies: List[Tuple[PlanningStrategy, float]],
        action_space_size: int
    ) -> None:
        """Initialize hybrid strategy.
        
        Args:
            strategies: List of (strategy, weight) tuples
            action_space_size: Number of possible actions
        """
        self.strategies = strategies
        self.action_space_size = action_space_size
        
        # Normalize weights
        total_weight = sum(weight for _, weight in strategies)
        self.strategies = [
            (strategy, weight / total_weight)
            for strategy, weight in strategies
        ]

    def generate_candidates(
        self,
        initial_state: LatentGrid,
        horizon: int,
        num_candidates: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Generate candidates using all strategies proportionally.
        
        Args:
            initial_state: Starting latent state
            horizon: Planning horizon
            num_candidates: Number of candidates to generate
            **kwargs: Additional parameters passed to strategies
            
        Returns:
            Combined list of action sequences from all strategies
        """
        all_candidates = []
        
        for strategy, weight in self.strategies:
            strategy_candidates = int(num_candidates * weight)
            if strategy_candidates > 0:
                candidates = strategy.generate_candidates(
                    initial_state, horizon, strategy_candidates, **kwargs
                )
                all_candidates.extend(candidates)
        
        # Fill remaining slots with random candidates if needed
        remaining = num_candidates - len(all_candidates)
        if remaining > 0:
            import random
            for _ in range(remaining):
                sequence = [
                    random.randint(0, self.action_space_size - 1)
                    for _ in range(horizon)
                ]
                all_candidates.append(sequence)
        
        return all_candidates[:num_candidates]

    def update(
        self,
        candidates: List[CandidateSequence],
        iteration: int,
        **kwargs
    ) -> List[ActionSequence]:
        """Update all strategies.
        
        Args:
            candidates: Evaluated candidates with values
            iteration: Current iteration number
            **kwargs: Additional parameters passed to strategies
            
        Returns:
            Combined updates from all strategies
        """
        all_updates = []
        
        for strategy, _ in self.strategies:
            updates = strategy.update(candidates, iteration, **kwargs)
            all_updates.extend(updates)
        
        return all_updates
