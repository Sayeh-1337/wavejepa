"""Model Predictive Control planner implementation."""

import logging
import time
import random
from typing import List, Optional, Union

import torch
import numpy as np

from wavejepa.config.schemas import PlannerConfig
from wavejepa.domain.interfaces import WorldModel, Critic, Memory, Planner
from wavejepa.domain.types import Action, ActionSequence, LatentGrid, Value
from wavejepa.domain.planning import (
    PlanningResult, CandidateSequence, RandomShootingStrategy, CEMStrategy
)

# DOOM multi-binary action configuration
DOOM_BUTTONS = [
    "MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", 
    "TURN_LEFT", "TURN_RIGHT", "ATTACK"
]

DOOM_MUTEX_GROUPS = [
    [0, 1],  # MOVE_LEFT vs MOVE_RIGHT
    [2, 3],  # MOVE_FORWARD vs MOVE_BACKWARD
    [4, 5],  # TURN_LEFT vs TURN_RIGHT
    # ATTACK (6) can be combined with any movement
]


class MultiActionSpaceAdapter:
    """Adapter for multi-binary action sampling with mutual exclusions."""
    
    def __init__(self, n_buttons: int = 7, mutex_groups: List[List[int]] = None, device: str = "cpu"):
        self.n_buttons = n_buttons
        self.mutex_groups = mutex_groups or DOOM_MUTEX_GROUPS
        self.device = device
        
    def sample(self, batch: int, horizon: int, device: str = None) -> torch.Tensor:
        """Sample multi-hot action sequences with mutual exclusions.
        
        Args:
            batch: Batch size
            horizon: Sequence length
            device: Target device
            
        Returns:
            Multi-hot action tensor of shape (batch, horizon, n_buttons)
        """
        if device is None:
            device = self.device
            
        # Initialize with random binary actions
        actions = torch.rand(batch, horizon, self.n_buttons, device=device) > 0.5
        actions = actions.float()
        
        # Apply mutual exclusions
        for group in self.mutex_groups:
            if len(group) > 1:
                # For each mutex group, ensure at most one button is pressed
                for b in range(batch):
                    for h in range(horizon):
                        group_buttons = actions[b, h, group]
                        if group_buttons.sum() > 1:
                            # Pick one random button from the group
                            active_idx = torch.randint(0, len(group), (1,)).item()
                            for i, btn_idx in enumerate(group):
                                actions[b, h, btn_idx] = 1.0 if i == active_idx else 0.0
        
        return actions.to(device)


logger = logging.getLogger(__name__)


class MPCPlanner(Planner):
    """Model Predictive Control planner with random shooting and optional CEM."""

    def __init__(
        self,
        world_model: WorldModel,
        critic: Critic,
        memory: Memory,
        config: PlannerConfig,
        action_space_size: int = 2,
        device: str = "cpu",
        seed: Optional[int] = None,
        multi_binary: bool = False,
        n_buttons: int = 7,
    ) -> None:
        """Initialize MPC planner."""
        self.world_model = world_model
        self.critic = critic
        self.memory = memory
        self.config = config
        self.action_space_size = action_space_size
        self.device = device
        self.multi_binary = multi_binary
        self.n_buttons = n_buttons
        
        # Set random seed
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        
        # Action space adapter for multi-binary mode
        if multi_binary:
            self.action_adapter = MultiActionSpaceAdapter(n_buttons, DOOM_MUTEX_GROUPS, device)
        else:
            self.action_adapter = None
        
        # Planning strategies
        self.random_strategy = RandomShootingStrategy(action_space_size, seed)
        if config.cem_enabled:
            self.cem_strategy = CEMStrategy(action_space_size, seed=seed)
        else:
            self.cem_strategy = None
        
        logger.info(
            f"MPC planner initialized: horizon={config.horizon}, "
            f"candidates={config.num_candidates}, cem={config.cem_enabled}, "
            f"multi_binary={multi_binary}"
        )

    def propose(self, latent: LatentGrid) -> Action:
        """Propose next action."""
        result = self.plan(latent, self.config.horizon, self.config.num_candidates)
        return result.best_action

    def plan(
        self,
        latent: LatentGrid,
        horizon: int,
        num_candidates: int = 100
    ) -> PlanningResult:
        """Plan action sequence using MPC."""
        start_time = time.time()
        
        # Generate candidate sequences
        candidates = self._generate_candidates(latent, horizon, num_candidates)
        
        # Evaluate candidates
        evaluated_candidates = []
        for sequence in candidates:
            value = self._evaluate_sequence(latent, sequence)
            evaluated_candidates.append(CandidateSequence(
                actions=sequence,
                value=value,
                source="random",
                metadata={}
            ))
        
        # Optional CEM refinement
        if self.cem_strategy is not None and self.config.num_iterations > 1:
            for iteration in range(1, self.config.num_iterations):
                # Update CEM distribution
                self.cem_strategy.update(evaluated_candidates, iteration)
                
                # Generate new candidates
                cem_candidates = self.cem_strategy.generate_candidates(
                    latent, horizon, num_candidates // 2
                )
                
                # Evaluate CEM candidates
                for sequence in cem_candidates:
                    value = self._evaluate_sequence(latent, sequence)
                    evaluated_candidates.append(CandidateSequence(
                        actions=sequence,
                        value=value,
                        source="cem",
                        metadata={"iteration": iteration}
                    ))
        
        # Select best candidate
        best_candidate = max(evaluated_candidates, key=lambda x: x.value)
        
        planning_time = time.time() - start_time
        
        result = PlanningResult(
            best_action=best_candidate.actions[0],
            best_sequence=best_candidate.actions,
            best_value=best_candidate.value,
            all_candidates=[(c.actions, c.value) for c in evaluated_candidates],
            planning_time=planning_time,
            metadata={
                "horizon": horizon,
                "num_candidates": len(evaluated_candidates),
                "best_source": best_candidate.source,
            }
        )
        
        logger.debug(
            f"Planning complete: best_value={best_candidate.value:.3f}, "
            f"time={planning_time:.3f}s"
        )
        
        return result

    def _generate_candidates(
        self,
        latent: LatentGrid,
        horizon: int,
        num_candidates: int
    ) -> List[ActionSequence]:
        """Generate candidate action sequences."""
        candidates = []
        
        if self.multi_binary:
            # Multi-binary action generation
            num_random = int(num_candidates * self.config.random_ratio)
            for _ in range(num_random):
                # Sample multi-binary sequence
                sequence = self.action_adapter.sample(1, horizon, self.device)[0]  # (horizon, n_buttons)
                # Convert to list of numpy arrays for consistency
                sequence = [sequence[t].cpu().numpy() for t in range(horizon)]
                candidates.append(sequence)
            
            # HDC-seeded candidates
            num_hdc = int(num_candidates * self.config.hdc_ratio)
            if num_hdc > 0 and self.memory.size() > 0:
                hdc_candidates = self.memory.retrieve(
                    latent, horizon, min(num_hdc, self.memory.size())
                )
                candidates.extend(hdc_candidates)
            
            # Fill remaining with random if needed
            while len(candidates) < num_candidates:
                sequence = self.action_adapter.sample(1, horizon, self.device)[0]
                sequence = [sequence[t].cpu().numpy() for t in range(horizon)]
                candidates.append(sequence)
        else:
            # Discrete action generation (original)
            num_random = int(num_candidates * self.config.random_ratio)
            random_candidates = self.random_strategy.generate_candidates(
                latent, horizon, num_random
            )
            candidates.extend(random_candidates)
            
            # HDC-seeded candidates
            num_hdc = int(num_candidates * self.config.hdc_ratio)
            if num_hdc > 0 and self.memory.size() > 0:
                hdc_candidates = self.memory.retrieve(
                    latent, horizon, min(num_hdc, self.memory.size())
                )
                candidates.extend(hdc_candidates)
            
            # Fill remaining with random if needed
            while len(candidates) < num_candidates:
                sequence = [
                    random.randint(0, self.action_space_size - 1)
                    for _ in range(horizon)
                ]
                candidates.append(sequence)
        
        return candidates[:num_candidates]

    def _evaluate_sequence(
        self,
        initial_latent: LatentGrid,
        action_sequence: ActionSequence
    ) -> Value:
        """Evaluate action sequence using world model and critic."""
        current_latent = initial_latent
        total_value = 0.0
        
        # Rollout in world model
        for i, action in enumerate(action_sequence):
            # Handle multi-binary vs discrete actions
            if self.multi_binary:
                # For multi-binary actions, check if world model supports them
                if hasattr(self.world_model, 'multi_binary') and self.world_model.multi_binary:
                    # World model supports multi-binary
                    next_latent = self.world_model.predict(
                        current_latent, action, steps=self.config.rollout_steps
                    )
                else:
                    # Convert multi-binary to discrete for compatibility
                    if isinstance(action, (list, np.ndarray, torch.Tensor)):
                        # Take first active button as discrete action
                        active_buttons = np.where(np.array(action) > 0.5)[0]
                        discrete_action = active_buttons[0] if len(active_buttons) > 0 else 0
                        next_latent = self.world_model.predict(
                            current_latent, discrete_action, steps=self.config.rollout_steps
                        )
                    else:
                        next_latent = self.world_model.predict(
                            current_latent, action, steps=self.config.rollout_steps
                        )
            else:
                # Discrete action (original)
                next_latent = self.world_model.predict(
                    current_latent, action, steps=self.config.rollout_steps
                )
            
            # Get immediate value (negative of intrinsic cost)
            _, immediate_ic = self.critic.forward(current_latent)
            immediate_value = -immediate_ic  # Convert cost to value
            
            # Discount and accumulate
            discount = self.config.terminal_value_weight ** i
            total_value += discount * immediate_value
            
            current_latent = next_latent
        
        # Add terminal value
        terminal_value, _ = self.critic.forward(current_latent)
        terminal_discount = self.config.terminal_value_weight ** len(action_sequence)
        total_value += terminal_discount * terminal_value
        
        return total_value
