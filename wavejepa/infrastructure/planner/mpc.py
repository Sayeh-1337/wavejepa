"""Model Predictive Control planner implementation."""

import logging
import time
import random
from typing import List, Optional, Union, Dict, Any

import torch
import numpy as np

from wavejepa.config.schemas import PlannerConfig
from wavejepa.domain.interfaces import WorldModel, Critic, Memory, Planner, CandidateMixer
from wavejepa.domain.types import Action, ActionSequence, LatentGrid, Value
from wavejepa.domain.planning import (
    PlanningResult, CandidateSequence, RandomShootingStrategy, CEMStrategy
)

# Import skills
try:
    from wavejepa.domain.skills import SkillLibrary, PlanSketch
    SKILLS_AVAILABLE = True
except ImportError:
    SkillLibrary = None
    PlanSketch = None
    SKILLS_AVAILABLE = False

# DOOM multi-binary action configuration
DOOM_BUTTONS = [
    "MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", 
    "TURN_LEFT", "TURN_RIGHT", "ATTACK", "USE"
]

DOOM_MUTEX_GROUPS = [
    [0, 1],  # MOVE_LEFT vs MOVE_RIGHT
    [2, 3],  # MOVE_FORWARD vs MOVE_BACKWARD
    [4, 5],  # TURN_LEFT vs TURN_RIGHT
    # ATTACK (6) and USE (7) can be combined with movements
]


class MultiActionSpaceAdapter:
    """Adapter for multi-binary action sampling with mutual exclusions."""
    
    def __init__(self, n_buttons: int = 7, mutex_groups: List[List[int]] = None, device: str = "cpu"):
        self.n_buttons = n_buttons
        # Filter mutex groups to only include valid button indices
        if mutex_groups is None:
            mutex_groups = DOOM_MUTEX_GROUPS
        self.mutex_groups = [
            [btn for btn in group if btn < n_buttons]
            for group in mutex_groups
            if any(btn < n_buttons for btn in group)
        ]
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


class CEMPlannerMixin:
    """CEM planner mixin with HDC-seeded refinement."""
    
    def cem_refit_discrete(
        self, 
        sequences: np.ndarray, 
        scores: np.ndarray, 
        elite_frac: float
    ) -> np.ndarray:
        """Refit CEM distribution for discrete actions."""
        n_seqs, horizon = sequences.shape
        n_elites = max(1, int(n_seqs * elite_frac))
        
        # Select elite sequences (highest scores)
        elite_idx = np.argsort(scores)[-n_elites:]
        elite_sequences = sequences[elite_idx]
        
        # Refit categorical distribution per timestep
        new_probs = np.zeros((horizon, self.action_space_size))
        
        for t in range(horizon):
            # Count actions at timestep t
            actions_t = elite_sequences[:, t]
            for action in actions_t:
                new_probs[t, action] += 1.0
            
            # Normalize to probabilities
            new_probs[t] /= n_elites
            
            # Add small epsilon for exploration
            new_probs[t] = (new_probs[t] + 0.01) / (1.0 + 0.01 * self.action_space_size)
        
        return new_probs
    
    def cem_sample_discrete(
        self, 
        probs: np.ndarray, 
        n_samples: int, 
        horizon: int
    ) -> np.ndarray:
        """Sample from CEM categorical distribution."""
        sequences = np.zeros((n_samples, horizon), dtype=int)
        
        for i in range(n_samples):
            for t in range(horizon):
                sequences[i, t] = np.random.choice(
                    self.action_space_size, p=probs[t]
                )
        
        return sequences
    
    def cem_refit_multi_binary(
        self,
        sequences: torch.Tensor,
        scores: torch.Tensor,
        elite_frac: float
    ) -> torch.Tensor:
        """Refit CEM distribution for multi-binary actions.
        
        Args:
            sequences: Multi-binary sequences of shape (B, H, n_buttons)
            scores: Sequence scores of shape (B,)
            elite_frac: Fraction of sequences to use as elites
            
        Returns:
            New Bernoulli probabilities of shape (H, n_buttons)
        """
        n_seqs, horizon, n_buttons = sequences.shape
        n_elites = max(1, int(n_seqs * elite_frac))
        
        # Select elite sequences (highest scores)
        elite_idx = torch.argsort(scores, descending=True)[:n_elites]
        elite_sequences = sequences[elite_idx]  # (n_elites, H, n_buttons)
        
        # Compute new Bernoulli probabilities per (timestep, button)
        new_probs = torch.zeros(horizon, n_buttons, device=sequences.device)
        
        for t in range(horizon):
            for btn in range(n_buttons):
                # Count how many elites pressed this button at this timestep
                button_presses = elite_sequences[:, t, btn].sum()
                new_probs[t, btn] = button_presses / n_elites
        
        # Add small epsilon for exploration
        epsilon = 0.01
        new_probs = (new_probs + epsilon) / (1.0 + epsilon)
        
        return new_probs
    
    def cem_sample_multi_binary(
        self,
        probs: torch.Tensor,
        n_samples: int,
        horizon: int,
        n_buttons: int,
        mutex_groups: List[List[int]] = None
    ) -> torch.Tensor:
        """Sample from CEM Bernoulli distribution with mutual exclusions.
        
        Args:
            probs: Bernoulli probabilities of shape (H, n_buttons)
            n_samples: Number of sequences to sample
            horizon: Sequence length
            n_buttons: Number of buttons
            mutex_groups: Groups of mutually exclusive buttons
            
        Returns:
            Multi-binary sequences of shape (n_samples, H, n_buttons)
        """
        device = probs.device
        
        # Sample from Bernoulli distributions
        sequences = torch.rand(n_samples, horizon, n_buttons, device=device) < probs.unsqueeze(0)
        sequences = sequences.float()
        
        # Apply mutual exclusions if provided
        if mutex_groups is not None:
            for group in mutex_groups:
                if len(group) > 1:
                    for b in range(n_samples):
                        for h in range(horizon):
                            group_buttons = sequences[b, h, group]
                            if group_buttons.sum() > 1:
                                # Pick one random button from the group
                                active_idx = torch.randint(0, len(group), (1,)).item()
                                for i, btn_idx in enumerate(group):
                                    sequences[b, h, btn_idx] = 1.0 if i == active_idx else 0.0
        
        return sequences
    
    def limit_bursts(
        self,
        sequences: torch.Tensor,
        button_idx: int,
        max_len: int = 3
    ) -> torch.Tensor:
        """Limit consecutive button presses to max_len frames.
        
        Args:
            sequences: Multi-binary sequences of shape (B, H, n_buttons)
            button_idx: Index of button to limit
            max_len: Maximum consecutive presses
            
        Returns:
            Modified sequences with limited bursts
        """
        modified = sequences.clone()
        batch_size, horizon, n_buttons = sequences.shape
        
        for b in range(batch_size):
            current_burst = 0
            for h in range(horizon):
                if sequences[b, h, button_idx] > 0.5:  # Button pressed
                    current_burst += 1
                    if current_burst > max_len:
                        modified[b, h, button_idx] = 0.0  # Turn off button
                else:
                    current_burst = 0  # Reset burst counter
        
        return modified


class MPCPlanner(Planner, CEMPlannerMixin):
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
        skill_library = None,
        skills_library = None,
        llm_controller = None,
        enemy_monitor = None,
        candidate_mixer: Optional[CandidateMixer] = None,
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
        self.skill_library = skill_library or skills_library
        self.llm_controller = llm_controller
        self.enemy_monitor = enemy_monitor
        self.candidate_mixer = candidate_mixer
        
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
        if config.cem_enabled or config.use_cem:
            self.cem_strategy = CEMStrategy(action_space_size, seed=seed)
        else:
            self.cem_strategy = None
        
        # CEM state for new implementation
        self.cem_state: Optional[Dict[str, Any]] = None
        
        # Plan hints from LLM
        self.plan_hints: Optional[Any] = None
        
        # CEM configuration
        self.use_cem = getattr(config, 'use_cem', False)
        self.cem_elite_frac = getattr(config, 'cem_elite_frac', 0.2)
        self.cem_iters = getattr(config, 'cem_iters', 2)
        
        logger.info(
            f"MPC planner initialized: horizon={config.horizon}, "
            f"candidates={config.num_candidates}, cem={config.cem_enabled or config.use_cem}, "
            f"cem_new={config.use_cem}, multi_binary={multi_binary}"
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
        
        # CEM refinement (new implementation)
        if self.config.use_cem and self.config.cem_iters > 0:
            evaluated_candidates = self._cem_refinement(
                latent, horizon, evaluated_candidates, num_candidates
            )
        
        # Optional CEM refinement (legacy)
        elif self.cem_strategy is not None and self.config.num_iterations > 1:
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
        
        # Use candidate mixer if available
        if self.candidate_mixer is not None:
            # Get context information for mixer
            enemy_prob = 0.0
            ammo = 50
            
            if self.enemy_monitor is not None:
                try:
                    enemy_prob = self.enemy_monitor.get_enemy_probability()
                except Exception as e:
                    logger.warning(f"Failed to get enemy probability: {e}")
            
            # Generate mixed candidates
            mixed_candidates = self.candidate_mixer.sample(
                latent=latent,
                horizon=horizon,
                num_candidates=num_candidates,
                skills_topk=3,
                enemy_prob=enemy_prob,
                ammo=ammo
            )
            candidates.extend(mixed_candidates)
            logger.debug(f"Generated {len(mixed_candidates)} mixed candidates")
        
        # Generate hint-based candidates if available (25-50% of total)
        hint_ratio = 0.3 if (self.plan_hints or self.llm_controller) else 0.0
        num_hint = int(num_candidates * hint_ratio)
        
        if num_hint > 0:
            hint_candidates = self._generate_hint_candidates(latent, horizon, num_hint)
            candidates.extend(hint_candidates)
            logger.debug(f"Generated {len(hint_candidates)} hint-based candidates")
        
        # Adjust remaining candidate counts
        remaining_candidates = num_candidates - len(candidates)
        
        if self.multi_binary:
            # Multi-binary action generation
            num_random = int(remaining_candidates * self.config.random_ratio)
            for _ in range(num_random):
                # Sample multi-binary sequence
                sequence = self.action_adapter.sample(1, horizon, self.device)[0]  # (horizon, n_buttons)
                
                # BURST LIMITER: Limit ATTACK button bursts to max 3 frames
                attack_button_idx = self.n_buttons - 1  # ATTACK is typically last
                sequence = self.limit_bursts(sequence.unsqueeze(0), attack_button_idx, max_len=3).squeeze(0)
                
                # Convert to list of numpy arrays for consistency
                sequence = [sequence[t].cpu().numpy() for t in range(horizon)]
                candidates.append(sequence)
            
            # HDC-seeded candidates
            num_hdc = int(remaining_candidates * self.config.hdc_ratio)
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
            num_random = int(remaining_candidates * self.config.random_ratio)
            if num_random > 0:
                random_candidates = self.random_strategy.generate_candidates(
                    latent, horizon, num_random
                )
                candidates.extend(random_candidates)
            
            # HDC-seeded candidates
            num_hdc = int(remaining_candidates * self.config.hdc_ratio)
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
    
    def _sample_actions(self, batch_size: int, horizon: int) -> torch.Tensor:
        """Sample action sequences for testing.
        
        Args:
            batch_size: Number of sequences to sample
            horizon: Length of each sequence
            
        Returns:
            Action tensor of shape (batch_size, horizon, n_buttons) for multi-binary
            or (batch_size, horizon) for discrete
        """
        if self.multi_binary:
            # Multi-binary action sampling
            actions = self.action_adapter.sample(batch_size, horizon, self.device)
            return actions  # Shape: (batch_size, horizon, n_buttons)
        else:
            # Discrete action sampling
            actions = torch.randint(
                0, self.action_space_size, 
                (batch_size, horizon), 
                dtype=torch.long, 
                device=self.device
            )
            return actions  # Shape: (batch_size, horizon)
    
    def _cem_refinement(
        self,
        latent: LatentGrid,
        horizon: int,
        initial_candidates: List[CandidateSequence],
        num_candidates: int
    ) -> List[CandidateSequence]:
        """CEM refinement with HDC-seeded candidates retained."""
        all_candidates = initial_candidates.copy()
        
        # Convert to numpy for CEM processing
        if not self.multi_binary:  # Only for discrete actions
            sequences = np.array([c.actions for c in initial_candidates])
            scores = np.array([c.value for c in initial_candidates])
            
            # Initialize uniform probabilities if first time
            if self.cem_state is None or self.cem_state.get('probs') is None:
                uniform_prob = 1.0 / self.action_space_size
                probs = np.full((horizon, self.action_space_size), uniform_prob)
            else:
                probs = np.array(self.cem_state['probs'])
            
            # HDC candidates to retain (keep them in first iteration)
            hdc_candidates = [c for c in initial_candidates if c.source == "hdc"]
            
            for iteration in range(self.config.cem_iters):
                # Refit distribution based on elites
                probs = self.cem_refit_discrete(sequences, scores, self.config.cem_elite_frac)
                
                # Sample new candidates from updated distribution
                n_new = num_candidates // 2
                new_sequences = self.cem_sample_discrete(probs, n_new, horizon)
                
                # Evaluate new candidates
                new_evaluated = []
                for seq in new_sequences:
                    value = self._evaluate_sequence(latent, seq.tolist())
                    new_evaluated.append(CandidateSequence(
                        actions=seq.tolist(),
                        value=value,
                        source="cem",
                        metadata={"iteration": iteration + 1}
                    ))
                
                # Combine with existing candidates
                all_candidates.extend(new_evaluated)
                
                # Update sequences and scores for next iteration
                all_sequences = np.array([c.actions for c in all_candidates])
                all_scores = np.array([c.value for c in all_candidates])
                
                # Keep best candidates for next iteration
                if iteration < self.config.cem_iters - 1:
                    n_keep = num_candidates
                    keep_idx = np.argsort(all_scores)[-n_keep:]
                    sequences = all_sequences[keep_idx]
                    scores = all_scores[keep_idx]
                    all_candidates = [all_candidates[i] for i in keep_idx]
                    
                    # Always retain HDC candidates in first iteration
                    if iteration == 0:
                        all_candidates.extend(hdc_candidates)
                        # Update arrays to include HDC
                        sequences = np.array([c.actions for c in all_candidates])
                        scores = np.array([c.value for c in all_candidates])
            
            # Store CEM state
            self.cem_state = {
                "probs": probs.tolist(),
                "means": None,
                "elites_idx": []
            }
            
            # Log CEM info
            if len(all_candidates) > 0:
                best_score = max(c.value for c in all_candidates)
                elite_size = max(1, int(len(initial_candidates) * self.config.cem_elite_frac))
                logger.info(
                    f"CEM refinement: iters={self.config.cem_iters}, "
                    f"elite_frac={self.config.cem_elite_frac}, elite_size={elite_size}, "
                    f"best_score={best_score:.3f}"
                )
        
        return all_candidates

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
                
                # AIM-AWARE FIRING PENALTY (multi-binary mode only)
                if self.enemy_monitor is not None and isinstance(action, (list, np.ndarray, torch.Tensor)):
                    # Get enemy detection from current latent
                    if isinstance(current_latent, torch.Tensor):
                        enemy_logit = self.enemy_monitor(current_latent.unsqueeze(0) if current_latent.dim() == 3 else current_latent)
                        enemy_prob = enemy_logit.squeeze().item()
                    else:
                        enemy_prob = 0.5  # Default if latent is not tensor
                    
                    # Check if ATTACK button is pressed (assuming it's the last button)
                    attack_button_idx = self.n_buttons - 1  # ATTACK is typically last
                    if len(action) > attack_button_idx and action[attack_button_idx] > 0.5:
                        # Apply aim penalty: penalty = attack_pressed * (1 - enemy) * alpha
                        alpha = 0.2  # Aim penalty weight
                        aim_penalty = alpha * (1.0 - enemy_prob)
                        total_value -= aim_penalty
                        
                        logger.debug(f"Step {i}: enemy_prob={enemy_prob:.3f}, aim_penalty={aim_penalty:.3f}")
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

    def set_plan_hints(self, sketch: Any) -> None:
        """Set plan hints from LLM for candidate seeding.
        
        Args:
            sketch: Plan sketch with timesteps, skills, and action hints
        """
        self.plan_hints = sketch
        logger.debug(f"Plan hints set: {len(sketch.steps)} steps, notes: {sketch.notes}")

    def _generate_hint_candidates(self, latent: LatentGrid, horizon: int, num_hint_candidates: int) -> List[ActionSequence]:
        """Generate candidates seeded from LLM plan hints.
        
        Args:
            latent: Current latent state
            horizon: Planning horizon
            num_hint_candidates: Number of hint-based candidates to generate
            
        Returns:
            List of action sequences based on plan hints
        """
        candidates = []
        
        # Try to get hints from LLM controller first
        if self.llm_controller and hasattr(self.llm_controller, 'get_plan_hint'):
            try:
                # Create a mock game state from latent (this is a simplified approach)
                # In a real implementation, you'd extract game state from latent
                game_state = {
                    "health": 100,  # Default values - in practice these would come from latent
                    "ammo": 50,
                    "enemies_visible": True,
                    "scenario": "default"
                }
                
                hint = self.llm_controller.get_plan_hint(game_state)
                if hint and "actions" in hint:
                    # Generate candidates based on LLM hint
                    for _ in range(num_hint_candidates):
                        sequence = []
                        for t in range(horizon):
                            if t < len(hint["actions"]):
                                action_name = hint["actions"][t]
                                # Convert action name to multi-binary or discrete action
                                if self.multi_binary:
                                    action = self._action_name_to_multi_binary(action_name)
                                else:
                                    action = self._action_name_to_discrete(action_name)
                                sequence.append(action)
                            else:
                                # Fill remaining timesteps with random actions
                                if self.multi_binary:
                                    action = [0] * self.n_buttons
                                    active_button = random.randint(0, self.n_buttons - 1)
                                    action[active_button] = 1
                                    sequence.append(np.array(action))
                                else:
                                    sequence.append(random.randint(0, self.action_space_size - 1))
                        candidates.append(sequence)
                    return candidates
            except Exception as e:
                logger.warning(f"Failed to get LLM hint: {e}")
        
        # Fall back to pre-set plan hints
        if not self.plan_hints or not self.plan_hints.steps:
            return []
        
        candidates = []
        
        for _ in range(num_hint_candidates):
            sequence = []
            
            for t in range(horizon):
                # Find which plan step covers this timestep
                covering_step = None
                for step in self.plan_hints.steps:
                    if step.t0 <= t < step.t0 + step.length:
                        covering_step = step
                        break
                
                if covering_step and covering_step.actions_hint:
                    # Use action hint with small random jitter
                    hint_action = random.choice(covering_step.actions_hint)
                    
                    # Add small random variation
                    if self.multi_binary:
                        # For multi-binary, use hint as base and add noise
                        action = [0] * self.n_buttons
                        if hint_action < len(action):
                            action[hint_action] = 1
                        # Small chance to activate another button
                        if random.random() < 0.2:
                            other_button = random.randint(0, self.n_buttons - 1)
                            action[other_button] = 1
                        sequence.append(np.array(action))
                    else:
                        # For discrete actions, use hint with small chance of variation
                        if random.random() < 0.8:  # 80% chance to use hint
                            action = min(hint_action, self.action_space_size - 1)
                        else:
                            action = random.randint(0, self.action_space_size - 1)
                        sequence.append(action)
                else:
                    # No hint for this timestep, use random action
                    if self.multi_binary:
                        action = [0] * self.n_buttons
                        # Activate 1-2 random buttons
                        n_active = random.randint(1, 2)
                        active_buttons = random.sample(range(self.n_buttons), n_active)
                        for btn in active_buttons:
                            action[btn] = 1
                        sequence.append(np.array(action))
                    else:
                        sequence.append(random.randint(0, self.action_space_size - 1))
            
            candidates.append(sequence)
        
        return candidates
    
    def _action_name_to_multi_binary(self, action_name: str) -> np.ndarray:
        """Convert action name to multi-binary action array."""
        # Default action mapping (can be customized based on button configuration)
        action_mapping = {
            "MOVE_LEFT": 0,
            "MOVE_RIGHT": 1,
            "MOVE_FORWARD": 2,
            "MOVE_BACKWARD": 3,
            "TURN_LEFT": 4,
            "TURN_RIGHT": 5,
            "ATTACK": 6,
            "USE": 7
        }
        
        action = np.zeros(self.n_buttons)
        if action_name in action_mapping:
            button_idx = action_mapping[action_name]
            if button_idx < self.n_buttons:
                action[button_idx] = 1
        return action
    
    def _action_name_to_discrete(self, action_name: str) -> int:
        """Convert action name to discrete action index."""
        # Default action mapping
        action_mapping = {
            "MOVE_LEFT": 0,
            "MOVE_RIGHT": 1,
            "MOVE_FORWARD": 2,
            "MOVE_BACKWARD": 3,
            "TURN_LEFT": 4,
            "TURN_RIGHT": 5,
            "ATTACK": 6,
            "USE": 7
        }
        
        return action_mapping.get(action_name, 0) % self.action_space_size
