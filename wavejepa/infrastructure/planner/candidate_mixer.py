"""Candidate mixer for planning with different action sources."""

import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import random

from wavejepa.domain.types import ActionSequence, LatentGrid
from wavejepa.domain.interfaces import CandidateMixer


class CandidateMixerImpl:
    """Implementation of candidate mixer for planning."""
    
    def __init__(
        self,
        random_ratio: float = 0.6,
        option_ratio: float = 0.3,
        hybrid_ratio: float = 0.1,
        engage_bias: float = 0.8,
        navigation_bias: float = 0.2
    ):
        self.random_ratio = random_ratio
        self.option_ratio = option_ratio
        self.hybrid_ratio = hybrid_ratio
        self.engage_bias = engage_bias
        self.navigation_bias = navigation_bias
        
        # Validate ratios sum to 1.0
        total_ratio = random_ratio + option_ratio + hybrid_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    def sample(
        self,
        latent: LatentGrid,
        horizon: int,
        num_candidates: int,
        skills_topk: int = 3,
        enemy_prob: float = 0.0,
        ammo: int = 50,
        action_space_size: int = 7,
        macro_actions: Optional[List[ActionSequence]] = None,
        policy_priors: Optional[torch.Tensor] = None
    ) -> List[ActionSequence]:
        """Sample mixed candidates for planning.
        
        Args:
            latent: Current latent state
            horizon: Planning horizon
            num_candidates: Number of candidates to generate
            skills_topk: Top-k skills to consider
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            action_space_size: Size of action space
            macro_actions: Available macro actions
            policy_priors: Policy action probabilities
            
        Returns:
            List of action sequences
        """
        candidates = []
        
        # Calculate number of candidates for each type
        num_random = int(num_candidates * self.random_ratio)
        num_option = int(num_candidates * self.option_ratio)
        num_hybrid = num_candidates - num_random - num_option  # Ensure exact total
        
        # Sample random candidates
        random_candidates = self._sample_random_candidates(
            num_random, horizon, action_space_size, enemy_prob, ammo
        )
        candidates.extend(random_candidates)
        
        # Sample option candidates
        option_candidates = self._sample_option_candidates(
            num_option, horizon, macro_actions, enemy_prob, ammo
        )
        candidates.extend(option_candidates)
        
        # Sample hybrid candidates
        hybrid_candidates = self._sample_hybrid_candidates(
            num_hybrid, horizon, action_space_size, macro_actions, 
            policy_priors, enemy_prob, ammo
        )
        candidates.extend(hybrid_candidates)
        
        # Shuffle candidates to avoid bias
        random.shuffle(candidates)
        
        return candidates
    
    def _sample_random_candidates(
        self,
        num_candidates: int,
        horizon: int,
        action_space_size: int,
        enemy_prob: float,
        ammo: int
    ) -> List[ActionSequence]:
        """Sample random action candidates.
        
        Args:
            num_candidates: Number of candidates to generate
            horizon: Planning horizon
            action_space_size: Size of action space
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            List of random action sequences
        """
        candidates = []
        
        for _ in range(num_candidates):
            # Bias towards shooting actions if enemy present and ammo available
            if enemy_prob > 0.5 and ammo > 3:
                # Higher probability for shooting actions
                shooting_actions = [1, 2, 3]  # Assuming these are shooting actions
                weights = [0.1] * action_space_size
                for action in shooting_actions:
                    if action < action_space_size:
                        weights[action] = 0.3
                
                # Normalize weights
                total_weight = sum(weights)
                weights = [w / total_weight for w in weights]
                
                sequence = np.random.choice(action_space_size, size=horizon, p=weights)
            else:
                # Uniform random sampling
                sequence = np.random.randint(0, action_space_size, size=horizon)
            
            candidates.append(sequence.tolist())
        
        return candidates
    
    def _sample_option_candidates(
        self,
        num_candidates: int,
        horizon: int,
        macro_actions: Optional[List[ActionSequence]],
        enemy_prob: float,
        ammo: int
    ) -> List[ActionSequence]:
        """Sample candidates from macro actions/options.
        
        Args:
            num_candidates: Number of candidates to generate
            horizon: Planning horizon
            macro_actions: Available macro actions
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            List of option-based action sequences
        """
        candidates = []
        
        if macro_actions is None or len(macro_actions) == 0:
            # Fallback to random if no macro actions available
            return self._sample_random_candidates(num_candidates, horizon, 7, enemy_prob, ammo)
        
        # Filter macro actions based on context
        applicable_actions = []
        for action in macro_actions:
            if self._is_action_applicable(action, enemy_prob, ammo):
                applicable_actions.append(action)
        
        if len(applicable_actions) == 0:
            # Fallback to random if no applicable actions
            return self._sample_random_candidates(num_candidates, horizon, 7, enemy_prob, ammo)
        
        # Sample from applicable actions
        for _ in range(num_candidates):
            # Sample a macro action
            selected_action = random.choice(applicable_actions)
            
            # Extend or truncate to match horizon
            if len(selected_action) < horizon:
                # Extend with random actions
                extension = np.random.randint(0, 7, size=horizon - len(selected_action))
                sequence = list(selected_action) + extension.tolist()
            else:
                # Truncate to horizon
                sequence = list(selected_action[:horizon])
            
            candidates.append(sequence)
        
        return candidates
    
    def _sample_hybrid_candidates(
        self,
        num_candidates: int,
        horizon: int,
        action_space_size: int,
        macro_actions: Optional[List[ActionSequence]],
        policy_priors: Optional[torch.Tensor],
        enemy_prob: float,
        ammo: int
    ) -> List[ActionSequence]:
        """Sample hybrid candidates (option prefix + random tail).
        
        Args:
            num_candidates: Number of candidates to generate
            horizon: Planning horizon
            action_space_size: Size of action space
            macro_actions: Available macro actions
            policy_priors: Policy action probabilities
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            List of hybrid action sequences
        """
        candidates = []
        
        for _ in range(num_candidates):
            # Determine prefix length (1/3 to 2/3 of horizon)
            prefix_length = random.randint(horizon // 3, 2 * horizon // 3)
            suffix_length = horizon - prefix_length
            
            # Generate prefix (from options or policy priors)
            if macro_actions and len(macro_actions) > 0:
                # Use macro action prefix
                applicable_actions = [a for a in macro_actions if self._is_action_applicable(a, enemy_prob, ammo)]
                if applicable_actions:
                    selected_action = random.choice(applicable_actions)
                    prefix = list(selected_action[:prefix_length])
                    if len(prefix) < prefix_length:
                        # Extend with policy priors if available
                        if policy_priors is not None:
                            extension = self._sample_from_policy_priors(
                                policy_priors, prefix_length - len(prefix), enemy_prob, ammo
                            )
                            prefix.extend(extension)
                        else:
                            # Extend with random actions
                            extension = np.random.randint(0, action_space_size, size=prefix_length - len(prefix))
                            prefix.extend(extension.tolist())
                else:
                    # Use policy priors for prefix
                    if policy_priors is not None:
                        prefix = self._sample_from_policy_priors(policy_priors, prefix_length, enemy_prob, ammo)
                    else:
                        prefix = np.random.randint(0, action_space_size, size=prefix_length).tolist()
            else:
                # Use policy priors for prefix
                if policy_priors is not None:
                    prefix = self._sample_from_policy_priors(policy_priors, prefix_length, enemy_prob, ammo)
                else:
                    prefix = np.random.randint(0, action_space_size, size=prefix_length).tolist()
            
            # Generate suffix (random actions)
            suffix = np.random.randint(0, action_space_size, size=suffix_length).tolist()
            
            # Combine prefix and suffix
            sequence = prefix + suffix
            candidates.append(sequence)
        
        return candidates
    
    def _is_action_applicable(
        self,
        action: ActionSequence,
        enemy_prob: float,
        ammo: int
    ) -> bool:
        """Check if a macro action is applicable in current context.
        
        Args:
            action: Macro action sequence
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            True if action is applicable
        """
        # Simple heuristic: check if action contains shooting when no enemy or no ammo
        # In Doom, actions 2 and 3 are typically shooting actions
        shooting_actions = [2, 3]  # Main shooting actions
        
        has_shooting = any(a in shooting_actions for a in action)
        
        if has_shooting:
            # Only applicable if enemy present and ammo available
            return enemy_prob > 0.3 and ammo > 2
        else:
            # Navigation actions are always applicable
            return True
    
    def _sample_from_policy_priors(
        self,
        policy_priors: torch.Tensor,
        length: int,
        enemy_prob: float,
        ammo: int
    ) -> List[int]:
        """Sample actions from policy priors.
        
        Args:
            policy_priors: Policy action probabilities
            length: Number of actions to sample
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            List of sampled actions
        """
        # Convert to numpy if needed
        if isinstance(policy_priors, torch.Tensor):
            probs = policy_priors.detach().cpu().numpy()
        else:
            probs = policy_priors
        
        # Ensure probabilities sum to 1
        probs = probs / np.sum(probs)
        
        # Sample actions
        actions = np.random.choice(len(probs), size=length, p=probs)
        return actions.tolist()
    
    def get_mixing_stats(self) -> Dict[str, float]:
        """Get current mixing statistics.
        
        Returns:
            Dictionary of mixing ratios
        """
        return {
            "random_ratio": self.random_ratio,
            "option_ratio": self.option_ratio,
            "hybrid_ratio": self.hybrid_ratio,
            "engage_bias": self.engage_bias,
            "navigation_bias": self.navigation_bias
        }
    
    def update_ratios(
        self,
        random_ratio: Optional[float] = None,
        option_ratio: Optional[float] = None,
        hybrid_ratio: Optional[float] = None
    ) -> None:
        """Update mixing ratios.
        
        Args:
            random_ratio: New random ratio
            option_ratio: New option ratio
            hybrid_ratio: New hybrid ratio
        """
        if random_ratio is not None:
            self.random_ratio = random_ratio
        if option_ratio is not None:
            self.option_ratio = option_ratio
        if hybrid_ratio is not None:
            self.hybrid_ratio = hybrid_ratio
        
        # Validate ratios sum to 1.0
        total_ratio = self.random_ratio + self.option_ratio + self.hybrid_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")


class AdaptiveCandidateMixer(CandidateMixerImpl):
    """Adaptive candidate mixer that adjusts ratios based on performance."""
    
    def __init__(
        self,
        random_ratio: float = 0.6,
        option_ratio: float = 0.3,
        hybrid_ratio: float = 0.1,
        engage_bias: float = 0.8,
        navigation_bias: float = 0.2,
        adaptation_rate: float = 0.01,
        min_ratio: float = 0.1
    ):
        super().__init__(random_ratio, option_ratio, hybrid_ratio, engage_bias, navigation_bias)
        self.adaptation_rate = adaptation_rate
        self.min_ratio = min_ratio
        
        # Performance tracking
        self.performance_history = {
            "random": [],
            "option": [],
            "hybrid": []
        }
    
    def update_performance(
        self,
        candidate_type: str,
        performance: float
    ) -> None:
        """Update performance for a candidate type.
        
        Args:
            candidate_type: Type of candidate ("random", "option", "hybrid")
            performance: Performance metric
        """
        if candidate_type in self.performance_history:
            self.performance_history[candidate_type].append(performance)
            
            # Keep only recent history
            if len(self.performance_history[candidate_type]) > 100:
                self.performance_history[candidate_type] = self.performance_history[candidate_type][-100:]
    
    def adapt_ratios(self) -> None:
        """Adapt mixing ratios based on performance history."""
        if not all(len(history) > 0 for history in self.performance_history.values()):
            return  # Not enough data
        
        # Calculate average performance for each type
        avg_performance = {}
        for candidate_type, history in self.performance_history.items():
            avg_performance[candidate_type] = np.mean(history)
        
        # Calculate total performance
        total_performance = sum(avg_performance.values())
        if total_performance == 0:
            return  # Avoid division by zero
        
        # Calculate target ratios based on performance
        target_ratios = {}
        for candidate_type, performance in avg_performance.items():
            target_ratios[candidate_type] = performance / total_performance
        
        # Smoothly update ratios
        current_ratios = {
            "random": self.random_ratio,
            "option": self.option_ratio,
            "hybrid": self.hybrid_ratio
        }
        
        new_ratios = {}
        for candidate_type in ["random", "option", "hybrid"]:
            current = current_ratios[candidate_type]
            target = target_ratios[candidate_type]
            
            # Smooth update
            new_ratio = current + self.adaptation_rate * (target - current)
            
            # Ensure minimum ratio
            new_ratio = max(new_ratio, self.min_ratio)
            
            new_ratios[candidate_type] = new_ratio
        
        # Normalize to sum to 1.0
        total_new_ratio = sum(new_ratios.values())
        for candidate_type in new_ratios:
            new_ratios[candidate_type] /= total_new_ratio
        
        # Ensure minimum ratio constraint after normalization
        for candidate_type in new_ratios:
            if new_ratios[candidate_type] < self.min_ratio:
                # Redistribute the deficit among other ratios
                deficit = self.min_ratio - new_ratios[candidate_type]
                new_ratios[candidate_type] = self.min_ratio
                
                # Find other ratios that can be reduced
                other_ratios = [k for k in new_ratios.keys() if k != candidate_type]
                total_other = sum(new_ratios[k] for k in other_ratios)
                
                if total_other > deficit:
                    # Reduce other ratios proportionally
                    for other_type in other_ratios:
                        if new_ratios[other_type] > self.min_ratio:
                            reduction = deficit * (new_ratios[other_type] / total_other)
                            new_ratios[other_type] = max(self.min_ratio, new_ratios[other_type] - reduction)
        
        # Final normalization to ensure sum to 1.0
        total_final = sum(new_ratios.values())
        for candidate_type in new_ratios:
            new_ratios[candidate_type] /= total_final
        
        # Final check: ensure minimum ratio constraint is strictly enforced
        for candidate_type in new_ratios:
            if new_ratios[candidate_type] < self.min_ratio:
                new_ratios[candidate_type] = self.min_ratio
        
        # Final normalization again
        total_final = sum(new_ratios.values())
        for candidate_type in new_ratios:
            new_ratios[candidate_type] /= total_final
        
        # Update ratios
        self.random_ratio = new_ratios["random"]
        self.option_ratio = new_ratios["option"]
        self.hybrid_ratio = new_ratios["hybrid"]
    
    def get_adaptation_stats(self) -> Dict[str, Any]:
        """Get adaptation statistics.
        
        Returns:
            Dictionary of adaptation statistics
        """
        stats = self.get_mixing_stats()
        
        # Add performance statistics
        for candidate_type, history in self.performance_history.items():
            if len(history) > 0:
                stats[f"{candidate_type}_avg_performance"] = np.mean(history)
                stats[f"{candidate_type}_recent_performance"] = np.mean(history[-10:]) if len(history) >= 10 else np.mean(history)
            else:
                stats[f"{candidate_type}_avg_performance"] = 0.0
                stats[f"{candidate_type}_recent_performance"] = 0.0
        
        return stats
