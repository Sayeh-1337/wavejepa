"""Candidate mixer for planning with mixed strategies."""

import logging
from typing import List, Optional, Dict, Any
import random

import torch
import numpy as np

from wavejepa.domain.interfaces import CandidateMixer, LatentGrid, ActionSequence
from wavejepa.domain.interfaces import MacroAction, Option

logger = logging.getLogger(__name__)


class RandomShootingStrategy:
    """Strategy for generating random shooting candidates."""
    
    def __init__(self, action_space_size: int, horizon: int):
        """Initialize random shooting strategy.
        
        Args:
            action_space_size: Size of the action space
            horizon: Planning horizon
        """
        self.action_space_size = action_space_size
        self.horizon = horizon
    
    def sample(self, num_candidates: int, device: str = "cpu") -> List[ActionSequence]:
        """Sample random shooting candidates.
        
        Args:
            num_candidates: Number of candidates to generate
            device: Target device
            
        Returns:
            List of action sequences
        """
        candidates = []
        for _ in range(num_candidates):
            # Generate random action sequence
            actions = torch.randint(0, self.action_space_size, (self.horizon,), device=device)
            candidates.append(actions.tolist())
        
        return candidates


class SkillBasedStrategy:
    """Strategy for generating skill-based candidates."""
    
    def __init__(self, skill_library: Optional[Any] = None):
        """Initialize skill-based strategy.
        
        Args:
            skill_library: Skill library to use for candidate generation
        """
        self.skill_library = skill_library
    
    def sample(
        self, 
        latent: LatentGrid, 
        num_candidates: int, 
        skills_topk: int = 3,
        horizon: int = 10
    ) -> List[ActionSequence]:
        """Sample skill-based candidates.
        
        Args:
            latent: Current latent state
            num_candidates: Number of candidates to generate
            skills_topk: Top-k skills to consider
            horizon: Planning horizon
            
        Returns:
            List of action sequences
        """
        candidates = []
        
        if self.skill_library is None:
            # Fallback to random if no skill library
            return RandomShootingStrategy(8, horizon).sample(num_candidates)
        
        # Get top-k skills
        try:
            top_skills = self.skill_library.get_top_skills(latent, k=skills_topk)
        except Exception as e:
            logger.warning(f"Failed to get top skills: {e}")
            return RandomShootingStrategy(8, horizon).sample(num_candidates)
        
        for _ in range(num_candidates):
            if top_skills:
                # Select random skill from top-k
                skill = random.choice(top_skills)
                try:
                    # Execute skill to get action sequence
                    actions = skill.policy(latent)
                    candidates.append(actions)
                except Exception as e:
                    logger.warning(f"Failed to execute skill: {e}")
                    # Fallback to random
                    actions = torch.randint(0, 8, (horizon,))
                    candidates.append(actions.tolist())
            else:
                # Fallback to random
                actions = torch.randint(0, 8, (horizon,))
                candidates.append(actions.tolist())
        
        return candidates


class HybridStrategy:
    """Strategy for generating hybrid candidates (skill prefix + random tail)."""
    
    def __init__(self, skill_library: Optional[Any] = None, skill_length: int = 5):
        """Initialize hybrid strategy.
        
        Args:
            skill_library: Skill library to use
            skill_length: Length of skill prefix
        """
        self.skill_library = skill_library
        self.skill_length = skill_length
    
    def sample(
        self, 
        latent: LatentGrid, 
        num_candidates: int, 
        skills_topk: int = 3,
        horizon: int = 10
    ) -> List[ActionSequence]:
        """Sample hybrid candidates.
        
        Args:
            latent: Current latent state
            num_candidates: Number of candidates to generate
            skills_topk: Top-k skills to consider
            horizon: Planning horizon
            
        Returns:
            List of action sequences
        """
        candidates = []
        
        if self.skill_library is None:
            # Fallback to random if no skill library
            return RandomShootingStrategy(8, horizon).sample(num_candidates)
        
        # Get top-k skills
        try:
            top_skills = self.skill_library.get_top_skills(latent, k=skills_topk)
        except Exception as e:
            logger.warning(f"Failed to get top skills: {e}")
            return RandomShootingStrategy(8, horizon).sample(num_candidates)
        
        for _ in range(num_candidates):
            if top_skills:
                # Select random skill from top-k
                skill = random.choice(top_skills)
                try:
                    # Get skill prefix
                    skill_actions = skill.policy(latent)
                    skill_seq = skill_actions[:self.skill_length]
                    
                    # Generate random tail
                    tail_length = horizon - len(skill_seq)
                    if tail_length > 0:
                        tail_actions = torch.randint(0, 8, (tail_length,))
                        actions = torch.cat([skill_seq, tail_actions])
                    else:
                        actions = skill_seq[:horizon]
                    
                    candidates.append(ActionSequence(actions))
                except Exception as e:
                    logger.warning(f"Failed to execute hybrid skill: {e}")
                    # Fallback to random
                    actions = torch.randint(0, 8, (horizon,))
                    candidates.append(actions.tolist())
            else:
                # Fallback to random
                actions = torch.randint(0, 8, (horizon,))
                candidates.append(actions.tolist())
        
        return candidates


class MacroActionStrategy:
    """Strategy for generating macro-action candidates."""
    
    def __init__(self, macro_actions: List[MacroAction]):
        """Initialize macro-action strategy.
        
        Args:
            macro_actions: List of available macro actions
        """
        self.macro_actions = macro_actions
    
    def sample(
        self, 
        state: Dict[str, Any], 
        num_candidates: int,
        horizon: int = 10
    ) -> List[ActionSequence]:
        """Sample macro-action candidates.
        
        Args:
            state: Current agent state
            num_candidates: Number of candidates to generate
            horizon: Planning horizon
            
        Returns:
            List of action sequences
        """
        candidates = []
        
        for _ in range(num_candidates):
            # Select random macro action
            if self.macro_actions:
                macro_action = random.choice(self.macro_actions)
                if macro_action.can_execute(state):
                    try:
                        actions = macro_action.execute(state)
                        candidates.append(actions)
                    except Exception as e:
                        logger.warning(f"Failed to execute macro action: {e}")
                        # Fallback to random
                        actions = torch.randint(0, 8, (horizon,))
                        candidates.append(actions.tolist())
                else:
                    # Fallback to random
                    actions = torch.randint(0, 8, (horizon,))
                    candidates.append(actions.tolist())
            else:
                # Fallback to random
                actions = torch.randint(0, 8, (horizon,))
                candidates.append(actions.tolist())
        
        return candidates


class MixedCandidateMixer(CandidateMixer):
    """Mixed candidate mixer with configurable composition ratios."""
    
    def __init__(
        self,
        action_space_size: int = 8,
        skill_library: Optional[Any] = None,
        macro_actions: Optional[List[MacroAction]] = None,
        random_ratio: float = 0.6,
        skill_ratio: float = 0.3,
        hybrid_ratio: float = 0.1,
        enemy_threshold: float = 0.5,
        ammo_threshold: int = 10
    ):
        """Initialize mixed candidate mixer.
        
        Args:
            action_space_size: Size of the action space
            skill_library: Skill library for skill-based generation
            macro_actions: List of macro actions
            random_ratio: Ratio of random shooting candidates
            skill_ratio: Ratio of skill-based candidates
            hybrid_ratio: Ratio of hybrid candidates
            enemy_threshold: Threshold for enemy presence detection
            ammo_threshold: Threshold for low ammo detection
        """
        self.action_space_size = action_space_size
        self.skill_library = skill_library
        self.macro_actions = macro_actions or []
        self.random_ratio = random_ratio
        self.skill_ratio = skill_ratio
        self.hybrid_ratio = hybrid_ratio
        self.enemy_threshold = enemy_threshold
        self.ammo_threshold = ammo_threshold
        
        # Initialize strategies
        self.random_strategy = RandomShootingStrategy(action_space_size, 10)
        self.skill_strategy = SkillBasedStrategy(skill_library)
        self.hybrid_strategy = HybridStrategy(skill_library)
        self.macro_strategy = MacroActionStrategy(macro_actions)
        
        # Validate ratios
        total_ratio = random_ratio + skill_ratio + hybrid_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            logger.warning(f"Candidate ratios don't sum to 1.0: {total_ratio}")
        
        logger.info(f"MixedCandidateMixer initialized with ratios: "
                   f"random={random_ratio}, skill={skill_ratio}, hybrid={hybrid_ratio}")
    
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
        candidates = []
        
        # Adjust ratios based on context
        random_ratio, skill_ratio, hybrid_ratio = self._adjust_ratios(
            enemy_prob, ammo
        )
        
        # Calculate candidate counts
        num_random = int(num_candidates * random_ratio)
        num_skill = int(num_candidates * skill_ratio)
        num_hybrid = num_candidates - num_random - num_skill  # Remainder
        
        # Generate random candidates
        if num_random > 0:
            random_candidates = self.random_strategy.sample(num_random)
            candidates.extend(random_candidates)
        
        # Generate skill-based candidates
        if num_skill > 0:
            skill_candidates = self.skill_strategy.sample(
                latent, num_skill, skills_topk, horizon
            )
            candidates.extend(skill_candidates)
        
        # Generate hybrid candidates
        if num_hybrid > 0:
            hybrid_candidates = self.hybrid_strategy.sample(
                latent, num_hybrid, skills_topk, horizon
            )
            candidates.extend(hybrid_candidates)
        
        # Log composition
        logger.debug(f"Candidate composition: random={num_random}, "
                    f"skill={num_skill}, hybrid={num_hybrid}")
        
        return candidates
    
    def _adjust_ratios(
        self, 
        enemy_prob: float, 
        ammo: int
    ) -> tuple[float, float, float]:
        """Adjust candidate ratios based on context.
        
        Args:
            enemy_prob: Probability of enemy presence
            ammo: Current ammo count
            
        Returns:
            Adjusted ratios (random, skill, hybrid)
        """
        random_ratio = self.random_ratio
        skill_ratio = self.skill_ratio
        hybrid_ratio = self.hybrid_ratio
        
        # If enemy present and ammo sufficient, bias towards skill-based
        if enemy_prob > self.enemy_threshold and ammo > self.ammo_threshold:
            # Increase skill ratio, decrease random
            skill_ratio = min(0.8, skill_ratio * 1.5)
            random_ratio = max(0.2, random_ratio * 0.7)
            hybrid_ratio = 1.0 - random_ratio - skill_ratio
        
        # If low ammo, bias towards random (conservative)
        elif ammo <= self.ammo_threshold:
            random_ratio = min(0.8, random_ratio * 1.3)
            skill_ratio = max(0.1, skill_ratio * 0.8)
            hybrid_ratio = 1.0 - random_ratio - skill_ratio
        
        return random_ratio, skill_ratio, hybrid_ratio
    
    def get_composition_stats(self) -> Dict[str, Any]:
        """Get composition statistics.
        
        Returns:
            Dictionary with composition information
        """
        return {
            "random_ratio": self.random_ratio,
            "skill_ratio": self.skill_ratio,
            "hybrid_ratio": self.hybrid_ratio,
            "enemy_threshold": self.enemy_threshold,
            "ammo_threshold": self.ammo_threshold,
            "has_skill_library": self.skill_library is not None,
            "num_macro_actions": len(self.macro_actions)
        }
