"""Skill library for macro-actions in ViZDoom scenarios."""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class Skill:
    """A macro-action skill."""
    name: str
    actions: List[np.ndarray]  # List of multi-binary actions
    frequency: int = 1
    success_rate: float = 0.5
    length: int = 0
    
    def __post_init__(self):
        if self.length == 0:
            self.length = len(self.actions)


@dataclass
class PlanSketch:
    """Plan sketch from LLM with timesteps and action hints."""
    steps: List[Dict[str, Any]]
    notes: str = ""
    confidence: float = 0.5


class SkillLibrary:
    """Library of macro-action skills for ViZDoom scenarios."""
    
    def __init__(
        self,
        max_skills: int = 30,
        skill_length: int = 8,
        n_buttons: int = 7
    ):
        """Initialize skill library.
        
        Args:
            max_skills: Maximum number of skills to store
            skill_length: Length of skill sequences
            n_buttons: Number of buttons for multi-binary actions
        """
        self.max_skills = max_skills
        self.skill_length = skill_length
        self.n_buttons = n_buttons
        self.skills: List[Skill] = []
        
        # Pre-defined skills for Deadly Corridor
        self._init_deadly_corridor_skills()
        
        logger.info(f"SkillLibrary initialized with {len(self.skills)} skills")
    
    def _init_deadly_corridor_skills(self):
        """Initialize pre-defined skills for Deadly Corridor scenario."""
        # Strafe-burst skill: MOVE_LEFT + short ATTACK bursts, then MOVE_RIGHT
        strafe_burst_actions = []
        for i in range(12):
            action = np.zeros(self.n_buttons)
            if i < 6:
                action[0] = 1  # MOVE_LEFT
                if i % 3 == 0:  # Attack every 3rd frame
                    action[6] = 1  # ATTACK
            else:
                action[1] = 1  # MOVE_RIGHT
            strafe_burst_actions.append(action)
        
        self.skills.append(Skill(
            name="strafe-burst",
            actions=strafe_burst_actions,
            frequency=1,
            success_rate=0.7
        ))
        
        # Peek-right skill: small TURN_RIGHT + short burst + neutral
        peek_right_actions = []
        for i in range(8):
            action = np.zeros(self.n_buttons)
            if i < 2:
                action[5] = 1  # TURN_RIGHT
            elif i < 4:
                action[6] = 1  # ATTACK
            # Otherwise neutral (no buttons pressed)
            peek_right_actions.append(action)
        
        self.skills.append(Skill(
            name="peek-right",
            actions=peek_right_actions,
            frequency=1,
            success_rate=0.6
        ))
        
        # Cover-fire skill: ATTACK while moving laterally
        cover_fire_actions = []
        for i in range(10):
            action = np.zeros(self.n_buttons)
            if i % 2 == 0:
                action[0] = 1  # MOVE_LEFT
            else:
                action[1] = 1  # MOVE_RIGHT
            action[6] = 1  # ATTACK
            cover_fire_actions.append(action)
        
        self.skills.append(Skill(
            name="cover-fire",
            actions=cover_fire_actions,
            frequency=1,
            success_rate=0.5
        ))
    
    def add_skill_from_episode(
        self,
        episode_actions: List[np.ndarray],
        episode_reward: float,
        min_length: int = 4,
        max_length: int = 12
    ):
        """Extract skills from episode actions.
        
        Args:
            episode_actions: List of actions from episode
            episode_reward: Total episode reward
            min_length: Minimum skill length
            max_length: Maximum skill length
        """
        if len(episode_actions) < min_length:
            return
        
        # Extract overlapping subsequences
        for start in range(0, len(episode_actions) - min_length + 1):
            for length in range(min_length, min(max_length + 1, len(episode_actions) - start + 1)):
                skill_actions = episode_actions[start:start + length]
                
                # Create skill name
                skill_name = f"episode_skill_{len(self.skills)}"
                
                # Check if similar skill exists
                existing_skill = self._find_similar_skill(skill_actions)
                if existing_skill:
                    existing_skill.frequency += 1
                    # Update success rate based on episode reward
                    if episode_reward > 0:
                        existing_skill.success_rate = (
                            existing_skill.success_rate * (existing_skill.frequency - 1) + 1.0
                        ) / existing_skill.frequency
                else:
                    # Add new skill if we have space
                    if len(self.skills) < self.max_skills:
                        success_rate = 1.0 if episode_reward > 0 else 0.0
                        new_skill = Skill(
                            name=skill_name,
                            actions=skill_actions,
                            frequency=1,
                            success_rate=success_rate
                        )
                        self.skills.append(new_skill)
    
    def _find_similar_skill(self, actions: List[np.ndarray], threshold: float = 0.8) -> Optional[Skill]:
        """Find skill with similar action sequence."""
        for skill in self.skills:
            if len(skill.actions) == len(actions):
                # Compute similarity
                similarity = 0.0
                for skill_action, episode_action in zip(skill.actions, actions):
                    similarity += np.mean(skill_action == episode_action)
                similarity /= len(actions)
                
                if similarity >= threshold:
                    return skill
        return None
    
    def sample_skill(self, p_use_skill: float = 0.3) -> Optional[List[np.ndarray]]:
        """Sample a skill with given probability.
        
        Args:
            p_use_skill: Probability of using a skill
            
        Returns:
            Skill actions or None
        """
        if not self.skills or np.random.random() > p_use_skill:
            return None
        
        # Weight by frequency and success rate
        weights = [skill.frequency * skill.success_rate for skill in self.skills]
        total_weight = sum(weights)
        
        if total_weight == 0:
            return None
        
        # Sample skill
        r = np.random.random() * total_weight
        cumsum = 0
        for i, weight in enumerate(weights):
            cumsum += weight
            if r <= cumsum:
                return self.skills[i].actions.copy()
        
        return None
    
    def get_top_skills(self, top_k: int = 10) -> List[Skill]:
        """Get top skills by frequency * success_rate."""
        sorted_skills = sorted(
            self.skills,
            key=lambda s: s.frequency * s.success_rate,
            reverse=True
        )
        return sorted_skills[:top_k]
    
    def cleanup(self, min_frequency: int = 2):
        """Remove skills with low frequency."""
        self.skills = [s for s in self.skills if s.frequency >= min_frequency]
        logger.info(f"SkillLibrary cleaned up: {len(self.skills)} skills remaining")
