"""Skills and macro actions for WaveJEPA."""

from typing import List, Dict, Any, Optional, Tuple
from collections import deque
import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)


class Skill:
    """Represents a learned macro action sequence."""
    
    def __init__(self, actions: List[np.ndarray], name: str = "", frequency: int = 0):
        """Initialize skill.
        
        Args:
            actions: Sequence of actions (multi-binary format)
            name: Optional name for the skill
            frequency: Initial usage frequency
        """
        self.actions = [np.array(action) for action in actions]
        self.action_sequence = np.array(actions)  # For test compatibility
        self.length = len(actions)
        self.name = name or f"skill_{id(self)}"
        self.usage_count = frequency
        self.frequency = frequency  # For test compatibility
        
        # If no frequency provided, start with 1 (since we're creating the skill)
        if frequency == 0:
            self.usage_count = 1
            self.frequency = 1
        
    def __len__(self) -> int:
        return self.length
    
    def __getitem__(self, idx: int) -> np.ndarray:
        return self.actions[idx]
    
    def __iter__(self):
        return iter(self.actions)
    
    def similarity(self, other: 'Skill') -> float:
        """Compute similarity with another skill."""
        if len(self) != len(other):
            return 0.0
        
        similarities = []
        for a1, a2 in zip(self.actions, other.actions):
            # Convert to boolean for bitwise operations
            a1_bool = a1.astype(bool)
            a2_bool = a2.astype(bool)
            
            # Jaccard similarity for multi-binary actions
            intersection = np.sum(a1_bool & a2_bool)
            union = np.sum(a1_bool | a2_bool)
            if union == 0:
                similarities.append(1.0)  # Both all-zeros
            else:
                similarities.append(intersection / union)
        
        return np.mean(similarities)
    
    def expand_to_length(self, target_length: int) -> List[np.ndarray]:
        """Expand skill to target length by repeating or truncating."""
        if target_length <= 0:
            return []
        
        if target_length <= self.length:
            return self.actions[:target_length]
        
        # Repeat the skill sequence
        expanded = []
        while len(expanded) < target_length:
            remaining = target_length - len(expanded)
            if remaining >= self.length:
                expanded.extend(self.actions)
            else:
                expanded.extend(self.actions[:remaining])
        
        return expanded
    
    def get_action(self, step: int) -> np.ndarray:
        """Get action at specific step."""
        if step < 0 or step >= self.length:
            raise IndexError(f"Step {step} out of bounds for skill of length {self.length}")
        return self.actions[step]
    
    def compute_similarity(self, other: 'Skill') -> float:
        """Compute similarity with another skill (alias for similarity)."""
        return self.similarity(other)
    
    def update_frequency(self, frequency: int = None) -> None:
        """Update usage frequency."""
        if frequency is not None:
            self.usage_count = frequency
            self.frequency = frequency
        else:
            self.usage_count += 1
            self.frequency = self.usage_count


class SkillLibrary:
    """Library of learned skills/macro actions."""
    
    def __init__(
        self,
        max_skills: int = 50,
        skill_length: int = 5,
        min_episode_length: int = 5,
        similarity_threshold: float = 0.8
    ):
        """Initialize skill library.
        
        Args:
            max_skills: Maximum number of skills to store
            skill_length: Default length of extracted skills
            min_episode_length: Minimum episode length for skill extraction
            similarity_threshold: Threshold for detecting similar skills
        """
        self.max_skills = max_skills
        self.skill_length = skill_length
        self.min_episode_length = min_episode_length
        self.similarity_threshold = similarity_threshold
        
        self.skills: List[Skill] = []
        self.episode_buffer: deque = deque(maxlen=100)  # Store recent episodes
        
        logger.info(f"SkillLibrary initialized: max_skills={max_skills}, skill_length={skill_length}")
    
    def add_episode(self, actions: List[np.ndarray], rewards: List[float]) -> None:
        """Add episode to buffer for potential skill extraction.
        
        Args:
            actions: Action sequence from episode
            rewards: Reward sequence from episode
        """
        if len(actions) >= self.min_episode_length:
            self.episode_buffer.append({
                'actions': [np.array(a) for a in actions],
                'rewards': rewards,
                'total_reward': sum(rewards)
            })
            
            # Extract skills from good episodes
            if sum(rewards) > 0:  # Only extract from successful episodes
                self._extract_skills_from_episode(actions, rewards)
    
    def _extract_skills_from_episode(self, actions: List[np.ndarray], rewards: List[float]) -> None:
        """Extract potential skills from an episode."""
        if len(actions) < self.skill_length:
            return
        
        # Find segments with positive reward accumulation
        for start_idx in range(0, len(actions) - self.skill_length + 1, self.skill_length // 2):
            end_idx = min(start_idx + self.skill_length, len(actions))
            
            # Check if this segment has positive reward accumulation
            segment_reward = sum(rewards[start_idx:end_idx])
            if segment_reward > 0:
                skill_actions = actions[start_idx:end_idx]
                self._try_add_skill(skill_actions)
    
    def _try_add_skill(self, actions: List[np.ndarray]) -> bool:
        """Try to add a new skill, avoiding duplicates.
        
        Args:
            actions: Action sequence for the skill
            
        Returns:
            True if skill was added, False if rejected (duplicate or library full)
        """
        new_skill = Skill(actions)
        
        # Check for similar existing skills
        for existing_skill in self.skills:
            similarity = new_skill.similarity(existing_skill)
            if similarity >= self.similarity_threshold:
                existing_skill.usage_count += 1  # Reinforce existing skill
                existing_skill.frequency = existing_skill.usage_count  # Update frequency
                return False
        
        # Add new skill
        if len(self.skills) < self.max_skills:
            self.skills.append(new_skill)
            logger.debug(f"Added new skill: {new_skill.name} (total: {len(self.skills)})")
            return True
        else:
            # Replace least used skill
            least_used_idx = min(range(len(self.skills)), key=lambda i: self.skills[i].usage_count)
            old_skill = self.skills[least_used_idx]
            self.skills[least_used_idx] = new_skill
            logger.debug(f"Replaced skill {old_skill.name} with {new_skill.name}")
            return True
    
    def sample_skill(self) -> Optional[Skill]:
        """Sample a skill from the library.
        
        Returns:
            Random skill or None if library is empty
        """
        if not self.skills:
            return None
        
        # Weight by usage count (popular skills more likely)
        weights = [skill.usage_count + 1 for skill in self.skills]  # +1 to avoid zero weights
        total_weight = sum(weights)
        
        if total_weight == 0:
            return np.random.choice(self.skills)
        
        # Weighted random selection
        r = np.random.random() * total_weight
        cumulative = 0
        for skill, weight in zip(self.skills, weights):
            cumulative += weight
            if r <= cumulative:
                skill.usage_count += 1
                return skill
        
        return self.skills[-1]  # Fallback
    
    def add_skill(self, skill_or_actions) -> bool:
        """Add a skill to the library.
        
        Args:
            skill_or_actions: Skill object or action sequence
            
        Returns:
            True if skill was added, False if rejected
        """
        if isinstance(skill_or_actions, Skill):
            return self._try_add_skill(skill_or_actions.actions)
        else:
            # Assume it's an action sequence
            actions = [np.array(action) for action in skill_or_actions]
            return self._try_add_skill(actions)
    
    def get_random_skill(self) -> Optional[Skill]:
        """Get a random skill (alias for sample_skill)."""
        return self.sample_skill()
    
    def extract_skills_from_trajectory(self, actions: List[np.ndarray], rewards: List[float] = None) -> None:
        """Extract skills from a trajectory (alias for add_episode)."""
        # Handle both list of arrays and 2D array input
        if isinstance(actions, np.ndarray) and actions.ndim == 2:
            # Convert 2D array to list of 1D arrays
            actions = [actions[i] for i in range(actions.shape[0])]
        
        if rewards is None:
            # Create dummy rewards if not provided - use positive rewards to enable extraction
            rewards = [1.0] * len(actions)
        self.add_episode(actions, rewards)
    
    def get_skill_sequences(self, count: int, target_length: int) -> List[List[np.ndarray]]:
        """Get skill-based action sequences.
        
        Args:
            count: Number of sequences to generate
            target_length: Target length for each sequence
            
        Returns:
            List of action sequences based on skills
        """
        sequences = []
        
        for _ in range(count):
            sequence = []
            remaining_length = target_length
            
            while remaining_length > 0 and len(sequence) < target_length:
                skill = self.sample_skill()
                if skill is None:
                    # No skills available, fill with random actions
                    break
                
                skill_actions = skill.expand_to_length(min(remaining_length, self.skill_length))
                sequence.extend(skill_actions)
                remaining_length -= len(skill_actions)
            
            # Pad with zeros if needed
            while len(sequence) < target_length:
                sequence.append(np.zeros_like(sequence[0]) if sequence else np.zeros(8))
            
            sequences.append(sequence[:target_length])
        
        return sequences
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the skill library."""
        if not self.skills:
            return {
                "num_skills": 0,
                "avg_usage": 0.0,
                "total_usage": 0,
                "episodes_processed": len(self.episode_buffer)
            }
        
        total_usage = sum(skill.usage_count for skill in self.skills)
        avg_usage = total_usage / len(self.skills)
        
        return {
            "num_skills": len(self.skills),
            "avg_usage": avg_usage,
            "total_usage": total_usage,
            "episodes_processed": len(self.episode_buffer),
            "most_used": max(self.skills, key=lambda s: s.usage_count).usage_count,
            "least_used": min(self.skills, key=lambda s: s.usage_count).usage_count,
        }
    
    def clear(self) -> None:
        """Clear all skills and episode buffer."""
        self.skills.clear()
        self.episode_buffer.clear()
        logger.info("Skill library cleared")


class PlanSketch:
    """Represents a high-level plan hint from LLM."""
    
    def __init__(
        self,
        action_sequence: List[np.ndarray],
        confidence: float = 1.0,
        horizon: int = None
    ):
        """Initialize plan sketch.
        
        Args:
            action_sequence: Sequence of actions
            confidence: Confidence in this plan (0-1)
            horizon: Planning horizon (defaults to sequence length)
        """
        self.action_sequence = [np.array(action) for action in action_sequence]
        self.horizon = horizon or len(action_sequence)
        self.confidence = confidence
        self.usage_count = 0
    
    def get_action(self, step: int) -> np.ndarray:
        """Get action at specific step."""
        if step < 0 or step >= len(self.action_sequence):
            raise IndexError(f"Step {step} out of bounds for plan of length {len(self.action_sequence)}")
        return self.action_sequence[step]
    
    def is_complete(self, step: int) -> bool:
        """Check if plan is complete at given step."""
        return step >= len(self.action_sequence)
    
    @classmethod
    def from_llm_hint(cls, hint: Dict[str, Any], n_buttons: int = 8) -> 'PlanSketch':
        """Create plan sketch from LLM hint.
        
        Args:
            hint: LLM hint dictionary
            n_buttons: Number of action buttons
            
        Returns:
            PlanSketch instance
        """
        actions = hint.get("actions", [])
        confidence = hint.get("confidence", 1.0)
        
        # Convert action names to button indices
        action_sequence = []
        for action_name in actions:
            action = np.zeros(n_buttons)
            # Simple mapping (can be expanded) - use modulo to avoid index errors
            if "MOVE_FORWARD" in action_name.upper():
                action[0 % n_buttons] = 1
            elif "MOVE_LEFT" in action_name.upper():
                action[1 % n_buttons] = 1
            elif "MOVE_RIGHT" in action_name.upper():
                action[2 % n_buttons] = 1
            elif "TURN_LEFT" in action_name.upper():
                action[3 % n_buttons] = 1
            elif "TURN_RIGHT" in action_name.upper():
                action[4 % n_buttons] = 1
            elif "ATTACK" in action_name.upper():
                action[5 % n_buttons] = 1
            else:
                # Unknown action, use first button
                action[0] = 1
            
            action_sequence.append(action)
        
        return cls(action_sequence, confidence)
    
    def expand_to_actions(
        self,
        skill_library: Optional[SkillLibrary] = None,
        action_dim: int = 8
    ) -> List[np.ndarray]:
        """Expand plan sketch to concrete action sequence.
        
        Args:
            skill_library: Skill library for macro action expansion
            action_dim: Dimension of action space
            
        Returns:
            Sequence of concrete actions
        """
        actions = []
        
        for step in self.steps:
            step_type = step.get("type", "action")
            duration = step.get("duration", 1)
            
            if step_type == "skill" and skill_library:
                # Try to use a skill from library
                skill = skill_library.sample_skill()
                if skill:
                    skill_actions = skill.expand_to_length(duration)
                    actions.extend(skill_actions)
                    continue
            
            # Generate basic actions based on description
            action_pattern = self._parse_action_description(step.get("description", ""), action_dim)
            for _ in range(duration):
                # Add small random noise to avoid identical actions
                noisy_action = action_pattern.copy()
                if np.random.random() < 0.1:  # 10% chance of small modification
                    for i in range(len(noisy_action)):
                        if np.random.random() < 0.05:  # 5% chance per button
                            noisy_action[i] = 1 - noisy_action[i]
                actions.append(noisy_action)
        
        # Pad or truncate to horizon
        while len(actions) < self.horizon:
            actions.append(np.zeros(action_dim))
        
        return actions[:self.horizon]
    
    def _parse_action_description(self, description: str, action_dim: int) -> np.ndarray:
        """Parse action description into multi-binary action.
        
        Args:
            description: Text description of action
            action_dim: Action space dimension
            
        Returns:
            Multi-binary action vector
        """
        action = np.zeros(action_dim)
        description_lower = description.lower()
        
        # Simple keyword mapping (assumes standard ViZDoom button order)
        button_keywords = {
            0: ["left", "strafe left"],
            1: ["right", "strafe right"],
            2: ["forward", "move forward", "advance"],
            3: ["backward", "back", "retreat"],
            4: ["turn left", "rotate left"],
            5: ["turn right", "rotate right"],
            6: ["attack", "fire", "shoot"],
            7: ["use", "interact", "activate"]
        }
        
        for button_idx, keywords in button_keywords.items():
            if button_idx < action_dim:
                for keyword in keywords:
                    if keyword in description_lower:
                        action[button_idx] = 1
                        break
        
        return action
