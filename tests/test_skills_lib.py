"""Test skills library and macro action functionality."""

import pytest
import numpy as np
import torch

from wavejepa.domain.skills import Skill, SkillLibrary, PlanSketch


class TestSkill:
    """Test individual skill functionality."""
    
    def test_skill_creation(self):
        """Test skill creation."""
        action_sequence = np.array([
            [1, 0, 0, 0],  # Move forward
            [1, 0, 0, 0],  # Move forward
            [0, 1, 0, 0],  # Turn right
        ])
        
        skill = Skill(action_sequence, frequency=5)
        
        assert np.array_equal(skill.action_sequence, action_sequence)
        assert skill.frequency == 5
        assert skill.length == 3
    
    def test_skill_execution(self):
        """Test skill execution."""
        action_sequence = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ])
        
        skill = Skill(action_sequence)
        
        # Test getting actions by step
        assert np.array_equal(skill.get_action(0), action_sequence[0])
        assert np.array_equal(skill.get_action(1), action_sequence[1])
        assert np.array_equal(skill.get_action(2), action_sequence[2])
        
        # Test out of bounds
        with pytest.raises(IndexError):
            skill.get_action(3)
    
    def test_skill_similarity(self):
        """Test skill similarity computation."""
        action_seq1 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        action_seq2 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # Identical
        action_seq3 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])  # Different
        
        skill1 = Skill(action_seq1)
        skill2 = Skill(action_seq2)
        skill3 = Skill(action_seq3)
        
        # Identical skills should have high similarity
        sim_identical = skill1.compute_similarity(skill2)
        assert sim_identical == 1.0
        
        # Different skills should have lower similarity
        sim_different = skill1.compute_similarity(skill3)
        assert 0 <= sim_different < 1.0
    
    def test_skill_update_frequency(self):
        """Test skill frequency updating."""
        action_sequence = np.array([[1, 0], [0, 1]])
        skill = Skill(action_sequence, frequency=1)
        
        assert skill.frequency == 1
        
        skill.update_frequency()
        assert skill.frequency == 2
        
        skill.update_frequency()
        assert skill.frequency == 3


class TestSkillLibrary:
    """Test skill library functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.library = SkillLibrary(max_skills=5, skill_length=3)
    
    def test_library_creation(self):
        """Test skill library creation."""
        assert self.library.max_skills == 5
        assert self.library.skill_length == 3
        assert len(self.library.skills) == 0
    
    def test_add_skill(self):
        """Test adding skills to library."""
        action_sequence = np.array([
            [1, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
        ])
        
        self.library.add_skill(action_sequence)
        
        assert len(self.library.skills) == 1
        assert np.array_equal(self.library.skills[0].action_sequence, action_sequence)
    
    def test_add_duplicate_skill(self):
        """Test adding duplicate skills (should update frequency)."""
        action_sequence = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ])
        
        # Add skill twice
        self.library.add_skill(action_sequence)
        self.library.add_skill(action_sequence)
        
        # Should still have only one skill, but with increased frequency
        assert len(self.library.skills) == 1
        assert self.library.skills[0].frequency == 2
    
    def test_extract_skills_from_trajectory(self):
        """Test skill extraction from action trajectory."""
        # Create a trajectory with repeating patterns
        trajectory = np.array([
            [1, 0, 0, 0],  # Pattern 1 start
            [1, 0, 0, 0],
            [0, 1, 0, 0],  # Pattern 1 end
            [0, 0, 1, 0],  # Pattern 2 start
            [0, 0, 1, 0],
            [0, 0, 0, 1],  # Pattern 2 end
            [1, 0, 0, 0],  # Pattern 1 repeat
            [1, 0, 0, 0],
            [0, 1, 0, 0],  # Pattern 1 end
        ])
        
        initial_skill_count = len(self.library.skills)
        self.library.extract_skills_from_trajectory(trajectory)
        
        # Should have extracted some skills
        assert len(self.library.skills) > initial_skill_count
        
        # Check that extracted skills have proper length
        for skill in self.library.skills:
            assert skill.length == self.library.skill_length
    
    def test_get_random_skill(self):
        """Test random skill selection."""
        # Add multiple skills
        for i in range(3):
            action_sequence = np.zeros((3, 4))
            action_sequence[:, i] = 1  # Different pattern for each skill
            self.library.add_skill(action_sequence)
        
        assert len(self.library.skills) == 3
        
        # Get random skill
        skill = self.library.get_random_skill()
        assert skill is not None
        assert skill in self.library.skills
    
    def test_get_random_skill_empty_library(self):
        """Test random skill selection from empty library."""
        skill = self.library.get_random_skill()
        assert skill is None
    
    def test_library_capacity_limit(self):
        """Test that library respects max_skills limit."""
        # Add more skills than the limit
        for i in range(10):  # More than max_skills=5
            action_sequence = np.zeros((3, 4))
            action_sequence[i % 3, i % 4] = 1  # Unique patterns
            self.library.add_skill(action_sequence)
        
        # Should not exceed max_skills
        assert len(self.library.skills) <= self.library.max_skills
    
    def test_skill_frequency_sorting(self):
        """Test that library maintains skills by frequency."""
        # Add skills with different frequencies
        skill1 = np.array([[1, 0], [0, 1], [1, 0]])
        skill2 = np.array([[0, 1], [1, 0], [0, 1]])
        
        self.library.add_skill(skill1)
        self.library.add_skill(skill2)
        
        # Add skill1 multiple times to increase frequency
        for _ in range(3):
            self.library.add_skill(skill1)
        
        # skill1 should have higher frequency
        assert self.library.skills[0].frequency > self.library.skills[1].frequency


class TestPlanSketch:
    """Test plan sketch functionality."""
    
    def test_plan_sketch_creation(self):
        """Test plan sketch creation."""
        action_sequence = [
            np.array([1, 0, 0, 0]),
            np.array([0, 1, 0, 0]),
            np.array([0, 0, 1, 0]),
        ]
        
        sketch = PlanSketch(action_sequence, confidence=0.8)
        
        assert len(sketch.action_sequence) == 3
        assert sketch.confidence == 0.8
        assert all(isinstance(action, np.ndarray) for action in sketch.action_sequence)
    
    def test_plan_sketch_from_llm_hint(self):
        """Test plan sketch creation from LLM hint."""
        hint = {
            "actions": ["MOVE_FORWARD", "TURN_RIGHT", "ATTACK"],
            "confidence": 0.9
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=4)
        
        assert sketch is not None
        assert sketch.confidence == 0.9
        assert len(sketch.action_sequence) == 3
        
        # Check that actions are properly converted
        for action in sketch.action_sequence:
            assert isinstance(action, np.ndarray)
            assert len(action) == 4
            assert sum(action) == 1  # Exactly one button pressed
    
    def test_plan_sketch_action_name_mapping(self):
        """Test action name to button mapping."""
        hint = {
            "actions": ["MOVE_LEFT", "MOVE_RIGHT"],
            "confidence": 0.7
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=6)
        
        assert len(sketch.action_sequence) == 2
        
        # Verify that different actions produce different button patterns
        left_action = sketch.action_sequence[0]
        right_action = sketch.action_sequence[1]
        
        assert not np.array_equal(left_action, right_action)
    
    def test_plan_sketch_unknown_actions(self):
        """Test plan sketch with unknown action names."""
        hint = {
            "actions": ["UNKNOWN_ACTION", "MOVE_FORWARD", "INVALID_BUTTON"],
            "confidence": 0.5
        }
        
        sketch = PlanSketch.from_llm_hint(hint, n_buttons=4)
        
        # Should handle unknown actions gracefully
        assert sketch is not None
        # Should still process known actions
        assert len(sketch.action_sequence) >= 1
    
    def test_plan_sketch_execution(self):
        """Test plan sketch execution."""
        action_sequence = [
            np.array([1, 0, 0]),
            np.array([0, 1, 0]),
            np.array([0, 0, 1]),
        ]
        
        sketch = PlanSketch(action_sequence, confidence=0.8)
        
        # Test getting actions by step
        assert np.array_equal(sketch.get_action(0), action_sequence[0])
        assert np.array_equal(sketch.get_action(1), action_sequence[1])
        assert np.array_equal(sketch.get_action(2), action_sequence[2])
        
        # Test completion
        assert not sketch.is_complete(0)
        assert not sketch.is_complete(1)
        assert not sketch.is_complete(2)
        assert sketch.is_complete(3)


class TestSkillsIntegration:
    """Test integration between skills and planning."""
    
    def test_skills_in_action_planning(self):
        """Test using skills in action planning context."""
        library = SkillLibrary(max_skills=3, skill_length=4)
        
        # Add some movement skills
        forward_skill = np.array([
            [1, 0, 0, 0],  # MOVE_FORWARD
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 0, 0, 0],
        ])
        
        turn_attack_skill = np.array([
            [0, 1, 0, 0],  # TURN_RIGHT
            [0, 1, 0, 0],
            [0, 0, 1, 0],  # ATTACK
            [0, 0, 1, 0],
        ])
        
        library.add_skill(forward_skill)
        library.add_skill(turn_attack_skill)
        
        # Simulate using skills in planning
        selected_skill = library.get_random_skill()
        assert selected_skill is not None
        
        # Can execute skill step by step
        for step in range(selected_skill.length):
            action = selected_skill.get_action(step)
            assert isinstance(action, np.ndarray)
            assert len(action) == 4
    
    def test_skill_discovery_from_successful_episodes(self):
        """Test skill discovery from successful episode trajectories."""
        library = SkillLibrary(max_skills=5, skill_length=3)
        
        # Simulate a successful episode trajectory
        successful_trajectory = np.array([
            [1, 0, 0, 0],  # MOVE_FORWARD
            [0, 1, 0, 0],  # TURN_RIGHT
            [0, 0, 1, 0],  # ATTACK
            [1, 0, 0, 0],  # MOVE_FORWARD
            [0, 1, 0, 0],  # TURN_RIGHT
            [0, 0, 1, 0],  # ATTACK (pattern repeats)
            [0, 0, 0, 1],  # Some other action
        ])
        
        initial_count = len(library.skills)
        library.extract_skills_from_trajectory(successful_trajectory)
        
        # Should have discovered the repeating pattern
        assert len(library.skills) > initial_count
        
        # Verify that discovered skills are useful
        for skill in library.skills:
            assert skill.frequency >= 1
            assert skill.length == library.skill_length
    
    def test_hierarchical_action_selection(self):
        """Test hierarchical action selection using skills."""
        library = SkillLibrary(max_skills=3, skill_length=2)
        
        # Add a simple skill
        skill_actions = np.array([
            [1, 0, 0],
            [0, 1, 0],
        ])
        library.add_skill(skill_actions)
        
        # Simulate hierarchical planning decision
        use_skill = True  # In real planning, this would be probabilistic
        
        if use_skill and len(library.skills) > 0:
            selected_skill = library.get_random_skill()
            assert selected_skill is not None
            
            # Execute skill
            planned_actions = []
            for step in range(selected_skill.length):
                action = selected_skill.get_action(step)
                planned_actions.append(action)
            
            assert len(planned_actions) == 2
            assert all(isinstance(action, np.ndarray) for action in planned_actions)


if __name__ == "__main__":
    pytest.main([__file__])
