"""Test CEM refitting functionality."""

import pytest
import torch
import numpy as np

from wavejepa.infrastructure.planner.mpc import CEMPlannerMixin


class MockCEMPlanner(CEMPlannerMixin):
    """Mock planner for testing CEM functionality."""
    
    def __init__(self):
        self.action_space_size = 7


def test_cem_refit_multi_binary():
    """Test CEM refitting for multi-binary actions."""
    planner = MockCEMPlanner()
    
    # Create synthetic sequences and scores
    batch_size, horizon, n_buttons = 10, 8, 7
    sequences = torch.randint(0, 2, (batch_size, horizon, n_buttons)).float()
    scores = torch.randn(batch_size)  # Random scores
    
    # Test refitting
    elite_frac = 0.3
    new_probs = planner.cem_refit_multi_binary(sequences, scores, elite_frac)
    
    assert new_probs.shape == (horizon, n_buttons)
    assert torch.all(new_probs >= 0) and torch.all(new_probs <= 1)
    
    # Test that elites improve scores
    n_elites = max(1, int(batch_size * elite_frac))
    elite_idx = torch.argsort(scores, descending=True)[:n_elites]
    elite_sequences = sequences[elite_idx]
    
    # Sample new sequences from refitted distribution
    new_sequences = planner.cem_sample_multi_binary(
        new_probs, batch_size, horizon, n_buttons
    )
    
    assert new_sequences.shape == (batch_size, horizon, n_buttons)
    assert torch.all((new_sequences == 0) | (new_sequences == 1))


def test_cem_sample_multi_binary():
    """Test CEM sampling for multi-binary actions."""
    planner = MockCEMPlanner()
    
    horizon, n_buttons = 6, 7
    n_samples = 5
    
    # Create probability distribution
    probs = torch.rand(horizon, n_buttons)
    probs = torch.sigmoid(probs)  # Ensure probabilities are in [0, 1]
    
    # Test sampling without mutex groups
    sequences = planner.cem_sample_multi_binary(
        probs, n_samples, horizon, n_buttons
    )
    
    assert sequences.shape == (n_samples, horizon, n_buttons)
    assert torch.all((sequences == 0) | (sequences == 1))
    
    # Test sampling with mutex groups
    mutex_groups = [[0, 1], [2, 3]]  # MOVE_LEFT/RIGHT, MOVE_FORWARD/BACKWARD
    sequences = planner.cem_sample_multi_binary(
        probs, n_samples, horizon, n_buttons, mutex_groups
    )
    
    assert sequences.shape == (n_samples, horizon, n_buttons)
    
    # Check that mutex constraints are respected
    for seq in sequences:
        for t in range(horizon):
            # Check LEFT/RIGHT mutex
            assert not (seq[t, 0] > 0.5 and seq[t, 1] > 0.5)
            # Check FORWARD/BACKWARD mutex
            assert not (seq[t, 2] > 0.5 and seq[t, 3] > 0.5)


def test_limit_bursts():
    """Test burst limiting functionality."""
    planner = MockCEMPlanner()
    
    batch_size, horizon, n_buttons = 2, 10, 7
    sequences = torch.zeros(batch_size, horizon, n_buttons)
    
    # Create a long burst of ATTACK (button 6)
    attack_button = 6
    sequences[0, 1:8, attack_button] = 1.0  # 7 consecutive attacks
    
    # Limit bursts to max 3
    limited_sequences = planner.limit_bursts(sequences, attack_button, max_len=3)
    
    # Check that no burst is longer than 3
    for b in range(batch_size):
        current_burst = 0
        for h in range(horizon):
            if limited_sequences[b, h, attack_button] > 0.5:
                current_burst += 1
                assert current_burst <= 3
            else:
                current_burst = 0
    
    # Check that some attacks are still present
    assert torch.sum(limited_sequences[:, :, attack_button]) > 0
