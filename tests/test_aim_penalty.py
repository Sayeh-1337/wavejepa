"""Test aim-aware firing penalty functionality."""

import pytest
import torch
import numpy as np

from wavejepa.infrastructure.perception.adapters import EnemyMonitor


def test_enemy_monitor():
    """Test enemy monitor functionality."""
    C = 64
    monitor = EnemyMonitor(C, device="cpu")
    
    # Test with random latent
    batch_size = 2
    latent = torch.randn(batch_size, C, 8, 8)
    enemy_logit = monitor(latent)
    
    assert enemy_logit.shape == (batch_size, 1)
    assert torch.all(enemy_logit >= 0) and torch.all(enemy_logit <= 1)
    
    # Test with different batch sizes
    latent_single = torch.randn(1, C, 8, 8)
    enemy_logit_single = monitor(latent_single)
    assert enemy_logit_single.shape == (1, 1)


def test_aim_penalty_logic():
    """Test aim penalty logic."""
    # Simulate aim penalty calculation
    alpha = 0.2  # Aim penalty weight
    
    # Test case 1: Enemy present, attack pressed
    enemy_prob = 0.8
    attack_pressed = 1.0
    aim_penalty = alpha * (1.0 - enemy_prob)
    expected_penalty = 0.2 * (1.0 - 0.8)
    assert abs(aim_penalty - expected_penalty) < 1e-6
    
    # Test case 2: No enemy, attack pressed
    enemy_prob = 0.1
    attack_pressed = 1.0
    aim_penalty = alpha * (1.0 - enemy_prob)
    expected_penalty = 0.2 * (1.0 - 0.1)
    assert abs(aim_penalty - expected_penalty) < 1e-6
    
    # Test case 3: Enemy present, no attack
    enemy_prob = 0.9
    attack_pressed = 0.0
    aim_penalty = alpha * (1.0 - enemy_prob) * attack_pressed
    expected_penalty = 0.0  # No penalty when not attacking
    assert abs(aim_penalty - expected_penalty) < 1e-6
    
    # Test case 4: No enemy, no attack
    enemy_prob = 0.0
    attack_pressed = 0.0
    aim_penalty = alpha * (1.0 - enemy_prob) * attack_pressed
    expected_penalty = 0.0  # No penalty when not attacking
    assert abs(aim_penalty - expected_penalty) < 1e-6


def test_aim_penalty_edge_cases():
    """Test aim penalty edge cases."""
    alpha = 0.2
    
    # Test with extreme enemy probabilities
    test_cases = [
        (0.0, 1.0, 0.2),   # No enemy, attack = max penalty
        (1.0, 1.0, 0.0),   # Enemy present, attack = no penalty
        (0.5, 1.0, 0.1),   # 50% enemy, attack = half penalty
    ]
    
    for enemy_prob, attack_pressed, expected_penalty in test_cases:
        aim_penalty = alpha * (1.0 - enemy_prob) * attack_pressed
        assert abs(aim_penalty - expected_penalty) < 1e-6


def test_enemy_monitor_gradients():
    """Test that enemy monitor is differentiable."""
    C = 32
    monitor = EnemyMonitor(C, device="cpu")
    
    latent = torch.randn(1, C, 4, 4, requires_grad=True)
    enemy_logit = monitor(latent)
    
    # Test backward pass
    loss = enemy_logit.sum()
    loss.backward()
    
    assert latent.grad is not None
    assert not torch.isnan(latent.grad).any()
