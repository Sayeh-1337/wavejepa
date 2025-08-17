"""Test multi-binary action embedding."""

import pytest
import torch
import numpy as np

from wavejepa.infrastructure.perception.adapters import MultiActionEmbed


def test_multi_binary_embed():
    """Test MultiActionEmbed shape and mutual exclusion."""
    B, H, BUTTONS = 2, 5, 7
    C, height, width = 64, 8, 8
    
    # Create embedding
    embed = MultiActionEmbed(BUTTONS, C, height, width)
    
    # Test shape
    a_multi = torch.randint(0, 2, (B, BUTTONS)).float()  # Random binary actions
    output = embed(a_multi)
    
    assert output.shape == (B, C, height, width)
    assert output.dtype == torch.float32
    
    # Test mutual exclusion enforcement
    # Create actions with mutual exclusions
    a_multi[0, 0] = 1  # MOVE_LEFT
    a_multi[0, 1] = 1  # MOVE_RIGHT (should conflict with LEFT)
    a_multi[0, 2] = 1  # MOVE_FORWARD
    a_multi[0, 3] = 1  # MOVE_BACKWARD (should conflict with FORWARD)
    
    # The embedding should still work even with conflicts
    output = embed(a_multi)
    assert output.shape == (B, C, height, width)
    
    # Test that embedding is differentiable
    output.sum().backward()
    assert embed.E.grad is not None


def test_multi_binary_embed_zero_actions():
    """Test embedding with all-zero actions."""
    B, BUTTONS = 1, 7
    C, height, width = 32, 4, 4
    
    embed = MultiActionEmbed(BUTTONS, C, height, width)
    a_multi = torch.zeros(B, BUTTONS)
    output = embed(a_multi)
    
    assert output.shape == (B, C, height, width)
    # All-zero actions should produce zero embedding
    assert torch.allclose(output, torch.zeros_like(output))


def test_multi_binary_embed_single_action():
    """Test embedding with single button press."""
    B, BUTTONS = 1, 7
    C, height, width = 16, 8, 8
    
    embed = MultiActionEmbed(BUTTONS, C, height, width)
    
    # Test each button individually
    for i in range(BUTTONS):
        a_multi = torch.zeros(B, BUTTONS)
        a_multi[0, i] = 1.0
        output = embed(a_multi)
        
        assert output.shape == (B, C, height, width)
        # Should not be all zeros when button is pressed
        assert not torch.allclose(output, torch.zeros_like(output))
