"""Tests for the intrinsic cost function."""

import pytest
import torch
import numpy as np

from wavejepa.infrastructure.costs.intrinsic_cost_doom import DoomIntrinsicCost


class TestDoomIntrinsicCost:
    """Test cases for the Doom intrinsic cost function."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.cost_fn = DoomIntrinsicCost(
            w_damage=5.0,
            w_ammo=0.05,
            w_stall=0.5,
            w_density=0.2,
            w_focus=0.4,
            w_align=0.3,
            stall_floor=0.02,
            damage_scale=1.0,
            ammo_scale=1.0
        )
    
    def test_stall_cost(self):
        """Test stall cost computation."""
        # Test no stall (high frame delta)
        stall_cost = self.cost_fn.compute_stall_cost(0.1)
        assert stall_cost == 0.0
        
        # Test some stall
        stall_cost = self.cost_fn.compute_stall_cost(0.01)
        assert 0.0 < stall_cost < 1.0
        
        # Test complete stall (zero frame delta)
        stall_cost = self.cost_fn.compute_stall_cost(0.0)
        assert stall_cost == 1.0
        
        # Test negative frame delta (should be clamped to 1.0)
        stall_cost = self.cost_fn.compute_stall_cost(-0.1)
        assert stall_cost == 1.0
    
    def test_density_cost(self):
        """Test density cost computation."""
        # Create test heatmap
        heatmap = torch.tensor([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ])
        
        density_cost = self.cost_fn.compute_density_cost(heatmap)
        expected_density = torch.mean(heatmap)
        
        assert torch.allclose(density_cost, expected_density)
        assert 0.0 <= density_cost <= 1.0
    
    def test_focus_cost(self):
        """Test focus cost computation."""
        # Create test heatmap
        heatmap = torch.tensor([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ])
        
        focus_cost = self.cost_fn.compute_focus_cost(heatmap)
        expected_focus = torch.max(heatmap)
        
        assert torch.allclose(focus_cost, expected_focus)
        assert focus_cost == 0.9
    
    def test_align_cost(self):
        """Test alignment cost computation."""
        # Create test heatmap with max at center
        heatmap = torch.tensor([
            [0.1, 0.2, 0.3],
            [0.4, 0.9, 0.6],  # Max at center (1, 1)
            [0.7, 0.8, 0.5]
        ])
        
        screen_center = (1, 1)  # Center of 3x3 heatmap
        align_cost = self.cost_fn.compute_align_cost(heatmap, screen_center)
        
        # Should be 0 since max is at center
        assert align_cost == 0.0
        
        # Test with max at corner
        heatmap = torch.tensor([
            [0.9, 0.2, 0.3],  # Max at top-left (0, 0)
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.1]
        ])
        
        align_cost = self.cost_fn.compute_align_cost(heatmap, screen_center)
        # Should be greater than 0 since max is not at center
        assert align_cost > 0.0
    
    def test_running_stats(self):
        """Test running statistics update."""
        # Initial stats should be zero
        assert self.cost_fn.damage_count == 0
        assert self.cost_fn.ammo_count == 0
        
        # Update with some values
        self.cost_fn.update_running_stats(damage=10.0, ammo=50)
        
        assert self.cost_fn.damage_count == 1
        assert self.cost_fn.ammo_count == 1
        assert self.cost_fn.damage_mean == 10.0
        assert self.cost_fn.ammo_mean == 50.0
        
        # Update with more values
        self.cost_fn.update_running_stats(damage=20.0, ammo=30)
        
        assert self.cost_fn.damage_count == 2
        assert self.cost_fn.ammo_count == 2
        assert self.cost_fn.damage_mean == 15.0  # (10 + 20) / 2
        assert self.cost_fn.ammo_mean == 40.0    # (50 + 30) / 2
    
    def test_normalization(self):
        """Test damage and ammo normalization."""
        # Update stats first
        self.cost_fn.update_running_stats(damage=10.0, ammo=50)
        self.cost_fn.update_running_stats(damage=20.0, ammo=30)
        
        # Test normalization
        norm_damage = self.cost_fn.normalize_damage(15.0)
        norm_ammo = self.cost_fn.normalize_ammo(40)
        
        # Should be close to 0 since it's the mean
        assert abs(norm_damage) < 0.1
        assert abs(norm_ammo) < 0.1
        
        # Test values above mean
        norm_damage_high = self.cost_fn.normalize_damage(25.0)
        norm_ammo_high = self.cost_fn.normalize_ammo(60)
        
        assert norm_damage_high > 0
        assert norm_ammo_high > 0
    
    def test_total_cost_computation(self):
        """Test total cost computation."""
        # Create test heatmap
        heatmap = torch.tensor([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ])
        
        # Compute total cost
        total_cost = self.cost_fn.compute(
            damage=10.0,
            ammo=50,
            frame_delta=0.01,
            heatmap=heatmap,
            screen_center=(1, 1)
        )
        
        # Should be a tensor
        assert isinstance(total_cost, torch.Tensor)
        assert total_cost.dim() == 0  # Scalar tensor
    
    def test_cost_breakdown(self):
        """Test cost breakdown computation."""
        # Create test heatmap
        heatmap = torch.tensor([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ])
        
        # Get cost breakdown
        breakdown = self.cost_fn.get_cost_breakdown(
            damage=10.0,
            ammo=50,
            frame_delta=0.01,
            heatmap=heatmap,
            screen_center=(1, 1)
        )
        
        # Check all components are present
        expected_keys = ["damage", "ammo", "stall", "density", "focus", "align", "total"]
        for key in expected_keys:
            assert key in breakdown
            assert isinstance(breakdown[key], float)
        
        # Check that total matches sum of components (with more tolerance for floating point)
        component_sum = (
            breakdown["damage"] + breakdown["ammo"] + breakdown["stall"] +
            breakdown["density"] + breakdown["focus"] + breakdown["align"]
        )
        assert abs(breakdown["total"] - component_sum) < 1e-5
    
    def test_latent_cost_computation(self):
        """Test cost computation from latent representation."""
        # Create test latent tensor
        latent = torch.randn(64, 8, 8)  # 64 channels, 8x8 spatial
        
        # Compute cost from latent
        cost = self.cost_fn.compute_from_latent(latent)
        
        # Should be a tensor
        assert isinstance(cost, torch.Tensor)
        assert cost.dim() == 0  # Scalar tensor
        
        # Should be positive (complexity + uncertainty)
        assert cost > 0
    
    def test_immutable_property(self):
        """Test immutable property."""
        # This cost function has learnable parameters (running stats)
        assert self.cost_fn.is_immutable == False
    
    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Test with None heatmap
        cost = self.cost_fn.compute(
            damage=0.0,
            ammo=50,
            frame_delta=0.1,
            heatmap=None
        )
        
        # Should still compute cost without heatmap components
        assert isinstance(cost, torch.Tensor)
        
        # Test with zero ammo
        cost = self.cost_fn.compute(
            damage=0.0,
            ammo=0,
            frame_delta=0.1
        )
        
        assert isinstance(cost, torch.Tensor)
        
        # Test with very high damage
        cost = self.cost_fn.compute(
            damage=1000.0,
            ammo=50,
            frame_delta=0.1
        )
        
        assert isinstance(cost, torch.Tensor)
    
    def test_weight_effects(self):
        """Test that weights affect cost components appropriately."""
        # Create cost function with different weights
        cost_fn_high_damage = DoomIntrinsicCost(w_damage=10.0, w_ammo=0.01)
        cost_fn_low_damage = DoomIntrinsicCost(w_damage=1.0, w_ammo=0.01)
        
        # Compute costs with same inputs
        cost_high = cost_fn_high_damage.compute(damage=10.0, ammo=50, frame_delta=0.1)
        cost_low = cost_fn_low_damage.compute(damage=10.0, ammo=50, frame_delta=0.1)
        
        # Higher damage weight should result in higher cost
        assert cost_high > cost_low
    
    def test_monotonicity(self):
        """Test that cost increases monotonically with damage."""
        costs = []
        for damage in [0, 5, 10, 15, 20]:
            cost = self.cost_fn.compute(damage=damage, ammo=50, frame_delta=0.1)
            costs.append(cost.item())
        
        # Check monotonicity (cost should generally increase with damage)
        # Allow for some variation due to normalization
        for i in range(1, len(costs)):
            assert costs[i] >= costs[i-1] - 1e-6  # Allow small numerical errors
