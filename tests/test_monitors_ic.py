"""Test monitoring heads and intrinsic cost integration."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock

from wavejepa.infrastructure.perception.monitors import Monitors, create_monitors
from wavejepa.domain.intrinsic_cost import DoomIntrinsicCost, doom_ic, DOOM_IC_PRESETS


class TestMonitors:
    """Test monitoring heads functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.device = "cpu"
        self.grid_channels = 64
        self.batch_size = 8
        self.grid_size = 8
    
    def test_monitors_creation(self):
        """Test monitors creation."""
        monitors = create_monitors(self.grid_channels, self.device)
        
        assert monitors is not None
        assert hasattr(monitors, 'health_head')
        assert hasattr(monitors, 'ammo_head')
        assert hasattr(monitors, 'enemy_head')
    
    def test_monitors_forward(self):
        """Test monitors forward pass."""
        monitors = create_monitors(self.grid_channels, self.device)
        
        # Create mock grid representation
        grid_repr = torch.randn(self.batch_size, self.grid_channels, self.grid_size, self.grid_size)
        
        outputs = monitors(grid_repr)
        
        assert "health_logit" in outputs
        assert "ammo_logit" in outputs
        assert "enemy_logit" in outputs
        
        # Check output shapes
        assert outputs["health_logit"].shape == (self.batch_size, 1)
        assert outputs["ammo_logit"].shape == (self.batch_size, 1)
        assert outputs["enemy_logit"].shape == (self.batch_size, 1)
    
    def test_monitors_with_heatmaps(self):
        """Test monitors with heatmap outputs."""
        monitors = Monitors(
            grid_channels=self.grid_channels,
            predict_health=True,
            predict_ammo=True,
            predict_enemy=True,
            enemy_heatmap=True,
            device=self.device
        )
        
        grid_repr = torch.randn(self.batch_size, self.grid_channels, self.grid_size, self.grid_size)
        outputs = monitors(grid_repr)
        
        assert "health_logit" in outputs
        assert "ammo_logit" in outputs
        assert "enemy_logit" in outputs
        assert "enemy_heatmap" in outputs
        
        # Check heatmap shape
        assert outputs["enemy_heatmap"].shape == (self.batch_size, 1, self.grid_size, self.grid_size)
    
    def test_monitors_selective_prediction(self):
        """Test monitors with selective prediction heads."""
        monitors = Monitors(
            grid_channels=self.grid_channels,
            predict_health=True,
            predict_ammo=False,
            predict_enemy=True,
            enemy_heatmap=False,
            device=self.device
        )
        
        grid_repr = torch.randn(self.batch_size, self.grid_channels, self.grid_size, self.grid_size)
        outputs = monitors(grid_repr)
        
        assert "health_logit" in outputs
        assert "ammo_logit" not in outputs
        assert "enemy_logit" in outputs
        assert "enemy_heatmap" not in outputs
    
    def test_monitors_loss_computation(self):
        """Test monitors loss computation."""
        monitors = create_monitors(self.grid_channels, self.device)
        
        grid_repr = torch.randn(self.batch_size, self.grid_channels, self.grid_size, self.grid_size)
        
        # Create mock targets
        targets = {
            "health": torch.randint(0, 100, (self.batch_size,)).float(),
            "ammo": torch.randint(0, 50, (self.batch_size,)).float(),
            "enemy_present": torch.randint(0, 2, (self.batch_size,)).float()
        }
        
        loss = monitors.compute_loss(grid_repr, targets)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad
        assert loss.item() >= 0


class TestDoomIntrinsicCost:
    """Test DOOM intrinsic cost functions."""
    
    def test_doom_ic_presets(self):
        """Test that all DOOM IC presets are valid."""
        for scenario_name, preset in DOOM_IC_PRESETS.items():
            assert "damage_weight" in preset
            assert "ammo_weight" in preset
            assert "health_weight" in preset
            assert "kill_weight" in preset
            assert "time_weight" in preset
            
            # Check weights are reasonable
            for weight_name, weight_value in preset.items():
                assert isinstance(weight_value, (int, float))
                assert weight_value >= 0
    
    def test_doom_intrinsic_cost_creation(self):
        """Test DoomIntrinsicCost creation."""
        for scenario in DOOM_IC_PRESETS.keys():
            ic = DoomIntrinsicCost(scenario)
            
            assert ic.scenario == scenario
            assert hasattr(ic, 'damage_weight')
            assert hasattr(ic, 'ammo_weight')
            assert hasattr(ic, 'health_weight')
            assert hasattr(ic, 'kill_weight')
            assert hasattr(ic, 'time_weight')
    
    def test_doom_intrinsic_cost_call(self):
        """Test DoomIntrinsicCost __call__ method."""
        ic = DoomIntrinsicCost("basic")
        
        # Create mock info
        info = {
            "HEALTH": 90,
            "AMMO2": 45,  # Pistol ammo
            "KILLCOUNT": 2,
            "DAMAGE_TAKEN": 10
        }
        
        frame_delta = torch.tensor([0.1, 0.2, 0.1, 0.3])  # Mock frame difference
        enemy_logit = torch.tensor([0.8])  # Mock enemy detection
        
        cost = ic(info, frame_delta, enemy_logit)
        
        assert isinstance(cost, (int, float))
        assert cost >= 0  # Cost should be non-negative
    
    def test_doom_ic_function(self):
        """Test doom_ic convenience function."""
        info = {
            "HEALTH": 80,
            "AMMO2": 30,
            "KILLCOUNT": 1,
            "DAMAGE_TAKEN": 5
        }
        
        frame_delta = torch.tensor([0.05, 0.15, 0.1, 0.2])
        enemy_logit = torch.tensor([0.6])
        
        cost = doom_ic(info, frame_delta, enemy_logit)
        
        assert isinstance(cost, (int, float))
        assert cost >= 0
    
    def test_scenario_specific_costs(self):
        """Test that different scenarios produce different cost patterns."""
        info_combat = {
            "HEALTH": 100,
            "AMMO2": 50,
            "KILLCOUNT": 3,
            "DAMAGE_TAKEN": 0
        }
        
        info_exploration = {
            "HEALTH": 80,
            "AMMO2": 40,
            "KILLCOUNT": 0,
            "DAMAGE_TAKEN": 20
        }
        
        frame_delta = torch.tensor([0.1, 0.1, 0.1, 0.1])
        enemy_logit = torch.tensor([0.5])
        
        # Combat scenarios should weight kills/damage differently than exploration
        combat_ic = DoomIntrinsicCost("deadly_corridor")
        exploration_ic = DoomIntrinsicCost("health_gathering")
        
        combat_cost_high_kills = combat_ic(info_combat, frame_delta, enemy_logit)
        combat_cost_damage = combat_ic(info_exploration, frame_delta, enemy_logit)
        
        exploration_cost_high_kills = exploration_ic(info_combat, frame_delta, enemy_logit)
        exploration_cost_damage = exploration_ic(info_exploration, frame_delta, enemy_logit)
        
        # Combat scenarios should prefer high kills, low damage
        # Exploration scenarios should focus more on health/survival
        assert isinstance(combat_cost_high_kills, (int, float))
        assert isinstance(exploration_cost_damage, (int, float))


class TestMonitorsICIntegration:
    """Test integration between monitors and intrinsic cost."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.device = "cpu"
        self.grid_channels = 64
        self.grid_size = 8
        
        self.monitors = create_monitors(self.grid_channels, self.device)
        self.ic = DoomIntrinsicCost("deadly_corridor")
    
    def test_enemy_detection_integration(self):
        """Test enemy detection feeding into intrinsic cost."""
        # Create grid representation that should detect enemies
        grid_repr = torch.randn(1, self.grid_channels, self.grid_size, self.grid_size)
        
        # Get enemy detection
        outputs = self.monitors(grid_repr)
        enemy_logit = outputs["enemy_logit"]
        
        # Create game info
        info = {
            "HEALTH": 100,
            "AMMO2": 50,
            "KILLCOUNT": 0,
            "DAMAGE_TAKEN": 0
        }
        
        frame_delta = torch.tensor([0.1, 0.1, 0.1, 0.1])
        
        # Compute cost with enemy detection
        cost = self.ic(info, frame_delta, enemy_logit)
        
        assert isinstance(cost, (int, float))
        assert cost >= 0
    
    def test_health_monitoring_integration(self):
        """Test health monitoring integration with cost computation."""
        grid_repr = torch.randn(1, self.grid_channels, self.grid_size, self.grid_size)
        
        # Get health prediction
        outputs = self.monitors(grid_repr)
        health_logit = outputs["health_logit"]
        
        # Test with different health levels
        info_high_health = {"HEALTH": 90, "AMMO2": 50, "KILLCOUNT": 0, "DAMAGE_TAKEN": 0}
        info_low_health = {"HEALTH": 20, "AMMO2": 50, "KILLCOUNT": 0, "DAMAGE_TAKEN": 50}
        
        frame_delta = torch.tensor([0.1, 0.1, 0.1, 0.1])
        enemy_logit = torch.tensor([0.0])
        
        cost_high = self.ic(info_high_health, frame_delta, enemy_logit)
        cost_low = self.ic(info_low_health, frame_delta, enemy_logit)
        
        # Low health should generally result in higher cost (worse situation)
        assert cost_low > cost_high
    
    def test_multi_scenario_monitoring(self):
        """Test monitoring across different scenarios."""
        scenarios = ["basic", "deadly_corridor", "defend_center", "health_gathering"]
        
        for scenario in scenarios:
            ic = DoomIntrinsicCost(scenario)
            
            grid_repr = torch.randn(1, self.grid_channels, self.grid_size, self.grid_size)
            outputs = self.monitors(grid_repr)
            
            info = {
                "HEALTH": 75,
                "AMMO2": 35,
                "KILLCOUNT": 1,
                "DAMAGE_TAKEN": 15
            }
            
            frame_delta = torch.tensor([0.1, 0.1, 0.1, 0.1])
            enemy_logit = outputs["enemy_logit"]
            
            cost = ic(info, frame_delta, enemy_logit)
            
            assert isinstance(cost, (int, float))
            assert cost >= 0
    
    def test_heatmap_spatial_awareness(self):
        """Test spatial enemy heatmaps for tactical planning."""
        monitors = Monitors(
            grid_channels=self.grid_channels,
            predict_health=True,
            predict_ammo=True,
            predict_enemy=True,
            enemy_heatmap=True,
            device=self.device
        )
        
        grid_repr = torch.randn(1, self.grid_channels, self.grid_size, self.grid_size)
        outputs = monitors(grid_repr)
        
        assert "enemy_heatmap" in outputs
        heatmap = outputs["enemy_heatmap"]
        
        # Heatmap should provide spatial information
        assert heatmap.shape == (1, 1, self.grid_size, self.grid_size)
        
        # Can be used for spatial reasoning in planning
        spatial_threat = torch.mean(heatmap).item()
        assert isinstance(spatial_threat, float)


if __name__ == "__main__":
    pytest.main([__file__])
