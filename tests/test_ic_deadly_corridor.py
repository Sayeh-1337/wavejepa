"""Test Deadly Corridor intrinsic cost function."""

import pytest
import torch
import numpy as np

from wavejepa.domain.intrinsic_cost import doom_ic_deadly_corridor


def test_doom_ic_deadly_corridor_basic():
    """Test basic Deadly Corridor intrinsic cost computation."""
    # Test with minimal info
    info = {
        "health": 100,
        "prev_health": 100,
        "ammo": 50,
        "prev_ammo": 50,
        "damage_taken": 0,
        "ammo_used": 0,
        "frame_delta": 0.05
    }
    
    frame_delta = 0.05
    enemy_center_logit = 0.5
    
    cost = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit
    )
    
    assert isinstance(cost, float)
    # Cost can be negative due to aim bonus, but should be finite
    assert not np.isnan(cost) and not np.isinf(cost)
    
    # With no damage/ammo used, cost should be low (can be negative due to aim bonus)
    assert abs(cost) < 1.0


def test_doom_ic_deadly_corridor_damage():
    """Test damage penalty in Deadly Corridor IC."""
    info = {
        "health": 80,
        "prev_health": 100,
        "ammo": 50,
        "prev_ammo": 50,
        "damage_taken": 20,
        "ammo_used": 0,
        "frame_delta": 0.05
    }
    
    frame_delta = 0.05
    enemy_center_logit = 0.5
    
    cost_with_damage = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit
    )
    
    # Test without damage
    info_no_damage = info.copy()
    info_no_damage["damage_taken"] = 0
    info_no_damage["health"] = 100
    info_no_damage["prev_health"] = 100
    
    cost_no_damage = doom_ic_deadly_corridor(
        info_no_damage, frame_delta, enemy_center_logit
    )
    
    # Cost should be higher with damage
    assert cost_with_damage > cost_no_damage


def test_doom_ic_deadly_corridor_ammo():
    """Test ammo penalty in Deadly Corridor IC."""
    info = {
        "health": 100,
        "prev_health": 100,
        "ammo": 40,
        "prev_ammo": 50,
        "damage_taken": 0,
        "ammo_used": 10,
        "frame_delta": 0.05
    }
    
    frame_delta = 0.05
    enemy_center_logit = 0.5
    
    cost_with_ammo = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit
    )
    
    # Test without ammo usage
    info_no_ammo = info.copy()
    info_no_ammo["ammo_used"] = 0
    info_no_ammo["ammo"] = 50
    info_no_ammo["prev_ammo"] = 50
    
    cost_no_ammo = doom_ic_deadly_corridor(
        info_no_ammo, frame_delta, enemy_center_logit
    )
    
    # Cost should be higher with ammo usage
    assert cost_with_ammo > cost_no_ammo


def test_doom_ic_deadly_corridor_stall():
    """Test stall penalty in Deadly Corridor IC."""
    info = {
        "health": 100,
        "prev_health": 100,
        "ammo": 50,
        "prev_ammo": 50,
        "damage_taken": 0,
        "ammo_used": 0,
        "frame_delta": 0.01  # Low movement
    }
    
    frame_delta = 0.01
    enemy_center_logit = 0.5
    
    cost_stall = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit
    )
    
    # Test with high movement
    frame_delta_high = 0.1
    cost_moving = doom_ic_deadly_corridor(
        info, frame_delta_high, enemy_center_logit
    )
    
    # Cost should be higher when stalling
    assert cost_stall > cost_moving


def test_doom_ic_deadly_corridor_aim():
    """Test aim bonus in Deadly Corridor IC."""
    info = {
        "health": 100,
        "prev_health": 100,
        "ammo": 50,
        "prev_ammo": 50,
        "damage_taken": 0,
        "ammo_used": 0,
        "frame_delta": 0.05
    }
    
    frame_delta = 0.05
    
    # Test with good aim (high enemy logit)
    enemy_center_logit_good = 0.9
    cost_good_aim = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit_good
    )
    
    # Test with poor aim (low enemy logit)
    enemy_center_logit_poor = 0.1
    cost_poor_aim = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit_poor
    )
    
    # Cost should be lower with good aim (due to negative weight)
    assert cost_good_aim < cost_poor_aim


def test_doom_ic_deadly_corridor_weights():
    """Test custom weights in Deadly Corridor IC."""
    info = {
        "health": 100,
        "prev_health": 100,
        "ammo": 50,
        "prev_ammo": 50,
        "damage_taken": 10,
        "ammo_used": 5,
        "frame_delta": 0.01
    }
    
    frame_delta = 0.01
    enemy_center_logit = 0.5
    
    # Test with default weights
    cost_default = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit
    )
    
    # Test with higher damage weight
    cost_high_damage = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit, w_damage=10.0
    )
    
    # Cost should be higher with higher damage weight
    assert cost_high_damage > cost_default


def test_doom_ic_deadly_corridor_edge_cases():
    """Test edge cases in Deadly Corridor IC."""
    info = {
        "health": 100,
        "prev_health": 100,
        "ammo": 50,
        "prev_ammo": 50,
        "damage_taken": 0,
        "ammo_used": 0,
        "frame_delta": 0.05
    }
    
    frame_delta = 0.05
    
    # Test with extreme enemy logits
    cost_no_enemy = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit=0.0
    )
    cost_enemy_present = doom_ic_deadly_corridor(
        info, frame_delta, enemy_center_logit=1.0
    )
    
    assert isinstance(cost_no_enemy, float)
    assert isinstance(cost_enemy_present, float)
    # Costs can be negative due to aim bonus, but should be finite
    assert not np.isnan(cost_no_enemy) and not np.isinf(cost_no_enemy)
    assert not np.isnan(cost_enemy_present) and not np.isinf(cost_enemy_present)
