"""Macro actions implementation using Command pattern."""

import logging
from typing import Dict, Any, List
import random

import torch

from wavejepa.domain.interfaces import MacroAction, ActionSequence

logger = logging.getLogger(__name__)


class StrafeLeftFireMacro(MacroAction):
    """Macro action for strafing left while firing."""
    
    def __init__(self, duration: int = 5):
        """Initialize strafe left fire macro.
        
        Args:
            duration: Duration of the macro action
        """
        self.duration = duration
    
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro can be executed."""
        # Can execute if we have ammo and are not at very low health
        ammo = state.get("ammo", 50)
        health = state.get("health", 100)
        return ammo > 5 and health > 20
    
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of actions
        """
        actions = []
        for _ in range(self.duration):
            # Strafe left (MOVE_LEFT) + attack (ATTACK)
            action = torch.tensor([1, 0, 0, 0, 0, 0, 1, 0])  # MOVE_LEFT + ATTACK
            actions.append(action)
        
        return torch.stack(actions).tolist()


class StrafeRightFireMacro(MacroAction):
    """Macro action for strafing right while firing."""
    
    def __init__(self, duration: int = 5):
        """Initialize strafe right fire macro.
        
        Args:
            duration: Duration of the macro action
        """
        self.duration = duration
    
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro can be executed."""
        # Can execute if we have ammo and are not at very low health
        ammo = state.get("ammo", 50)
        health = state.get("health", 100)
        return ammo > 5 and health > 20
    
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of actions
        """
        actions = []
        for _ in range(self.duration):
            # Strafe right (MOVE_RIGHT) + attack (ATTACK)
            action = torch.tensor([0, 1, 0, 0, 0, 0, 1, 0])  # MOVE_RIGHT + ATTACK
            actions.append(action)
        
        return torch.stack(actions).tolist()


class PeekAndFireMacro(MacroAction):
    """Macro action for peeking and firing."""
    
    def __init__(self, peek_duration: int = 2, fire_duration: int = 3):
        """Initialize peek and fire macro.
        
        Args:
            peek_duration: Duration of peek phase
            fire_duration: Duration of fire phase
        """
        self.peek_duration = peek_duration
        self.fire_duration = fire_duration
    
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro can be executed."""
        # Can execute if we have ammo
        ammo = state.get("ammo", 50)
        return ammo > 3
    
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of actions
        """
        actions = []
        
        # Peek phase: move forward
        for _ in range(self.peek_duration):
            action = torch.tensor([0, 0, 1, 0, 0, 0, 0, 0])  # MOVE_FORWARD
            actions.append(action)
        
        # Fire phase: attack
        for _ in range(self.fire_duration):
            action = torch.tensor([0, 0, 0, 0, 0, 0, 1, 0])  # ATTACK
            actions.append(action)
        
        return torch.stack(actions).tolist()


class ReloadAndEvadeMacro(MacroAction):
    """Macro action for reloading and evading."""
    
    def __init__(self, reload_duration: int = 3, evade_duration: int = 4):
        """Initialize reload and evade macro.
        
        Args:
            reload_duration: Duration of reload phase
            evade_duration: Duration of evade phase
        """
        self.reload_duration = reload_duration
        self.evade_duration = evade_duration
    
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro can be executed."""
        # Can execute if ammo is low or health is low
        ammo = state.get("ammo", 50)
        health = state.get("health", 100)
        return ammo < 10 or health < 30
    
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of actions
        """
        actions = []
        
        # Reload phase: use (reload)
        for _ in range(self.reload_duration):
            action = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1])  # USE
            actions.append(action)
        
        # Evade phase: move backward
        for _ in range(self.evade_duration):
            action = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0])  # MOVE_BACKWARD
            actions.append(action)
        
        return torch.stack(actions).tolist()


class ForwardAdvanceMacro(MacroAction):
    """Macro action for advancing forward."""
    
    def __init__(self, duration: int = 6):
        """Initialize forward advance macro.
        
        Args:
            duration: Duration of the macro action
        """
        self.duration = duration
    
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro can be executed."""
        # Can execute if health is reasonable
        health = state.get("health", 100)
        return health > 15
    
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of actions
        """
        actions = []
        for _ in range(self.duration):
            # Move forward
            action = torch.tensor([0, 0, 1, 0, 0, 0, 0, 0])  # MOVE_FORWARD
            actions.append(action)
        
        return torch.stack(actions).tolist()


class CoverToCoverMacro(MacroAction):
    """Macro action for moving from cover to cover."""
    
    def __init__(self, direction: str = "left"):
        """Initialize cover to cover macro.
        
        Args:
            direction: Direction to move ("left" or "right")
        """
        self.direction = direction
    
    def can_execute(self, state: Dict[str, Any]) -> bool:
        """Check if this macro can be executed."""
        # Can execute if health is low or under fire
        health = state.get("health", 100)
        return health < 50
    
    def execute(self, state: Dict[str, Any]) -> ActionSequence:
        """Execute the macro action.
        
        Args:
            state: Current agent state
            
        Returns:
            Sequence of actions
        """
        actions = []
        
        # Quick movement in specified direction
        if self.direction == "left":
            for _ in range(3):
                action = torch.tensor([1, 0, 0, 0, 0, 0, 0, 0])  # MOVE_LEFT
                actions.append(action)
        else:  # right
            for _ in range(3):
                action = torch.tensor([0, 1, 0, 0, 0, 0, 0, 0])  # MOVE_RIGHT
                actions.append(action)
        
        return torch.stack(actions).tolist()


class MacroActionFactory:
    """Factory for creating macro actions."""
    
    @staticmethod
    def create_default_macro_actions() -> List[MacroAction]:
        """Create default set of macro actions.
        
        Returns:
            List of macro actions
        """
        return [
            StrafeLeftFireMacro(duration=5),
            StrafeRightFireMacro(duration=5),
            PeekAndFireMacro(peek_duration=2, fire_duration=3),
            ReloadAndEvadeMacro(reload_duration=3, evade_duration=4),
            ForwardAdvanceMacro(duration=6),
            CoverToCoverMacro(direction="left"),
            CoverToCoverMacro(direction="right")
        ]
    
    @staticmethod
    def create_aggressive_macro_actions() -> List[MacroAction]:
        """Create aggressive set of macro actions.
        
        Returns:
            List of aggressive macro actions
        """
        return [
            StrafeLeftFireMacro(duration=8),
            StrafeRightFireMacro(duration=8),
            PeekAndFireMacro(peek_duration=1, fire_duration=5),
            ForwardAdvanceMacro(duration=10)
        ]
    
    @staticmethod
    def create_defensive_macro_actions() -> List[MacroAction]:
        """Create defensive set of macro actions.
        
        Returns:
            List of defensive macro actions
        """
        return [
            ReloadAndEvadeMacro(reload_duration=5, evade_duration=6),
            CoverToCoverMacro(direction="left"),
            CoverToCoverMacro(direction="right"),
            PeekAndFireMacro(peek_duration=3, fire_duration=2)
        ]
    
    @staticmethod
    def create_from_config(config: Dict[str, Any]) -> List[MacroAction]:
        """Create macro actions from configuration.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            List of macro actions
        """
        macro_actions = []
        
        for macro_config in config.get("macro_actions", []):
            macro_type = macro_config.get("type")
            
            if macro_type == "strafe_left_fire":
                macro = StrafeLeftFireMacro(
                    duration=macro_config.get("duration", 5)
                )
            elif macro_type == "strafe_right_fire":
                macro = StrafeRightFireMacro(
                    duration=macro_config.get("duration", 5)
                )
            elif macro_type == "peek_and_fire":
                macro = PeekAndFireMacro(
                    peek_duration=macro_config.get("peek_duration", 2),
                    fire_duration=macro_config.get("fire_duration", 3)
                )
            elif macro_type == "reload_and_evade":
                macro = ReloadAndEvadeMacro(
                    reload_duration=macro_config.get("reload_duration", 3),
                    evade_duration=macro_config.get("evade_duration", 4)
                )
            elif macro_type == "forward_advance":
                macro = ForwardAdvanceMacro(
                    duration=macro_config.get("duration", 6)
                )
            elif macro_type == "cover_to_cover":
                macro = CoverToCoverMacro(
                    direction=macro_config.get("direction", "left")
                )
            else:
                logger.warning(f"Unknown macro action type: {macro_type}")
                continue
            
            macro_actions.append(macro)
        
        return macro_actions
