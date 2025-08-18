"""Adaptive configurator for dynamic parameter adjustment."""

import torch
import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ConfiguratorState:
    """State for the adaptive configurator."""
    performance_history: list = None
    current_phase: str = "exploration"
    adaptation_count: int = 0
    
    def __post_init__(self):
        if self.performance_history is None:
            self.performance_history = []


class AdaptiveConfigurator:
    """Adaptive configurator that adjusts parameters based on performance."""
    
    def __init__(self, initial_config: Dict[str, Any]):
        self.config = initial_config.copy()
        self.state = ConfiguratorState()
        self.adaptation_threshold = 0.1
        self.max_adaptations = 10
        
    def update_performance(self, metrics: Dict[str, float]) -> None:
        """Update performance metrics and potentially adapt configuration."""
        self.state.performance_history.append(metrics)
        
        if len(self.state.performance_history) >= 10:
            self._evaluate_and_adapt()
    
    def _evaluate_and_adapt(self) -> None:
        """Evaluate recent performance and adapt configuration if needed."""
        if self.state.adaptation_count >= self.max_adaptations:
            return
            
        recent_metrics = self.state.performance_history[-10:]
        
        # Calculate performance trend
        avg_reward = np.mean([m.get('episode_reward', 0) for m in recent_metrics])
        avg_success = np.mean([m.get('success_rate', 0) for m in recent_metrics])
        
        # Simple adaptation logic
        if avg_reward < self.adaptation_threshold and avg_success < 0.1:
            self._adapt_for_exploration()
        elif avg_success > 0.5:
            self._adapt_for_exploitation()
    
    def _adapt_for_exploration(self) -> None:
        """Adapt configuration for better exploration."""
        self.config['intrinsic_cost']['w_exploration'] *= 1.2
        self.config['training']['learning_rate'] *= 0.95
        self.config['planner']['cem_iters'] = min(20, self.config['planner']['cem_iters'] + 2)
        self.state.adaptation_count += 1
        self.state.current_phase = "exploration"
        
    def _adapt_for_exploitation(self) -> None:
        """Adapt configuration for better exploitation."""
        self.config['intrinsic_cost']['w_exploration'] *= 0.9
        self.config['training']['learning_rate'] *= 1.05
        self.config['planner']['cem_iters'] = max(5, self.config['planner']['cem_iters'] - 1)
        self.state.adaptation_count += 1
        self.state.current_phase = "exploitation"
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration."""
        return self.config.copy()
    
    def get_state(self) -> Dict[str, Any]:
        """Get current configurator state."""
        return {
            'adaptation_count': self.state.adaptation_count,
            'current_phase': self.state.current_phase,
            'performance_history_length': len(self.state.performance_history)
        }
