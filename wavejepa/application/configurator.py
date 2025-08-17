"""Adaptive configurator for dynamic parameter adjustment."""

import logging
import math
from typing import Dict, Any, List, Optional

from wavejepa.config.schemas import ConfiguratorConfig
from wavejepa.domain.interfaces import Configurator
from wavejepa.application.metrics import WindowTracker


logger = logging.getLogger(__name__)


class AdaptiveConfigurator(Configurator):
    """Configurator that adapts planning parameters based on performance."""

    def __init__(
        self,
        config: ConfiguratorConfig,
        initial_horizon: int = 10,
        initial_candidates: int = 100,
    ) -> None:
        """Initialize adaptive configurator.
        
        Args:
            config: Configurator configuration
            initial_horizon: Initial planning horizon
            initial_candidates: Initial number of planning candidates
        """
        self.config = config
        self.current_horizon = initial_horizon
        self.current_candidates = initial_candidates
        
        # Performance tracking
        self.performance_tracker = WindowTracker(config.performance_window)
        self.horizon_history: List[int] = []
        self.candidates_history: List[int] = []
        
        # Adaptation state
        self.last_adaptation_episode = 0
        self.adaptation_streak = 0  # Consecutive adaptations in same direction
        
        logger.info(
            f"Adaptive configurator initialized: "
            f"horizon={initial_horizon}, candidates={initial_candidates}"
        )

    def update_horizon(self, episode: int, performance: float) -> int:
        """Update planning horizon based on performance.
        
        Args:
            episode: Current episode number
            performance: Performance metric (higher is better)
            
        Returns:
            Updated planning horizon
        """
        if not self.config.adapt_horizon:
            return self.current_horizon
        
        # Track performance
        self.performance_tracker.update(performance)
        
        # Only adapt after sufficient episodes
        if self.performance_tracker.size() < self.config.performance_window // 2:
            return self.current_horizon
        
        # Calculate performance trend
        recent_performance = self.performance_tracker.mean()
        performance_std = self.performance_tracker.std()
        
        # Determine if we should adapt
        should_adapt = False
        adaptation_direction = 0  # -1 = decrease, 0 = no change, 1 = increase
        
        if performance_std > 0:  # Avoid division by zero
            # Normalize performance improvement threshold
            improvement_threshold = self.config.performance_threshold * performance_std
            
            if recent_performance > improvement_threshold:
                # Performance is good, try increasing horizon for better long-term planning
                if self.current_horizon < self.config.max_horizon:
                    should_adapt = True
                    adaptation_direction = 1
            elif recent_performance < -improvement_threshold:
                # Performance is poor, try decreasing horizon for faster adaptation
                if self.current_horizon > self.config.min_horizon:
                    should_adapt = True
                    adaptation_direction = -1
        
        # Apply adaptation with hysteresis
        if should_adapt:
            old_horizon = self.current_horizon
            
            if adaptation_direction > 0:
                # Increase horizon
                increase_factor = 1 + self.config.horizon_adaptation_rate
                new_horizon = min(
                    self.config.max_horizon,
                    int(self.current_horizon * increase_factor)
                )
            else:
                # Decrease horizon
                decrease_factor = 1 - self.config.horizon_adaptation_rate
                new_horizon = max(
                    self.config.min_horizon,
                    int(self.current_horizon * decrease_factor)
                )
            
            self.current_horizon = new_horizon
            self.horizon_history.append(new_horizon)
            self.last_adaptation_episode = episode
            
            # Track adaptation streaks for stability
            if (len(self.horizon_history) > 1 and 
                ((new_horizon > old_horizon and self.adaptation_streak > 0) or
                 (new_horizon < old_horizon and self.adaptation_streak < 0))):
                self.adaptation_streak += adaptation_direction
            else:
                self.adaptation_streak = adaptation_direction
            
            logger.debug(
                f"Episode {episode}: Horizon adapted {old_horizon} -> {new_horizon} "
                f"(performance={recent_performance:.3f}, streak={self.adaptation_streak})"
            )
        
        return self.current_horizon

    def update_candidates(self, episode: int, performance: float) -> int:
        """Update number of planning candidates based on performance.
        
        Args:
            episode: Current episode number
            performance: Performance metric (higher is better)
            
        Returns:
            Updated number of candidates
        """
        if not self.config.adapt_candidates:
            return self.current_candidates
        
        # Use the same performance tracker as horizon adaptation
        if self.performance_tracker.size() < self.config.performance_window // 2:
            return self.current_candidates
        
        recent_performance = self.performance_tracker.mean()
        performance_std = self.performance_tracker.std()
        
        # Determine adaptation
        should_adapt = False
        adaptation_direction = 0
        
        if performance_std > 0:
            improvement_threshold = self.config.performance_threshold * performance_std
            
            if recent_performance < -improvement_threshold:
                # Poor performance, try more candidates for better exploration
                if self.current_candidates < self.config.max_candidates:
                    should_adapt = True
                    adaptation_direction = 1
            elif recent_performance > improvement_threshold:
                # Good performance, try fewer candidates for efficiency
                if self.current_candidates > self.config.min_candidates:
                    should_adapt = True
                    adaptation_direction = -1
        
        # Apply adaptation
        if should_adapt:
            old_candidates = self.current_candidates
            
            if adaptation_direction > 0:
                # Increase candidates
                increase_factor = 1 + self.config.candidate_adaptation_rate
                new_candidates = min(
                    self.config.max_candidates,
                    int(self.current_candidates * increase_factor)
                )
            else:
                # Decrease candidates
                decrease_factor = 1 - self.config.candidate_adaptation_rate
                new_candidates = max(
                    self.config.min_candidates,
                    int(self.current_candidates * decrease_factor)
                )
            
            self.current_candidates = new_candidates
            self.candidates_history.append(new_candidates)
            
            logger.debug(
                f"Episode {episode}: Candidates adapted {old_candidates} -> {new_candidates} "
                f"(performance={recent_performance:.3f})"
            )
        
        return self.current_candidates

    def get_current_params(self) -> Dict[str, int]:
        """Get current planning parameters.
        
        Returns:
            Dictionary with current horizon and candidates
        """
        return {
            "horizon": self.current_horizon,
            "candidates": self.current_candidates,
        }

    def get_adaptation_stats(self) -> Dict[str, Any]:
        """Get adaptation statistics.
        
        Returns:
            Dictionary with adaptation statistics
        """
        return {
            "current_horizon": self.current_horizon,
            "current_candidates": self.current_candidates,
            "horizon_adaptations": len(self.horizon_history),
            "candidate_adaptations": len(self.candidates_history),
            "adaptation_streak": self.adaptation_streak,
            "last_adaptation_episode": self.last_adaptation_episode,
            "performance_window_size": self.performance_tracker.size(),
            "performance_mean": self.performance_tracker.mean(),
            "performance_std": self.performance_tracker.std(),
        }

    def reset(self) -> None:
        """Reset configurator to initial state."""
        initial_horizon = self.horizon_history[0] if self.horizon_history else self.current_horizon
        initial_candidates = self.candidates_history[0] if self.candidates_history else self.current_candidates
        
        self.current_horizon = initial_horizon
        self.current_candidates = initial_candidates
        self.performance_tracker = WindowTracker(self.config.performance_window)
        self.horizon_history.clear()
        self.candidates_history.clear()
        self.last_adaptation_episode = 0
        self.adaptation_streak = 0
        
        logger.info("Configurator reset to initial state")


class ScheduledConfigurator(Configurator):
    """Configurator that follows predefined schedules."""

    def __init__(
        self,
        horizon_schedule: Optional[Dict[int, int]] = None,
        candidates_schedule: Optional[Dict[int, int]] = None,
        default_horizon: int = 10,
        default_candidates: int = 100,
    ) -> None:
        """Initialize scheduled configurator.
        
        Args:
            horizon_schedule: Episode -> horizon mapping
            candidates_schedule: Episode -> candidates mapping
            default_horizon: Default planning horizon
            default_candidates: Default number of candidates
        """
        self.horizon_schedule = horizon_schedule or {}
        self.candidates_schedule = candidates_schedule or {}
        self.default_horizon = default_horizon
        self.default_candidates = default_candidates
        
        logger.info(
            f"Scheduled configurator initialized: "
            f"horizon={default_horizon}, candidates={default_candidates}"
        )

    def update_horizon(self, episode: int, performance: float) -> int:
        """Update horizon according to schedule.
        
        Args:
            episode: Current episode number
            performance: Performance metric (unused)
            
        Returns:
            Scheduled horizon for this episode
        """
        return self.horizon_schedule.get(episode, self.default_horizon)

    def update_candidates(self, episode: int, performance: float) -> int:
        """Update candidates according to schedule.
        
        Args:
            episode: Current episode number
            performance: Performance metric (unused)
            
        Returns:
            Scheduled number of candidates for this episode
        """
        return self.candidates_schedule.get(episode, self.default_candidates)


class LinearConfigurator(Configurator):
    """Configurator that linearly changes parameters over time."""

    def __init__(
        self,
        initial_horizon: int = 5,
        final_horizon: int = 20,
        initial_candidates: int = 50,
        final_candidates: int = 200,
        transition_episodes: int = 1000,
    ) -> None:
        """Initialize linear configurator.
        
        Args:
            initial_horizon: Starting planning horizon
            final_horizon: Final planning horizon
            initial_candidates: Starting number of candidates
            final_candidates: Final number of candidates
            transition_episodes: Episodes over which to transition
        """
        self.initial_horizon = initial_horizon
        self.final_horizon = final_horizon
        self.initial_candidates = initial_candidates
        self.final_candidates = final_candidates
        self.transition_episodes = transition_episodes
        
        logger.info(
            f"Linear configurator initialized: "
            f"horizon {initial_horizon}->{final_horizon}, "
            f"candidates {initial_candidates}->{final_candidates} "
            f"over {transition_episodes} episodes"
        )

    def update_horizon(self, episode: int, performance: float) -> int:
        """Update horizon with linear interpolation.
        
        Args:
            episode: Current episode number
            performance: Performance metric (unused)
            
        Returns:
            Linearly interpolated horizon
        """
        if episode >= self.transition_episodes:
            return self.final_horizon
        
        progress = episode / self.transition_episodes
        horizon = self.initial_horizon + progress * (self.final_horizon - self.initial_horizon)
        return int(horizon)

    def update_candidates(self, episode: int, performance: float) -> int:
        """Update candidates with linear interpolation.
        
        Args:
            episode: Current episode number
            performance: Performance metric (unused)
            
        Returns:
            Linearly interpolated number of candidates
        """
        if episode >= self.transition_episodes:
            return self.final_candidates
        
        progress = episode / self.transition_episodes
        candidates = self.initial_candidates + progress * (self.final_candidates - self.initial_candidates)
        return int(candidates)


def create_configurator(
    config: ConfiguratorConfig,
    configurator_type: str = "adaptive",
    **kwargs
) -> Configurator:
    """Factory function to create configurators.
    
    Args:
        config: Configurator configuration
        configurator_type: Type of configurator ("adaptive", "scheduled", "linear")
        **kwargs: Additional arguments for specific configurator types
        
    Returns:
        Created configurator instance
        
    Raises:
        ValueError: If configurator_type is not supported
    """
    if configurator_type == "adaptive":
        return AdaptiveConfigurator(
            config,
            kwargs.get("initial_horizon", 10),
            kwargs.get("initial_candidates", 100),
        )
    elif configurator_type == "scheduled":
        return ScheduledConfigurator(
            kwargs.get("horizon_schedule"),
            kwargs.get("candidates_schedule"),
            kwargs.get("default_horizon", 10),
            kwargs.get("default_candidates", 100),
        )
    elif configurator_type == "linear":
        return LinearConfigurator(
            kwargs.get("initial_horizon", 5),
            kwargs.get("final_horizon", 20),
            kwargs.get("initial_candidates", 50),
            kwargs.get("final_candidates", 200),
            kwargs.get("transition_episodes", 1000),
        )
    else:
        raise ValueError(f"Unknown configurator type: {configurator_type}")

