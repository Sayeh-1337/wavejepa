"""Metrics tracking and logging utilities."""

import csv
import json
import logging
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

import numpy as np


logger = logging.getLogger(__name__)


class EMATracker:
    """Exponential Moving Average tracker for metrics."""

    def __init__(self, alpha: float = 0.1) -> None:
        """Initialize EMA tracker.
        
        Args:
            alpha: Smoothing factor (0 < alpha <= 1)
        """
        self.alpha = alpha
        self.value: Optional[float] = None

    def update(self, new_value: float) -> float:
        """Update EMA with new value.
        
        Args:
            new_value: New value to incorporate
            
        Returns:
            Updated EMA value
        """
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value

    def get(self) -> Optional[float]:
        """Get current EMA value."""
        return self.value

    def reset(self) -> None:
        """Reset EMA to None."""
        self.value = None


class WindowTracker:
    """Sliding window tracker for metrics."""

    def __init__(self, window_size: int = 100) -> None:
        """Initialize window tracker.
        
        Args:
            window_size: Size of sliding window
        """
        self.window_size = window_size
        self.values: deque = deque(maxlen=window_size)

    def update(self, new_value: float) -> None:
        """Add new value to window.
        
        Args:
            new_value: New value to add
        """
        self.values.append(new_value)

    def mean(self) -> float:
        """Get mean of values in window."""
        return np.mean(self.values) if self.values else 0.0

    def std(self) -> float:
        """Get standard deviation of values in window."""
        return np.std(self.values) if len(self.values) > 1 else 0.0

    def min(self) -> float:
        """Get minimum value in window."""
        return np.min(self.values) if self.values else 0.0

    def max(self) -> float:
        """Get maximum value in window."""
        return np.max(self.values) if self.values else 0.0

    def size(self) -> int:
        """Get current window size."""
        return len(self.values)

    def is_full(self) -> bool:
        """Check if window is full."""
        return len(self.values) == self.window_size


class MetricsTracker:
    """Comprehensive metrics tracking system."""

    def __init__(
        self,
        window_size: int = 100,
        ema_alpha: float = 0.1,
        log_level: int = logging.INFO,
    ) -> None:
        """Initialize metrics tracker.
        
        Args:
            window_size: Size of sliding windows for metrics
            ema_alpha: Smoothing factor for EMA tracking
            log_level: Logging level for metrics
        """
        self.window_size = window_size
        self.ema_alpha = ema_alpha
        
        # Storage for all metrics
        self.episode_metrics: List[Dict[str, Any]] = []
        self.step_metrics: List[Dict[str, Any]] = []
        
        # Real-time tracking
        self.ema_trackers: Dict[str, EMATracker] = {}
        self.window_trackers: Dict[str, WindowTracker] = {}
        
        # Timing
        self.start_time = time.time()
        self.last_log_time = time.time()
        
        # Configure logging
        logging.basicConfig(level=log_level)

    def log_step(self, metrics: Dict[str, Any]) -> None:
        """Log step-level metrics.
        
        Args:
            metrics: Dictionary of step metrics
        """
        # Add timestamp
        step_data = {
            "timestamp": time.time(),
            "time_since_start": time.time() - self.start_time,
            **metrics,
        }
        
        self.step_metrics.append(step_data)
        
        # Update trackers for numeric metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self._update_trackers(key, float(value))

    def log_episode(self, metrics: Dict[str, Any]) -> None:
        """Log episode-level metrics.
        
        Args:
            metrics: Dictionary of episode metrics
        """
        # Add timestamp and episode info
        episode_data = {
            "timestamp": time.time(),
            "time_since_start": time.time() - self.start_time,
            **metrics,
        }
        
        self.episode_metrics.append(episode_data)
        
        # Update trackers for numeric metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self._update_trackers(f"episode_{key}", float(value))
        
        # Log episode summary
        episode_num = metrics.get("episode", len(self.episode_metrics))
        logger.info(f"Episode {episode_num} metrics: {self._format_metrics(metrics)}")

    def _update_trackers(self, key: str, value: float) -> None:
        """Update EMA and window trackers.
        
        Args:
            key: Metric key
            value: Metric value
        """
        # EMA tracker
        if key not in self.ema_trackers:
            self.ema_trackers[key] = EMATracker(self.ema_alpha)
        self.ema_trackers[key].update(value)
        
        # Window tracker
        if key not in self.window_trackers:
            self.window_trackers[key] = WindowTracker(self.window_size)
        self.window_trackers[key].update(value)

    def _format_metrics(self, metrics: Dict[str, Any]) -> str:
        """Format metrics for logging.
        
        Args:
            metrics: Metrics dictionary
            
        Returns:
            Formatted string
        """
        formatted = []
        for key, value in metrics.items():
            if isinstance(value, float):
                formatted.append(f"{key}={value:.3f}")
            elif isinstance(value, int):
                formatted.append(f"{key}={value}")
            else:
                formatted.append(f"{key}={value}")
        return ", ".join(formatted)

    def get_summary(self, window_only: bool = True) -> Dict[str, Any]:
        """Get summary statistics.
        
        Args:
            window_only: Whether to use only windowed statistics
            
        Returns:
            Summary statistics dictionary
        """
        summary = {
            "num_episodes": len(self.episode_metrics),
            "num_steps": len(self.step_metrics),
            "training_time": time.time() - self.start_time,
        }
        
        if window_only:
            # Use window trackers for recent performance
            for key, tracker in self.window_trackers.items():
                if tracker.size() > 0:
                    summary[f"{key}_mean"] = tracker.mean()
                    summary[f"{key}_std"] = tracker.std()
                    summary[f"{key}_min"] = tracker.min()
                    summary[f"{key}_max"] = tracker.max()
        else:
            # Use EMA trackers for overall performance
            for key, tracker in self.ema_trackers.items():
                value = tracker.get()
                if value is not None:
                    summary[f"{key}_ema"] = value
        
        return summary

    def get_recent_performance(self, metric_key: str, episodes: int = 10) -> Dict[str, float]:
        """Get recent performance for a specific metric.
        
        Args:
            metric_key: Key of the metric to analyze
            episodes: Number of recent episodes to consider
            
        Returns:
            Recent performance statistics
        """
        if not self.episode_metrics:
            return {}
        
        # Get recent episodes
        recent_episodes = self.episode_metrics[-episodes:]
        
        # Extract metric values
        values = []
        for episode in recent_episodes:
            if metric_key in episode:
                values.append(episode[metric_key])
        
        if not values:
            return {}
        
        values = np.array(values)
        
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "trend": self._calculate_trend(values),
            "num_episodes": len(values),
        }

    def _calculate_trend(self, values: np.ndarray) -> str:
        """Calculate trend direction for values.
        
        Args:
            values: Array of values
            
        Returns:
            Trend direction ("improving", "declining", "stable")
        """
        if len(values) < 3:
            return "stable"
        
        # Simple linear regression slope
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]
        
        if slope > 0.01:
            return "improving"
        elif slope < -0.01:
            return "declining"
        else:
            return "stable"

    def save_to_csv(self, filepath: str) -> None:
        """Save episode metrics to CSV file.
        
        Args:
            filepath: Path to output CSV file
        """
        if not self.episode_metrics:
            logger.warning("No episode metrics to save")
            return
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Get all possible columns
        all_keys = set()
        for episode in self.episode_metrics:
            all_keys.update(episode.keys())
        
        # Write CSV
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=sorted(all_keys))
            writer.writeheader()
            writer.writerows(self.episode_metrics)
        
        logger.info(f"Episode metrics saved to {filepath}")

    def save_to_json(self, filepath: str) -> None:
        """Save all metrics to JSON file.
        
        Args:
            filepath: Path to output JSON file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "episode_metrics": self.episode_metrics,
            "step_metrics": self.step_metrics,
            "summary": self.get_summary(),
            "tracking_info": {
                "window_size": self.window_size,
                "ema_alpha": self.ema_alpha,
                "start_time": self.start_time,
                "save_time": time.time(),
            },
        }
        
        with open(filepath, 'w', encoding='utf-8') as jsonfile:
            json.dump(data, jsonfile, indent=2, default=str)
        
        logger.info(f"All metrics saved to {filepath}")

    def load_from_json(self, filepath: str) -> None:
        """Load metrics from JSON file.
        
        Args:
            filepath: Path to input JSON file
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Metrics file not found: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as jsonfile:
            data = json.load(jsonfile)
        
        self.episode_metrics = data.get("episode_metrics", [])
        self.step_metrics = data.get("step_metrics", [])
        
        # Reconstruct trackers
        self.ema_trackers.clear()
        self.window_trackers.clear()
        
        # Re-populate trackers from loaded data
        for episode in self.episode_metrics:
            for key, value in episode.items():
                if isinstance(value, (int, float)):
                    self._update_trackers(f"episode_{key}", float(value))
        
        logger.info(f"Metrics loaded from {filepath}")

    def plot_metrics(
        self, 
        metrics: List[str], 
        output_path: Optional[str] = None,
        show: bool = True
    ) -> None:
        """Plot metrics over time.
        
        Args:
            metrics: List of metric names to plot
            output_path: Path to save plot (optional)
            show: Whether to display plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.error("Matplotlib not available for plotting")
            return
        
        if not self.episode_metrics:
            logger.warning("No episode metrics to plot")
            return
        
        # Extract data
        episodes = []
        metric_data = {metric: [] for metric in metrics}
        
        for episode_data in self.episode_metrics:
            episode_num = episode_data.get("episode", len(episodes))
            episodes.append(episode_num)
            
            for metric in metrics:
                value = episode_data.get(metric, np.nan)
                metric_data[metric].append(value)
        
        # Create plot
        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 2 * len(metrics)))
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            axes[i].plot(episodes, metric_data[metric], label=metric)
            axes[i].set_xlabel("Episode")
            axes[i].set_ylabel(metric)
            axes[i].set_title(f"{metric} over Episodes")
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Plot saved to {output_path}")
        
        if show:
            plt.show()

    def reset(self) -> None:
        """Reset all metrics and trackers."""
        self.episode_metrics.clear()
        self.step_metrics.clear()
        self.ema_trackers.clear()
        self.window_trackers.clear()
        self.start_time = time.time()
        self.last_log_time = time.time()
        
        logger.info("Metrics tracker reset")

    def __len__(self) -> int:
        """Get number of recorded episodes."""
        return len(self.episode_metrics)
