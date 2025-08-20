"""Metric aggregation and logging for WaveJEPA training pipeline."""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
import numpy as np
from collections import defaultdict, deque
import threading
from datetime import datetime

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


@dataclass
class MetricEntry:
    """A single metric entry."""
    timestamp: float
    step: int
    phase: str
    metrics: Dict[str, float]
    metadata: Optional[Dict[str, Any]] = None


class MetricsLogger:
    """Handles metric logging and aggregation for WaveJEPA training."""
    
    def __init__(
        self,
        log_dir: str,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        wandb_run_name: Optional[str] = None
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Log files
        self.train_log_path = self.log_dir / "train.jsonl"
        self.eval_log_path = self.log_dir / "eval.jsonl"
        self.events_log_path = self.log_dir / "events.jsonl"
        
        # Metric tracking
        self.metrics_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self.current_metrics: Dict[str, float] = {}
        self.phase_metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Weights & Biases integration
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=wandb_project or "wavejepa",
                name=wandb_run_name or f"run_{int(time.time())}",
                config={}
            )
    
    def log_metrics(
        self,
        step: int,
        phase: str,
        metrics: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log metrics for a training step.
        
        Args:
            step: Training step
            phase: Training phase (A, B, C, D)
            metrics: Dictionary of metrics
            metadata: Optional metadata
        """
        with self._lock:
            entry = MetricEntry(
                timestamp=time.time(),
                step=step,
                phase=phase,
                metrics=metrics.copy(),
                metadata=metadata
            )
            
            # Write to JSONL file
            with open(self.train_log_path, 'a') as f:
                f.write(json.dumps(asdict(entry)) + '\n')
            
            # Update current metrics
            self.current_metrics.update(metrics)
            
            # Update history
            for key, value in metrics.items():
                self.metrics_history[key].append(value)
                self.phase_metrics[phase][key].append(value)
            
            # Log to W&B if enabled
            if self.use_wandb:
                wandb_metrics = {f"{phase}/{k}": v for k, v in metrics.items()}
                wandb_metrics["step"] = step
                wandb.log(wandb_metrics)
    
    def log_eval_metrics(
        self,
        step: int,
        phase: str,
        scenario: str,
        metrics: Dict[str, float],
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log evaluation metrics.
        
        Args:
            step: Training step
            phase: Training phase
            scenario: Evaluation scenario name
            metrics: Dictionary of evaluation metrics
            metadata: Optional metadata
        """
        with self._lock:
            entry = MetricEntry(
                timestamp=time.time(),
                step=step,
                phase=phase,
                metrics=metrics.copy(),
                metadata={"scenario": scenario, **(metadata or {})}
            )
            
            # Write to eval JSONL file
            with open(self.eval_log_path, 'a') as f:
                f.write(json.dumps(asdict(entry)) + '\n')
            
            # Log to W&B if enabled
            if self.use_wandb:
                wandb_metrics = {f"eval/{scenario}/{k}": v for k, v in metrics.items()}
                wandb_metrics["step"] = step
                wandb.log(wandb_metrics)
    
    def log_event(
        self,
        event_type: str,
        event_data: Dict[str, Any],
        step: Optional[int] = None,
        phase: Optional[str] = None
    ) -> None:
        """Log an event (FSM transitions, etc.).
        
        Args:
            event_type: Type of event
            event_data: Event data
            step: Optional training step
            phase: Optional training phase
        """
        with self._lock:
            entry = {
                "timestamp": time.time(),
                "event_type": event_type,
                "event_data": event_data,
                "step": step,
                "phase": phase
            }
            
            # Write to events JSONL file
            with open(self.events_log_path, 'a') as f:
                f.write(json.dumps(entry) + '\n')
    
    def get_metric_stats(
        self,
        metric_name: str,
        window: Optional[int] = None,
        phase: Optional[str] = None
    ) -> Dict[str, float]:
        """Get statistics for a metric.
        
        Args:
            metric_name: Name of the metric
            window: Number of recent values to consider (None for all)
            phase: Optional phase filter
            
        Returns:
            Dictionary with mean, std, min, max, current
        """
        with self._lock:
            if phase:
                values = self.phase_metrics[phase][metric_name]
            else:
                values = list(self.metrics_history[metric_name])
            
            if window:
                values = values[-window:]
            
            if not values:
                return {
                    "mean": 0.0,
                    "std": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                    "current": 0.0
                }
            
            values = np.array(values)
            return {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "current": float(values[-1])
            }
    
    def get_current_metrics(self) -> Dict[str, float]:
        """Get current metrics."""
        with self._lock:
            return self.current_metrics.copy()
    
    def get_phase_summary(self, phase: str) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for a phase.
        
        Args:
            phase: Training phase
            
        Returns:
            Dictionary of metric names to their statistics
        """
        with self._lock:
            summary = {}
            for metric_name in self.phase_metrics[phase]:
                summary[metric_name] = self.get_metric_stats(metric_name, phase=phase)
            return summary
    
    def should_save_checkpoint(
        self,
        metric_name: str,
        current_value: float,
        best_value: float,
        improvement_threshold: float = 0.01,
        phase: Optional[str] = None
    ) -> bool:
        """Determine if a checkpoint should be saved based on metric improvement.
        
        Args:
            metric_name: Name of the metric
            current_value: Current metric value
            best_value: Best metric value so far
            improvement_threshold: Minimum improvement required
            phase: Optional phase filter
            
        Returns:
            True if checkpoint should be saved
        """
        # Check if current value is better than best
        if current_value > best_value + improvement_threshold:
            return True
        
        # Also check if we're in a stable period (low variance)
        stats = self.get_metric_stats(metric_name, window=10, phase=phase)
        if stats["std"] < improvement_threshold * 0.1:  # Very stable
            return True
        
        return False
    
    def export_metrics_summary(self, output_path: str) -> None:
        """Export a summary of all metrics to JSON.
        
        Args:
            output_path: Path to save the summary
        """
        with self._lock:
            summary = {
                "current_metrics": self.current_metrics,
                "phase_summaries": {},
                "overall_stats": {}
            }
            
            # Add phase summaries
            for phase in self.phase_metrics:
                summary["phase_summaries"][phase] = self.get_phase_summary(phase)
            
            # Add overall statistics for key metrics
            key_metrics = ["success_rate", "loss", "value_loss", "policy_loss"]
            for metric in key_metrics:
                if metric in self.metrics_history:
                    summary["overall_stats"][metric] = self.get_metric_stats(metric)
            
            with open(output_path, 'w') as f:
                json.dump(summary, f, indent=2)
    
    def close(self) -> None:
        """Close the logger and clean up resources."""
        if self.use_wandb:
            wandb.finish()


class EvalMetricsAggregator:
    """Aggregates evaluation metrics across scenarios."""
    
    def __init__(self):
        self.scenario_results: Dict[str, List[Dict[str, float]]] = defaultdict(list)
        self.aggregated_metrics: Dict[str, Dict[str, float]] = {}
    
    def add_scenario_result(
        self,
        scenario: str,
        metrics: Dict[str, float]
    ) -> None:
        """Add results from a single scenario evaluation.
        
        Args:
            scenario: Scenario name
            metrics: Metrics from the scenario
        """
        self.scenario_results[scenario].append(metrics)
    
    def aggregate_metrics(self) -> Dict[str, Dict[str, float]]:
        """Aggregate metrics across all scenarios.
        
        Returns:
            Dictionary of aggregated metrics
        """
        aggregated = {}
        
        # Aggregate across scenarios
        for scenario, results in self.scenario_results.items():
            if not results:
                continue
            
            scenario_metrics = {}
            for metric_name in results[0].keys():
                values = [r[metric_name] for r in results if metric_name in r]
                if values:
                    scenario_metrics[metric_name] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values)),
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                        "count": len(values)
                    }
            
            aggregated[scenario] = scenario_metrics
        
        # Overall aggregation
        overall_metrics = {}
        all_scenarios = list(aggregated.keys())
        
        if all_scenarios:
            # Get all unique metric names
            all_metric_names = set()
            for scenario_metrics in aggregated.values():
                all_metric_names.update(scenario_metrics.keys())
            
            # Aggregate across scenarios
            for metric_name in all_metric_names:
                values = []
                for scenario_metrics in aggregated.values():
                    if metric_name in scenario_metrics:
                        values.append(scenario_metrics[metric_name]["mean"])
                
                if values:
                    overall_metrics[metric_name] = {
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values)),
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                        "scenario_count": len(values)
                    }
        
        aggregated["overall"] = overall_metrics
        self.aggregated_metrics = aggregated
        return aggregated
    
    def get_promotion_metrics(self) -> Dict[str, float]:
        """Get key metrics for promotion decisions.
        
        Returns:
            Dictionary of promotion-relevant metrics
        """
        if not self.aggregated_metrics:
            self.aggregate_metrics()
        
        overall = self.aggregated_metrics.get("overall", {})
        
        return {
            "success_rate": overall.get("success_rate", {}).get("mean", 0.0),
            "kills_per_episode": overall.get("kills_per_episode", {}).get("mean", 0.0),
            "time_to_first_kill": overall.get("time_to_first_kill", {}).get("mean", float('inf')),
            "stall_percentage": overall.get("stall_percentage", {}).get("mean", 1.0),
            "ammo_efficiency": overall.get("ammo_per_kill", {}).get("mean", float('inf')),
            "adversarial_gap": overall.get("adversarial_gap", {}).get("mean", 0.0)
        }
    
    def export_eval_summary(self, output_path: str) -> None:
        """Export evaluation summary to JSON.
        
        Args:
            output_path: Path to save the summary
        """
        if not self.aggregated_metrics:
            self.aggregate_metrics()
        
        summary = {
            "scenario_results": dict(self.scenario_results),
            "aggregated_metrics": self.aggregated_metrics,
            "promotion_metrics": self.get_promotion_metrics(),
            "timestamp": datetime.now().isoformat()
        }
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
