"""Promotion logic for staging to production gates."""

import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

from wavejepa.application.orchestration.metrics import EvalMetricsAggregator


@dataclass
class PromotionGate:
    """A promotion gate with criteria."""
    name: str
    phase: str
    criteria: Dict[str, Any]
    description: str


@dataclass
class PromotionResult:
    """Result of a promotion check."""
    passed: bool
    gate_name: str
    phase: str
    metrics: Dict[str, float]
    criteria: Dict[str, Any]
    details: Dict[str, Any]
    timestamp: str


class ModelPromoter:
    """Handles promotion logic for WaveJEPA models."""
    
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.promotion_history: List[PromotionResult] = []
        
        # Define promotion gates
        self.gates = {
            "A_to_B": PromotionGate(
                name="A_to_B",
                phase="A",
                criteria={
                    "success_rate": {"min": 0.25},
                    "time_to_first_kill": {"max": 300.0}  # frames
                },
                description="Phase A to B: Policy bootstrap success"
            ),
            "B_to_C": PromotionGate(
                name="B_to_C", 
                phase="B",
                criteria={
                    "jepa_val_energy_reduction": {"min": 0.20},  # 20% reduction
                    "encoder_variance": {"min": 0.1}  # Prevent collapse
                },
                description="Phase B to C: World model pretrain success"
            ),
            "C_to_D": PromotionGate(
                name="C_to_D",
                phase="C", 
                criteria={
                    "success_rate": {"min": 0.5},
                    "stall_percentage": {"max": 0.15}
                },
                description="Phase C to D: Hybrid training success"
            ),
            "to_production": PromotionGate(
                name="to_production",
                phase="D",
                criteria={
                    "success_rate": {"min": 0.7},
                    "adversarial_gap": {"max": 0.10}  # 10% gap
                },
                description="Phase D to Production: Superintelligence ready"
            )
        }
    
    def check_promotion_gate(
        self,
        gate_name: str,
        metrics: Dict[str, float],
        baseline_metrics: Optional[Dict[str, float]] = None
    ) -> PromotionResult:
        """Check if a promotion gate passes.
        
        Args:
            gate_name: Name of the gate to check
            metrics: Current metrics
            baseline_metrics: Optional baseline metrics for relative comparisons
            
        Returns:
            Promotion result
        """
        if gate_name not in self.gates:
            raise ValueError(f"Unknown gate: {gate_name}")
        
        gate = self.gates[gate_name]
        criteria = gate.criteria
        details = {"passed_criteria": [], "failed_criteria": []}
        
        all_passed = True
        
        for metric_name, conditions in criteria.items():
            if metric_name not in metrics:
                details["failed_criteria"].append({
                    "metric": metric_name,
                    "reason": "metric_not_found",
                    "value": None,
                    "required": conditions
                })
                all_passed = False
                continue
            
            current_value = metrics[metric_name]
            
            # Check minimum threshold
            if "min" in conditions:
                min_value = conditions["min"]
                if current_value < min_value:
                    details["failed_criteria"].append({
                        "metric": metric_name,
                        "reason": "below_minimum",
                        "value": current_value,
                        "required": f">= {min_value}"
                    })
                    all_passed = False
                else:
                    details["passed_criteria"].append({
                        "metric": metric_name,
                        "reason": "above_minimum",
                        "value": current_value,
                        "required": f">= {min_value}"
                    })
            
            # Check maximum threshold
            if "max" in conditions:
                max_value = conditions["max"]
                
                # Handle relative comparisons (e.g., "baseline_0.8")
                if isinstance(max_value, str) and max_value.startswith("baseline_"):
                    if baseline_metrics and metric_name in baseline_metrics:
                        baseline_value = baseline_metrics[metric_name]
                        relative_threshold = float(max_value.split("_")[1])
                        max_value = baseline_value * relative_threshold
                    else:
                        # Skip baseline comparison if no baseline available
                        details["passed_criteria"].append({
                            "metric": metric_name,
                            "reason": "baseline_not_available_skipped",
                            "value": current_value,
                            "required": max_value
                        })
                        continue
                
                # Ensure max_value is a float for comparison
                if isinstance(max_value, str):
                    try:
                        max_value = float(max_value)
                    except ValueError:
                        # Skip invalid numeric values
                        details["passed_criteria"].append({
                            "metric": metric_name,
                            "reason": "invalid_max_value_skipped",
                            "value": current_value,
                            "required": max_value
                        })
                        continue
                
                # Debug logging
                print(f"DEBUG: Comparing {current_value} (type: {type(current_value)}) > {max_value} (type: {type(max_value)})")
                
                if current_value > max_value:
                    details["failed_criteria"].append({
                        "metric": metric_name,
                        "reason": "above_maximum",
                        "value": current_value,
                        "required": f"<= {max_value}"
                    })
                    all_passed = False
                else:
                    details["passed_criteria"].append({
                        "metric": metric_name,
                        "reason": "below_maximum",
                        "value": current_value,
                        "required": f"<= {max_value}"
                    })
        
        result = PromotionResult(
            passed=all_passed,
            gate_name=gate_name,
            phase=gate.phase,
            metrics=metrics.copy(),
            criteria=criteria.copy(),
            details=details,
            timestamp=datetime.now().isoformat()
        )
        
        self.promotion_history.append(result)
        return result
    
    def check_phase_promotion(
        self,
        phase: str,
        eval_aggregator: EvalMetricsAggregator,
        baseline_metrics: Optional[Dict[str, float]] = None
    ) -> Dict[str, PromotionResult]:
        """Check all promotion gates for a phase.
        
        Args:
            phase: Training phase
            eval_aggregator: Evaluation metrics aggregator
            baseline_metrics: Optional baseline metrics
            
        Returns:
            Dictionary of gate results
        """
        promotion_metrics = eval_aggregator.get_promotion_metrics()
        results = {}
        
        # Check relevant gates for this phase
        for gate_name, gate in self.gates.items():
            if gate.phase == phase:
                results[gate_name] = self.check_promotion_gate(
                    gate_name, promotion_metrics, baseline_metrics
                )
        
        return results
    
    def can_proceed_to_next_phase(self, phase: str, results: Dict[str, PromotionResult]) -> bool:
        """Check if we can proceed to the next phase.
        
        Args:
            phase: Current phase
            results: Promotion results
            
        Returns:
            True if can proceed
        """
        if phase == "A":
            return results.get("A_to_B", PromotionResult(False, "", "", {}, {}, {}, "")).passed
        elif phase == "B":
            return results.get("B_to_C", PromotionResult(False, "", "", {}, {}, {}, "")).passed
        elif phase == "C":
            return results.get("C_to_D", PromotionResult(False, "", "", {}, {}, {}, "")).passed
        elif phase == "D":
            return results.get("to_production", PromotionResult(False, "", "", {}, {}, {}, "")).passed
        
        return False
    
    def create_model_card(
        self,
        model_type: str,
        metrics: Dict[str, float],
        config: Dict[str, Any],
        checkpoint_path: str,
        run_id: str,
        promotion_results: Optional[Dict[str, PromotionResult]] = None
    ) -> Dict[str, Any]:
        """Create a signed model card.
        
        Args:
            model_type: Type of model
            metrics: Final metrics
            config: Model configuration
            checkpoint_path: Path to best checkpoint
            run_id: Training run ID
            promotion_results: Optional promotion results
            
        Returns:
            Model card dictionary
        """
        # Compute config hash
        config_str = json.dumps(config, sort_keys=True)
        config_hash = hashlib.sha256(config_str.encode()).hexdigest()
        
        # Create model card
        model_card = {
            "model_type": model_type,
            "created_at": datetime.now().isoformat(),
            "run_id": run_id,
            "checkpoint_path": checkpoint_path,
            "config_hash": config_hash,
            "metrics": metrics,
            "config": config,
            "promotion_status": {},
            "signature": {
                "config_hash": config_hash,
                "metrics_hash": hashlib.sha256(
                    json.dumps(metrics, sort_keys=True).encode()
                ).hexdigest()[:16]
            }
        }
        
        # Add promotion status
        if promotion_results:
            model_card["promotion_status"] = {
                gate_name: {
                    "passed": result.passed,
                    "timestamp": result.timestamp,
                    "details": result.details
                }
                for gate_name, result in promotion_results.items()
            }
        
        return model_card
    
    def save_model_card(
        self,
        model_card: Dict[str, Any],
        output_path: str
    ) -> str:
        """Save a model card to file.
        
        Args:
            model_card: Model card dictionary
            output_path: Path to save the card
            
        Returns:
            Path to saved card
        """
        card_path = Path(output_path)
        card_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(card_path, 'w') as f:
            json.dump(model_card, f, indent=2)
        
        return str(card_path)
    
    def get_promotion_history(self) -> List[PromotionResult]:
        """Get promotion history."""
        return self.promotion_history.copy()
    
    def export_promotion_summary(self, output_path: str) -> None:
        """Export promotion summary to JSON.
        
        Args:
            output_path: Path to save the summary
        """
        summary = {
            "gates": {
                gate_name: {
                    "name": gate.name,
                    "phase": gate.phase,
                    "criteria": gate.criteria,
                    "description": gate.description
                }
                for gate_name, gate in self.gates.items()
            },
            "history": [
                {
                    "gate_name": result.gate_name,
                    "phase": result.phase,
                    "passed": result.passed,
                    "timestamp": result.timestamp,
                    "metrics": result.metrics,
                    "details": result.details
                }
                for result in self.promotion_history
            ],
            "exported_at": datetime.now().isoformat()
        }
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def get_baseline_metrics(self, baseline_run_id: str) -> Optional[Dict[str, float]]:
        """Load baseline metrics from a previous run.
        
        Args:
            baseline_run_id: ID of baseline run
            
        Returns:
            Baseline metrics or None
        """
        baseline_eval_path = self.base_dir / baseline_run_id / "eval" / "eval_summary.json"
        
        if not baseline_eval_path.exists():
            return None
        
        try:
            with open(baseline_eval_path, 'r') as f:
                baseline_data = json.load(f)
            
            return baseline_data.get("promotion_metrics", {})
        except:
            return None
