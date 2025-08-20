#!/usr/bin/env python3
"""Debug script to test training phase A logic."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from wavejepa.application.orchestration.metrics import EvalMetricsAggregator
from wavejepa.application.orchestration.promoter import ModelPromoter

def test_training_metrics():
    """Test the training metrics logic to isolate the error."""
    print("Testing training metrics logic...")
    
    # Create test metrics similar to training
    test_metrics = {
        "success_rate": 0.3,
        "kills_per_episode": 2.5,
        "deaths_per_episode": 1.2,
        "time_to_first_kill": 150.0,
        "ammo_per_kill": 3.0,
        "stall_percentage": 0.2,
        "adversarial_gap": 0.1
    }
    
    print(f"Test metrics: {test_metrics}")
    
    try:
        # Create aggregator
        eval_aggregator = EvalMetricsAggregator()
        eval_aggregator.add_scenario_result("basic", test_metrics)
        
        print("Added scenario result to aggregator")
        
        # Get promotion metrics
        promotion_metrics = eval_aggregator.get_promotion_metrics()
        print(f"Promotion metrics: {promotion_metrics}")
        
        # Create promoter
        promoter = ModelPromoter("artifacts/test")
        
        # Test promotion check
        promotion_results = promoter.check_phase_promotion("A", eval_aggregator)
        print(f"Promotion results: {promotion_results}")
        
    except Exception as e:
        print(f"Error in training metrics test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_training_metrics()
