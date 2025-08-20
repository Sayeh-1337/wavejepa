#!/usr/bin/env python3
"""Debug script to test promotion logic."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from wavejepa.application.orchestration.promoter import ModelPromoter
from wavejepa.application.orchestration.metrics import EvalMetricsAggregator

def test_promotion_logic():
    """Test the promotion logic to isolate the error."""
    print("Testing promotion logic...")
    
    # Create promoter
    promoter = ModelPromoter("artifacts/test")
    
    # Create test metrics
    test_metrics = {
        "success_rate": 0.3,
        "kills_per_episode": 2.5,
        "time_to_first_kill": 150.0,
        "stall_percentage": 0.2,
        "ammo_efficiency": 3.0,
        "adversarial_gap": 0.05
    }
    
    print(f"Test metrics: {test_metrics}")
    
    try:
        # Test promotion gate check
        result = promoter.check_promotion_gate("A_to_B", test_metrics, None)
        print(f"Promotion result: {result}")
    except Exception as e:
        print(f"Error in promotion check: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_promotion_logic()
