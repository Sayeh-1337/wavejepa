#!/usr/bin/env python3
"""Tests for evaluation suite functionality."""

import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import torch
import numpy as np

from wavejepa.application.orchestration.metrics import EvalMetricsAggregator


class TestEvalMetricsAggregator:
    """Test EvalMetricsAggregator functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.output_dir = Path(self.temp_dir) / "eval_output"
        self.output_dir.mkdir(exist_ok=True)
        
        self.aggregator = EvalMetricsAggregator()
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir)
    
    def test_add_scenario_result(self):
        """Test adding scenario results."""
        # Create test scenario result
        scenario_result = {
            "scenario_name": "test_scenario",
            "success_rate": 0.8,
            "avg_kills_per_episode": 1.5,
            "avg_deaths_per_episode": 0.5,
            "avg_reward_per_episode": 15.0,
            "stall_percentage": 0.1,
            "episode_count": 10
        }
        
        # Add to aggregator
        self.aggregator.add_scenario_result(scenario_result)
        
        # Verify result was added
        assert len(self.aggregator.scenario_results) == 1
        assert self.aggregator.scenario_results[0]["scenario_name"] == "test_scenario"
    
    def test_aggregate_metrics(self):
        """Test metric aggregation."""
        # Add multiple scenario results
        scenarios = [
            {
                "scenario_name": "scenario_1",
                "success_rate": 0.7,
                "avg_kills_per_episode": 1.0,
                "avg_deaths_per_episode": 1.0,
                "avg_reward_per_episode": 10.0,
                "stall_percentage": 0.2,
                "episode_count": 5
            },
            {
                "scenario_name": "scenario_2",
                "success_rate": 0.9,
                "avg_kills_per_episode": 2.0,
                "avg_deaths_per_episode": 0.5,
                "avg_reward_per_episode": 20.0,
                "stall_percentage": 0.1,
                "episode_count": 5
            }
        ]
        
        for scenario in scenarios:
            self.aggregator.add_scenario_result(scenario)
        
        # Aggregate metrics
        aggregated = self.aggregator.aggregate_metrics()
        
        # Verify aggregated values
        assert aggregated["success_rate"] == 0.8  # (0.7 + 0.9) / 2
        assert aggregated["avg_kills_per_episode"] == 1.5  # (1.0 + 2.0) / 2
        assert aggregated["avg_deaths_per_episode"] == 0.75  # (1.0 + 0.5) / 2
        assert aggregated["avg_reward_per_episode"] == 15.0  # (10.0 + 20.0) / 2
        assert aggregated["stall_percentage"] == 0.15  # (0.2 + 0.1) / 2
        assert aggregated["total_episodes"] == 10
    
    def test_get_promotion_metrics(self):
        """Test extracting promotion-relevant metrics."""
        # Add test scenario results
        scenario_result = {
            "scenario_name": "test_scenario",
            "success_rate": 0.85,
            "avg_kills_per_episode": 1.8,
            "avg_deaths_per_episode": 0.3,
            "avg_reward_per_episode": 18.0,
            "stall_percentage": 0.08,
            "episode_count": 10
        }
        
        self.aggregator.add_scenario_result(scenario_result)
        
        # Get promotion metrics
        promotion_metrics = self.aggregator.get_promotion_metrics()
        
        # Verify key metrics are present
        assert "success_rate" in promotion_metrics
        assert "avg_kills_per_episode" in promotion_metrics
        assert "avg_deaths_per_episode" in promotion_metrics
        assert "stall_percentage" in promotion_metrics
        
        # Verify values match
        assert promotion_metrics["success_rate"] == 0.85
        assert promotion_metrics["avg_kills_per_episode"] == 1.8
        assert promotion_metrics["avg_deaths_per_episode"] == 0.3
        assert promotion_metrics["stall_percentage"] == 0.08
    
    def test_export_eval_summary(self):
        """Test exporting evaluation summary."""
        # Add test scenario results
        scenarios = [
            {
                "scenario_name": "basic_scenario",
                "success_rate": 0.8,
                "avg_kills_per_episode": 1.5,
                "avg_deaths_per_episode": 0.5,
                "avg_reward_per_episode": 15.0,
                "stall_percentage": 0.1,
                "episode_count": 5
            },
            {
                "scenario_name": "adversarial_scenario",
                "success_rate": 0.6,
                "avg_kills_per_episode": 1.0,
                "avg_deaths_per_episode": 1.0,
                "avg_reward_per_episode": 10.0,
                "stall_percentage": 0.2,
                "episode_count": 5
            }
        ]
        
        for scenario in scenarios:
            self.aggregator.add_scenario_result(scenario)
        
        # Export summary
        summary_path = self.aggregator.export_eval_summary(self.output_dir)
        
        # Verify file exists
        assert summary_path.exists()
        assert summary_path.suffix == ".json"
        
        # Verify content
        with open(summary_path, 'r') as f:
            summary_data = json.load(f)
        
        assert "aggregated_metrics" in summary_data
        assert "scenario_results" in summary_data
        assert "timestamp" in summary_data
        
        # Verify aggregated metrics
        aggregated = summary_data["aggregated_metrics"]
        assert aggregated["success_rate"] == 0.7  # (0.8 + 0.6) / 2
        assert aggregated["avg_kills_per_episode"] == 1.25  # (1.5 + 1.0) / 2
        assert aggregated["total_episodes"] == 10
        
        # Verify scenario results
        scenario_results = summary_data["scenario_results"]
        assert len(scenario_results) == 2
        assert scenario_results[0]["scenario_name"] == "basic_scenario"
        assert scenario_results[1]["scenario_name"] == "adversarial_scenario"
    
    def test_empty_aggregator(self):
        """Test behavior with no scenario results."""
        # Get promotion metrics with no results
        promotion_metrics = self.aggregator.get_promotion_metrics()
        
        # Should return empty dict or default values
        assert isinstance(promotion_metrics, dict)
        
        # Aggregate with no results
        aggregated = self.aggregator.aggregate_metrics()
        
        # Should handle gracefully
        assert isinstance(aggregated, dict)
    
    def test_weighted_aggregation(self):
        """Test weighted aggregation based on episode count."""
        # Add scenarios with different episode counts
        scenarios = [
            {
                "scenario_name": "short_scenario",
                "success_rate": 0.9,
                "avg_kills_per_episode": 2.0,
                "avg_deaths_per_episode": 0.2,
                "avg_reward_per_episode": 20.0,
                "stall_percentage": 0.05,
                "episode_count": 2  # Short scenario
            },
            {
                "scenario_name": "long_scenario",
                "success_rate": 0.7,
                "avg_kills_per_episode": 1.0,
                "avg_deaths_per_episode": 1.0,
                "avg_reward_per_episode": 10.0,
                "stall_percentage": 0.15,
                "episode_count": 8  # Long scenario
            }
        ]
        
        for scenario in scenarios:
            self.aggregator.add_scenario_result(scenario)
        
        # Aggregate metrics (should be weighted by episode count)
        aggregated = self.aggregator.aggregate_metrics()
        
        # Verify weighted aggregation
        # success_rate: (0.9 * 2 + 0.7 * 8) / 10 = 0.74
        assert abs(aggregated["success_rate"] - 0.74) < 1e-6
        
        # avg_kills: (2.0 * 2 + 1.0 * 8) / 10 = 1.2
        assert abs(aggregated["avg_kills_per_episode"] - 1.2) < 1e-6
        
        # total_episodes: 2 + 8 = 10
        assert aggregated["total_episodes"] == 10
    
    def test_scenario_metadata(self):
        """Test handling of scenario metadata."""
        # Add scenario with metadata
        scenario_result = {
            "scenario_name": "test_scenario",
            "success_rate": 0.8,
            "avg_kills_per_episode": 1.5,
            "avg_deaths_per_episode": 0.5,
            "avg_reward_per_episode": 15.0,
            "stall_percentage": 0.1,
            "episode_count": 5,
            "metadata": {
                "difficulty": "hard",
                "map_name": "test_map",
                "seed": 12345
            }
        }
        
        self.aggregator.add_scenario_result(scenario_result)
        
        # Export summary
        summary_path = self.aggregator.export_eval_summary(self.output_dir)
        
        # Verify metadata is preserved
        with open(summary_path, 'r') as f:
            summary_data = json.load(f)
        
        scenario_results = summary_data["scenario_results"]
        assert len(scenario_results) == 1
        
        scenario = scenario_results[0]
        assert "metadata" in scenario
        assert scenario["metadata"]["difficulty"] == "hard"
        assert scenario["metadata"]["map_name"] == "test_map"
        assert scenario["metadata"]["seed"] == 12345


if __name__ == "__main__":
    pytest.main([__file__])
