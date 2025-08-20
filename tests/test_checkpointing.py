#!/usr/bin/env python3
"""Tests for checkpointing functionality."""

import json
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import torch

from wavejepa.application.orchestration.checkpointing import CheckpointManager


class TestCheckpointManager:
    """Test CheckpointManager functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = tempfile.mkdtemp()
        self.base_dir = Path(self.temp_dir) / "artifacts"
        self.run_id = "test_run_123"
        
        self.checkpoint_manager = CheckpointManager(str(self.base_dir), self.run_id)
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir)
    
    def test_init_creates_directories(self):
        """Test that initialization creates required directories."""
        assert self.checkpoint_manager.checkpoint_dir.exists()
        assert self.checkpoint_manager.eval_dir.exists()
        assert self.checkpoint_manager.logs_dir.exists()
        assert self.checkpoint_manager.exports_dir.exists()
        
        expected_checkpoint_dir = self.base_dir / self.run_id / "checkpoints"
        assert self.checkpoint_manager.checkpoint_dir == expected_checkpoint_dir
    
    def test_save_checkpoint(self):
        """Test saving a checkpoint."""
        # Create test data
        checkpoint_data = {
            "step": 1000,
            "model_state": {"weights": torch.randn(10, 10)},
            "optimizer_state": {"lr": 0.001},
            "config": {"learning_rate": 0.001}
        }
        
        # Save checkpoint
        checkpoint_path = self.checkpoint_manager.save_checkpoint(
            checkpoint_data, 
            step=1000, 
            is_best=False
        )
        
        # Verify file exists
        assert Path(checkpoint_path).exists()
        
        # Verify checkpoint can be loaded
        loaded_data = torch.load(checkpoint_path, map_location='cpu')
        assert loaded_data["step"] == 1000
        assert "model_state" in loaded_data
        assert "optimizer_state" in loaded_data
    
    def test_save_best_checkpoint(self):
        """Test saving best checkpoint."""
        checkpoint_data = {
            "step": 1000,
            "eval_score": 0.85,
            "model_state": {"weights": torch.randn(10, 10)}
        }
        
        # Save as best checkpoint
        checkpoint_path = self.checkpoint_manager.save_checkpoint(
            checkpoint_data, 
            step=1000, 
            is_best=True
        )
        
        # Verify best checkpoint tracking
        assert "best" in self.checkpoint_manager.best_checkpoints
        best_path, best_score = self.checkpoint_manager.best_checkpoints["best"]
        assert best_score == 0.85
        assert Path(best_path).exists()
    
    def test_load_checkpoint(self):
        """Test loading a checkpoint."""
        # Create and save test checkpoint
        checkpoint_data = {
            "step": 500,
            "model_state": {"weights": torch.randn(5, 5)},
            "config": {"test": "value"}
        }
        
        checkpoint_path = self.checkpoint_manager.save_checkpoint(
            checkpoint_data, 
            step=500, 
            is_best=False
        )
        
        # Load checkpoint
        loaded_data = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        
        # Verify loaded data
        assert loaded_data is not None
        assert loaded_data["step"] == 500
        assert loaded_data["config"]["test"] == "value"
        assert "model_state" in loaded_data
    
    def test_load_nonexistent_checkpoint(self):
        """Test loading a non-existent checkpoint."""
        result = self.checkpoint_manager.load_checkpoint("nonexistent/path.pt")
        assert result is None
    
    def test_get_latest_checkpoint(self):
        """Test getting the latest checkpoint."""
        # Create multiple checkpoints
        for step in [100, 200, 300]:
            checkpoint_data = {"step": step, "model_state": {"weights": torch.randn(10, 10)}}
            self.checkpoint_manager.save_checkpoint(checkpoint_data, step, is_best=False)
        
        # Get latest checkpoint
        latest_path = self.checkpoint_manager.get_latest_checkpoint()
        
        # Verify it's the most recent
        assert latest_path is not None
        loaded_data = torch.load(latest_path, map_location='cpu')
        assert loaded_data["step"] == 300
    
    def test_get_best_checkpoint(self):
        """Test getting the best checkpoint."""
        # Create checkpoints with different scores
        scores = [0.5, 0.8, 0.6, 0.9]
        for i, score in enumerate(scores):
            checkpoint_data = {
                "step": i * 100,
                "eval_score": score,
                "model_state": {"weights": torch.randn(10, 10)}
            }
            self.checkpoint_manager.save_checkpoint(checkpoint_data, i * 100, is_best=True)
        
        # Get best checkpoint
        best_path = self.checkpoint_manager.get_best_checkpoint("best")
        
        # Verify it's the highest scoring
        assert best_path is not None
        loaded_data = torch.load(best_path, map_location='cpu')
        assert loaded_data["eval_score"] == 0.9
    
    def test_prune_old_checkpoints(self):
        """Test pruning old checkpoints."""
        # Create many checkpoints
        for step in range(0, 1000, 100):
            checkpoint_data = {"step": step, "model_state": {"weights": torch.randn(10, 10)}}
            self.checkpoint_manager.save_checkpoint(checkpoint_data, step, is_best=False)
        
        # Count initial checkpoints
        initial_count = len(list(self.checkpoint_manager.checkpoint_dir.glob("*.pt")))
        
        # Prune old checkpoints
        self.checkpoint_manager.prune_old_checkpoints(max_checkpoints=5)
        
        # Count remaining checkpoints
        final_count = len(list(self.checkpoint_manager.checkpoint_dir.glob("*.pt")))
        
        # Should have at most max_checkpoints
        assert final_count <= 5
        assert final_count < initial_count
    
    @patch('torch.jit.script')
    def test_export_torchscript(self, mock_script):
        """Test TorchScript export."""
        # Mock the script function
        mock_script.return_value = MagicMock()
        
        # Create test model
        test_model = torch.nn.Linear(10, 5)
        
        # Export to TorchScript
        export_path = self.checkpoint_manager.export_torchscript(
            test_model, 
            "test_model", 
            self.checkpoint_manager.exports_dir
        )
        
        # Verify export path
        assert export_path.exists()
        assert export_path.suffix == ".pt"
    
    @patch('torch.onnx.export')
    def test_export_onnx(self, mock_export):
        """Test ONNX export."""
        # Mock the export function
        mock_export.return_value = None
        
        # Create test model
        test_model = torch.nn.Linear(10, 5)
        dummy_input = torch.randn(1, 10)
        
        # Export to ONNX
        export_path = self.checkpoint_manager.export_onnx(
            test_model, 
            dummy_input, 
            "test_model", 
            self.checkpoint_manager.exports_dir
        )
        
        # Verify export path
        assert export_path.exists()
        assert export_path.suffix == ".onnx"
    
    def test_create_model_card(self):
        """Test model card creation."""
        # Create test metadata
        metadata = {
            "model_name": "test_model",
            "version": "1.0.0",
            "description": "Test model for unit testing",
            "architecture": "test_arch",
            "training_config": {"lr": 0.001},
            "performance_metrics": {"accuracy": 0.85}
        }
        
        # Create model card
        card_path = self.checkpoint_manager.create_model_card(
            metadata, 
            self.checkpoint_manager.exports_dir
        )
        
        # Verify card exists
        assert card_path.exists()
        assert card_path.suffix == ".json"
        
        # Verify card content
        with open(card_path, 'r') as f:
            card_data = json.load(f)
        
        assert card_data["model_name"] == "test_model"
        assert card_data["version"] == "1.0.0"
        assert "timestamp" in card_data
        assert "signature" in card_data


if __name__ == "__main__":
    pytest.main([__file__])
