"""Checkpoint manager and model registry for WaveJEPA training pipeline."""

import os
import json
import hashlib
import shutil
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
from datetime import datetime

from wavejepa.domain.interfaces import Policy, CoreRNN


@dataclass
class CheckpointMetadata:
    """Metadata for a checkpoint."""
    step: int
    walltime: float
    git_sha: str
    config_hash: str
    metrics_snapshot: Dict[str, float]
    phase: str
    model_type: str  # "policy", "world", "hybrid", "skills", "meta"
    created_at: str


class CheckpointManager:
    """Manages checkpointing and model registry for WaveJEPA training."""
    
    def __init__(self, base_dir: str, run_id: str):
        self.base_dir = Path(base_dir)
        self.run_id = run_id
        self.checkpoint_dir = self.base_dir / run_id / "checkpoints"
        self.eval_dir = self.base_dir / run_id / "eval"
        self.logs_dir = self.base_dir / run_id / "logs"
        self.exports_dir = self.base_dir / run_id / "exports"
        
        # Create directories
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        
        # Track best checkpoints
        self.best_checkpoints: Dict[str, Tuple[str, float]] = {}  # model_type -> (path, metric)
        
    def _get_git_sha(self) -> str:
        """Get current git SHA."""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], 
                capture_output=True, text=True, cwd=os.getcwd()
            )
            return result.stdout.strip()[:8] if result.returncode == 0 else "unknown"
        except:
            return "unknown"
    
    def _compute_config_hash(self, config: Dict[str, Any]) -> str:
        """Compute hash of configuration."""
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:8]
    
    def save_checkpoint(
        self,
        models: Dict[str, nn.Module],
        optimizers: Dict[str, torch.optim.Optimizer],
        schedulers: Optional[Dict[str, Any]] = None,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
        step: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        phase: str = "unknown",
        model_type: str = "policy",
        is_best: bool = False,
        config: Optional[Dict[str, Any]] = None
    ) -> str:
        """Save a checkpoint.
        
        Args:
            models: Dictionary of model names to models
            optimizers: Dictionary of optimizer names to optimizers
            schedulers: Optional dictionary of schedulers
            scaler: Optional gradient scaler for AMP
            step: Current training step
            metrics: Current metrics snapshot
            phase: Training phase (A, B, C, D)
            model_type: Type of model being saved
            is_best: Whether this is the best checkpoint so far
            config: Configuration dictionary for hash computation
            
        Returns:
            Path to saved checkpoint
        """
        # Create metadata
        metadata = CheckpointMetadata(
            step=step,
            walltime=time.time(),
            git_sha=self._get_git_sha(),
            config_hash=self._compute_config_hash(config or {}),
            metrics_snapshot=metrics or {},
            phase=phase,
            model_type=model_type,
            created_at=datetime.now().isoformat()
        )
        
        # Save models
        checkpoint = {
            "metadata": asdict(metadata),
            "models": {},
            "optimizers": {},
            "step": step
        }
        
        # Save model states
        for name, model in models.items():
            checkpoint["models"][name] = model.state_dict()
        
        # Save optimizer states
        for name, optimizer in optimizers.items():
            checkpoint["optimizers"][name] = optimizer.state_dict()
        
        # Save schedulers if provided
        if schedulers:
            checkpoint["schedulers"] = {}
            for name, scheduler in schedulers.items():
                checkpoint["schedulers"][name] = scheduler.state_dict()
        
        # Save scaler if provided
        if scaler:
            checkpoint["scaler"] = scaler.state_dict()
        
        # Determine filename
        if is_best:
            filename = f"best_{model_type}.pt"
        else:
            filename = f"latest_{model_type}.pt"
        
        checkpoint_path = self.checkpoint_dir / filename
        
        # Save checkpoint
        torch.save(checkpoint, checkpoint_path)
        
        # Save metadata separately
        meta_path = checkpoint_path.with_suffix(".meta.json")
        with open(meta_path, 'w') as f:
            json.dump(asdict(metadata), f, indent=2)
        
        # Update best checkpoint tracking
        if is_best and metrics:
            # Use success_rate as primary metric, fallback to first metric
            metric_value = metrics.get("success_rate", list(metrics.values())[0] if metrics else 0.0)
            self.best_checkpoints[model_type] = (str(checkpoint_path), metric_value)
        
        return str(checkpoint_path)
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        models: Dict[str, nn.Module],
        optimizers: Dict[str, torch.optim.Optimizer],
        schedulers: Optional[Dict[str, Any]] = None,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
        device: str = "cpu"
    ) -> Tuple[int, Dict[str, Any]]:
        """Load a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            models: Dictionary of model names to models
            optimizers: Dictionary of optimizer names to optimizers
            schedulers: Optional dictionary of schedulers
            scaler: Optional gradient scaler for AMP
            device: Device to load models on
            
        Returns:
            Tuple of (step, metadata)
        """
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load models
        for name, model in models.items():
            if name in checkpoint["models"]:
                model.load_state_dict(checkpoint["models"][name])
        
        # Load optimizers
        for name, optimizer in optimizers.items():
            if name in checkpoint["optimizers"]:
                optimizer.load_state_dict(checkpoint["optimizers"][name])
        
        # Load schedulers if provided
        if schedulers and "schedulers" in checkpoint:
            for name, scheduler in schedulers.items():
                if name in checkpoint["schedulers"]:
                    scheduler.load_state_dict(checkpoint["schedulers"][name])
        
        # Load scaler if provided
        if scaler and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        
        return checkpoint["step"], checkpoint["metadata"]
    
    def get_latest_checkpoint(self, model_type: str) -> Optional[str]:
        """Get path to latest checkpoint for a model type."""
        latest_path = self.checkpoint_dir / f"latest_{model_type}.pt"
        return str(latest_path) if latest_path.exists() else None
    
    def get_best_checkpoint(self, model_type: str) -> Optional[str]:
        """Get path to best checkpoint for a model type."""
        best_path = self.checkpoint_dir / f"best_{model_type}.pt"
        return str(best_path) if best_path.exists() else None
    
    def list_checkpoints(self) -> Dict[str, List[str]]:
        """List all available checkpoints."""
        checkpoints = {"latest": [], "best": []}
        
        for checkpoint_file in self.checkpoint_dir.glob("*.pt"):
            if checkpoint_file.name.startswith("latest_"):
                checkpoints["latest"].append(str(checkpoint_file))
            elif checkpoint_file.name.startswith("best_"):
                checkpoints["best"].append(str(checkpoint_file))
        
        return checkpoints
    
    def prune_old_checkpoints(self, keep_top_k: int = 3) -> None:
        """Prune old checkpoints, keeping only the top K best ones."""
        for model_type in self.best_checkpoints:
            # Get all best checkpoints for this model type
            best_files = list(self.checkpoint_dir.glob(f"best_{model_type}_*.pt"))
            
            if len(best_files) > keep_top_k:
                # Sort by metric value (descending)
                best_files.sort(key=lambda f: self._get_checkpoint_metric(f), reverse=True)
                
                # Remove old ones
                for old_file in best_files[keep_top_k:]:
                    old_file.unlink()
                    # Also remove metadata file
                    meta_file = old_file.with_suffix(".meta.json")
                    if meta_file.exists():
                        meta_file.unlink()
    
    def _get_checkpoint_metric(self, checkpoint_path: Path) -> float:
        """Get metric value from checkpoint metadata."""
        meta_path = checkpoint_path.with_suffix(".meta.json")
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
                return metadata.get("metrics_snapshot", {}).get("success_rate", 0.0)
        return 0.0
    
    def export_for_inference(
        self,
        policy: Policy,
        encoder: nn.Module,
        core: Optional[CoreRNN] = None,
        planner_config: Optional[Dict[str, Any]] = None,
        skills: Optional[Dict[str, Any]] = None,
        model_type: str = "policy"
    ) -> Dict[str, str]:
        """Export models for inference.
        
        Args:
            policy: Policy to export
            encoder: Encoder to export
            core: Optional RNN core to export
            planner_config: Optional planner configuration
            skills: Optional skills dictionary
            model_type: Type of model being exported
            
        Returns:
            Dictionary of export paths
        """
        export_paths = {}
        
        # Export policy as TorchScript
        if hasattr(policy, 'to_torchscript'):
            policy_ts = policy.to_torchscript()
        else:
            # Create a wrapper for TorchScript export
            class PolicyWrapper(nn.Module):
                def __init__(self, policy, encoder, core):
                    super().__init__()
                    self.policy = policy
                    self.encoder = encoder
                    self.core = core
                
                def forward(self, obs, hidden=None):
                    latent = self.encoder(obs)
                    if self.core and hidden is not None:
                        latent, new_hidden = self.core(latent, hidden)
                    else:
                        new_hidden = None
                    
                    action_logits, value = self.policy.forward(latent)
                    return action_logits, value, new_hidden
            
            wrapper = PolicyWrapper(policy, encoder, core)
            wrapper.eval()
            
            # Create example input
            example_obs = torch.randn(1, 4, 72, 128)  # batch, channels, height, width
            example_hidden = None
            if core:
                example_hidden = core.reset_hidden(batch_size=1)
            
            # Export to TorchScript
            policy_ts = torch.jit.trace(wrapper, (example_obs, example_hidden))
        
        # Save TorchScript
        ts_path = self.exports_dir / f"{model_type}_ts.pt"
        torch.jit.save(policy_ts, ts_path)
        export_paths["torchscript"] = str(ts_path)
        
        # Export to ONNX
        try:
            import onnx
            import onnxruntime
            
            onnx_path = self.exports_dir / f"{model_type}.onnx"
            
            # Create dummy input for ONNX export
            dummy_input = torch.randn(1, 4, 72, 128)
            
            # Export to ONNX
            torch.onnx.export(
                encoder,
                dummy_input,
                onnx_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            export_paths["onnx"] = str(onnx_path)
        except ImportError:
            print("ONNX export skipped (onnx/onnxruntime not available)")
        
        # Save planner configuration
        if planner_config:
            planner_path = self.exports_dir / "planner_cfg.json"
            with open(planner_path, 'w') as f:
                json.dump(planner_config, f, indent=2)
            export_paths["planner_config"] = str(planner_path)
        
        # Save skills
        if skills:
            skills_path = self.exports_dir / "skills.bin"
            torch.save(skills, skills_path)
            export_paths["skills"] = str(skills_path)
        
        return export_paths
    
    def create_model_card(
        self,
        model_type: str,
        metrics: Dict[str, float],
        config: Dict[str, Any],
        dataset_info: Optional[Dict[str, Any]] = None
    ) -> str:
        """Create a model card for the exported model.
        
        Args:
            model_type: Type of model
            metrics: Final evaluation metrics
            config: Model configuration
            dataset_info: Optional dataset information
            
        Returns:
            Path to model card file
        """
        model_card = {
            "model_type": model_type,
            "created_at": datetime.now().isoformat(),
            "git_sha": self._get_git_sha(),
            "config_hash": self._compute_config_hash(config),
            "metrics": metrics,
            "config": config,
            "dataset_info": dataset_info or {},
            "checkpoint_info": {
                "best_checkpoint": self.get_best_checkpoint(model_type),
                "run_id": self.run_id
            }
        }
        
        card_path = self.exports_dir / "model_card.json"
        with open(card_path, 'w') as f:
            json.dump(model_card, f, indent=2)
        
        return str(card_path)
