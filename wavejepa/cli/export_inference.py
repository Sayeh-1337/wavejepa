#!/usr/bin/env python3
"""Export WaveJEPA models for inference (TorchScript/ONNX)."""

import argparse
import json
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from wavejepa.application.orchestration.checkpointing import CheckpointManager
from wavejepa.application.orchestration.promoter import ModelPromoter
from wavejepa.infrastructure.perception.impala_encoder import ImpalaEncoderWithRNN
from wavejepa.infrastructure.policy.actor_critic import APPOActorCritic
from wavejepa.infrastructure.rnn.core_lstm import CoreLSTM


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_export_models(config: Dict[str, Any], device: str) -> Dict[str, nn.Module]:
    """Create models for export."""
    encoder_config = config["encoder"]
    policy_config = config["policy"]
    rnn_config = config["rnn"]
    
    # Create encoder
    encoder = ImpalaEncoderWithRNN(
        in_channels=encoder_config["in_channels"],
        base_channels=encoder_config["base_channels"],
        latent_dim=encoder_config["latent_dim"],
        input_height=encoder_config["input_height"],
        input_width=encoder_config["input_width"],
        use_rnn=encoder_config["use_rnn"],
        rnn_type=encoder_config["rnn_type"],
        rnn_hidden_size=encoder_config["rnn_hidden_size"]
    ).to(device)
    
    # Create RNN core
    rnn_core = CoreLSTM(
        input_size=encoder_config["latent_dim"],
        hidden_size=rnn_config["hidden_size"],
        num_layers=rnn_config["num_layers"],
        dropout=rnn_config["dropout"],
        bidirectional=rnn_config["bidirectional"]
    ).to(device)
    
    # Create policy
    policy = APPOActorCritic(
        input_dim=encoder_config["latent_dim"],
        action_dim=policy_config["action_dim"],
        hidden_dim=policy_config["hidden_dim"],
        num_layers=policy_config["num_layers"],
        activation=policy_config["activation"],
        action_type=policy_config["action_type"],
        multi_binary=policy_config["multi_binary"],
        use_layer_norm=policy_config["use_layer_norm"],
        use_feature_norm=policy_config["use_feature_norm"]
    ).to(device)
    
    return {
        "encoder": encoder,
        "rnn_core": rnn_core,
        "policy": policy
    }


def create_policy_wrapper(
    encoder: nn.Module,
    rnn_core: nn.Module,
    policy: nn.Module
) -> nn.Module:
    """Create a wrapper for the complete policy pipeline."""
    
    class PolicyWrapper(nn.Module):
        def __init__(self, encoder, rnn_core, policy):
            super().__init__()
            self.encoder = encoder
            self.rnn_core = rnn_core
            self.policy = policy
            
            # Set to evaluation mode
            self.encoder.eval()
            self.rnn_core.eval()
            self.policy.eval()
        
        def forward(self, obs, hidden=None):
            """
            Forward pass through the complete policy pipeline.
            
            Args:
                obs: Observation tensor of shape (batch_size, channels, height, width)
                hidden: Optional RNN hidden state
                
            Returns:
                action_logits: Action logits
                value: Value estimate
                new_hidden: New RNN hidden state
            """
            # Encode observation
            latent = self.encoder(obs)
            
            # Process through RNN if provided
            if self.rnn_core is not None and hidden is not None:
                latent, new_hidden = self.rnn_core(latent, hidden)
            else:
                new_hidden = None
            
            # Get policy outputs
            action_logits, value = self.policy(latent)
            
            return action_logits, value, new_hidden
    
    return PolicyWrapper(encoder, rnn_core, policy)


def export_torchscript(
    models: Dict[str, nn.Module],
    export_dir: str,
    device: str
) -> Dict[str, str]:
    """Export models to TorchScript."""
    print("Exporting to TorchScript...")
    
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    export_paths = {}
    
    # Export encoder
    encoder = models["encoder"]
    encoder.eval()
    
    # Create example input for encoder
    example_obs = torch.randn(1, 4, 72, 128, device=device)  # batch, channels, height, width
    
    # Trace encoder
    encoder_ts = torch.jit.trace(encoder, example_obs)
    encoder_path = export_path / "encoder_ts.pt"
    torch.jit.save(encoder_ts, encoder_path)
    export_paths["encoder_torchscript"] = str(encoder_path)
    print(f"  Encoder exported to: {encoder_path}")
    
    # Export RNN core
    rnn_core = models["rnn_core"]
    rnn_core.eval()
    
    # Create example inputs for RNN
    example_latent = torch.randn(1, 256, device=device)  # batch, latent_dim
    example_hidden = rnn_core.reset_hidden(batch_size=1)
    
    # Trace RNN
    rnn_ts = torch.jit.trace(rnn_core, (example_latent, example_hidden))
    rnn_path = export_path / "rnn_core_ts.pt"
    torch.jit.save(rnn_ts, rnn_path)
    export_paths["rnn_torchscript"] = str(rnn_path)
    print(f"  RNN core exported to: {rnn_path}")
    
    # Export complete policy pipeline
    policy_wrapper = create_policy_wrapper(
        models["encoder"], models["rnn_core"], models["policy"]
    )
    
    # Create example inputs for policy wrapper
    example_obs = torch.randn(1, 4, 72, 128, device=device)
    example_hidden = models["rnn_core"].reset_hidden(batch_size=1)
    
    # Trace policy wrapper
    policy_ts = torch.jit.trace(policy_wrapper, (example_obs, example_hidden))
    policy_path = export_path / "policy_ts.pt"
    torch.jit.save(policy_ts, policy_path)
    export_paths["policy_torchscript"] = str(policy_path)
    print(f"  Policy pipeline exported to: {policy_path}")
    
    return export_paths


def export_onnx(
    models: Dict[str, nn.Module],
    export_dir: str,
    device: str
) -> Dict[str, str]:
    """Export models to ONNX."""
    print("Exporting to ONNX...")
    
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    export_paths = {}
    
    try:
        import onnx
        import onnxruntime
    except ImportError:
        print("  ONNX export skipped (onnx/onnxruntime not available)")
        return export_paths
    
    # Export encoder to ONNX
    encoder = models["encoder"]
    encoder.eval()
    
    # Create dummy input for ONNX export
    dummy_input = torch.randn(1, 4, 72, 128, device=device)
    
    # Export encoder
    encoder_onnx_path = export_path / "encoder.onnx"
    torch.onnx.export(
        encoder,
        dummy_input,
        encoder_onnx_path,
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
    export_paths["encoder_onnx"] = str(encoder_onnx_path)
    print(f"  Encoder exported to: {encoder_onnx_path}")
    
    # Export policy to ONNX (without RNN for simplicity)
    policy = models["policy"]
    policy.eval()
    
    # Create dummy input for policy
    dummy_latent = torch.randn(1, 256, device=device)
    
    # Export policy
    policy_onnx_path = export_path / "policy.onnx"
    torch.onnx.export(
        policy,
        dummy_latent,
        policy_onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['latent'],
        output_names=['action_logits', 'value'],
        dynamic_axes={
            'latent': {0: 'batch_size'},
            'action_logits': {0: 'batch_size'},
            'value': {0: 'batch_size'}
        }
    )
    export_paths["policy_onnx"] = str(policy_onnx_path)
    print(f"  Policy exported to: {policy_onnx_path}")
    
    return export_paths


def export_planner_config(
    config: Dict[str, Any],
    export_dir: str
) -> str:
    """Export planner configuration."""
    print("Exporting planner configuration...")
    
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    # Extract planner configuration
    planner_config = config.get("planner", {})
    
    # Add additional metadata
    export_config = {
        "planner": planner_config,
        "export_info": {
            "export_time": time.time(),
            "config_hash": hash(str(config)),
            "version": "1.0"
        }
    }
    
    planner_path = export_path / "planner_cfg.json"
    with open(planner_path, 'w') as f:
        json.dump(export_config, f, indent=2)
    
    print(f"  Planner config exported to: {planner_path}")
    return str(planner_path)


def export_skills(
    export_dir: str
) -> str:
    """Export skills binary."""
    print("Exporting skills...")
    
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    # Create dummy skills (in real implementation, this would be actual skills)
    skills = {
        "skills": [
            {
                "name": "shoot_enemy",
                "sequence": [2, 2, 2, 0, 0, 0],
                "initiation_condition": "enemy_visible",
                "termination_condition": "enemy_dead"
            },
            {
                "name": "move_forward",
                "sequence": [0, 0, 0, 1, 1, 1],
                "initiation_condition": "path_clear",
                "termination_condition": "obstacle_ahead"
            },
            {
                "name": "take_cover",
                "sequence": [0, 0, 0, 4, 4, 4],
                "initiation_condition": "under_fire",
                "termination_condition": "safe"
            }
        ],
        "metadata": {
            "num_skills": 3,
            "export_time": time.time(),
            "version": "1.0"
        }
    }
    
    skills_path = export_path / "skills.bin"
    torch.save(skills, skills_path)
    
    print(f"  Skills exported to: {skills_path}")
    return str(skills_path)


def create_model_card(
    config: Dict[str, Any],
    checkpoint_path: str,
    export_paths: Dict[str, str],
    metrics: Optional[Dict[str, float]] = None
) -> str:
    """Create a model card for the exported model."""
    print("Creating model card...")
    
    export_path = Path(list(export_paths.values())[0]).parent
    
    model_card = {
        "model_info": {
            "name": "WaveJEPA Hybrid DOOM Agent",
            "version": "1.0",
            "description": "Hybrid pixel-based agent combining reactive policy and planning",
            "architecture": "IMPALA + LSTM + Actor-Critic + JEPA",
            "created_at": time.time()
        },
        "export_info": {
            "checkpoint_path": checkpoint_path,
            "export_paths": export_paths,
            "export_time": time.time()
        },
        "config": config,
        "metrics": metrics or {},
        "usage": {
            "input_shape": [1, 4, 72, 128],
            "output_shape": [7],  # action logits
            "device": "cuda",
            "framework": "torch"
        }
    }
    
    card_path = export_path / "model_card.json"
    with open(card_path, 'w') as f:
        json.dump(model_card, f, indent=2)
    
    print(f"  Model card created: {card_path}")
    return str(card_path)


def export_inference(
    checkpoint_dir: str,
    export_dir: str,
    config_path: Optional[str] = None,
    device: str = "cuda"
):
    """Export models for inference."""
    print(f"Starting inference export")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Export directory: {export_dir}")
    print(f"Device: {device}")
    
    # Find best checkpoint
    checkpoint_path = Path(checkpoint_dir)
    best_checkpoint = None
    
    for checkpoint_file in checkpoint_path.glob("best_*.pt"):
        if best_checkpoint is None or checkpoint_file.stat().st_mtime > best_checkpoint.stat().st_mtime:
            best_checkpoint = checkpoint_file
    
    if best_checkpoint is None:
        print("No best checkpoint found!")
        return
    
    print(f"Using checkpoint: {best_checkpoint}")
    
    # Load checkpoint
    checkpoint = torch.load(str(best_checkpoint), map_location=device)
    metadata = checkpoint.get("metadata", {})
    
    print(f"Checkpoint step: {checkpoint.get('step', 0)}")
    print(f"Checkpoint phase: {metadata.get('phase', 'unknown')}")
    
    # Load configuration
    if config_path:
        config = load_config(config_path)
    else:
        # Use default config
        config = {
            "encoder": {
                "in_channels": 4,
                "base_channels": 16,
                "latent_dim": 256,
                "input_height": 72,
                "input_width": 128,
                "use_rnn": True,
                "rnn_type": "lstm",
                "rnn_hidden_size": 256
            },
            "policy": {
                "action_dim": 7,
                "hidden_dim": 256,
                "num_layers": 2,
                "activation": "relu",
                "action_type": "discrete",
                "multi_binary": False,
                "use_layer_norm": True,
                "use_feature_norm": True
            },
            "rnn": {
                "hidden_size": 256,
                "num_layers": 1,
                "dropout": 0.1,
                "bidirectional": False
            },
            "planner": {
                "horizon": 12,
                "num_candidates": 512,
                "mix": {
                    "random_ratio": 0.6,
                    "option_ratio": 0.3,
                    "hybrid_ratio": 0.1
                }
            }
        }
    
    # Create models
    models = create_export_models(config, device)
    
    # Load weights from checkpoint
    for name, model in models.items():
        if name in checkpoint["models"]:
            model.load_state_dict(checkpoint["models"][name])
            print(f"Loaded weights for {name}")
    
    # Set models to evaluation mode
    for model in models.values():
        model.eval()
    
    # Export to TorchScript
    torchscript_paths = export_torchscript(models, export_dir, device)
    
    # Export to ONNX
    onnx_paths = export_onnx(models, export_dir, device)
    
    # Export planner configuration
    planner_path = export_planner_config(config, export_dir)
    
    # Export skills
    skills_path = export_skills(export_dir)
    
    # Combine all export paths
    all_export_paths = {**torchscript_paths, **onnx_paths}
    all_export_paths["planner_config"] = planner_path
    all_export_paths["skills"] = skills_path
    
    # Create model card
    metrics = metadata.get("metrics_snapshot", {})
    model_card_path = create_model_card(config, str(best_checkpoint), all_export_paths, metrics)
    
    print(f"\n{'='*50}")
    print(f"Export completed!")
    print(f"{'='*50}")
    print(f"Export directory: {export_dir}")
    print(f"Files exported:")
    for name, path in all_export_paths.items():
        print(f"  {name}: {path}")
    print(f"  model_card: {model_card_path}")
    
    # Verify exports
    print(f"\nVerifying exports...")
    for name, path in all_export_paths.items():
        if os.path.exists(path):
            print(f"  ✅ {name}: {os.path.getsize(path)} bytes")
        else:
            print(f"  ❌ {name}: File not found")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Export WaveJEPA models for inference")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--export_dir", type=str, required=True, help="Export directory")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.checkpoint_dir):
        print(f"Checkpoint directory not found: {args.checkpoint_dir}")
        sys.exit(1)
    
    if args.config and not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        sys.exit(1)
    
    # Run export
    export_inference(
        checkpoint_dir=args.checkpoint_dir,
        export_dir=args.export_dir,
        config_path=args.config,
        device=args.device
    )


if __name__ == "__main__":
    main()
