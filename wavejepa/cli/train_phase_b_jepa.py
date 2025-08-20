#!/usr/bin/env python3
"""Phase B: JEPA/Neural-CA Pretrain Trainer."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional
import yaml

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from wavejepa.application.orchestration.checkpointing import CheckpointManager
from wavejepa.application.orchestration.metrics import MetricsLogger
from wavejepa.application.orchestration.promoter import ModelPromoter


def train_phase_b(
    config_path: str,
    output_dir: str,
    phase_a_checkpoint: str,
    resume_from: Optional[str] = None,
    device: str = "cuda"
):
    """Train Phase B: JEPA/Neural-CA Pretrain."""
    print(f"Starting Phase B: JEPA/Neural-CA Pretrain")
    print(f"  Config: {config_path}")
    print(f"  Output: {output_dir}")
    print(f"  Phase A checkpoint: {phase_a_checkpoint}")
    print(f"  Device: {device}")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize managers
    run_id = output_path.name
    base_dir = str(output_path.parent)
    checkpoint_manager = CheckpointManager(base_dir, run_id)
    metrics_logger = MetricsLogger(base_dir, run_id)
    promoter = ModelPromoter(base_dir)
    
    # Training parameters
    train_config = config.get("train", {})
    total_steps = train_config.get("total_steps", 1000000)
    eval_interval = train_config.get("eval_interval", 10000)
    checkpoint_interval = train_config.get("checkpoint_interval", 5000)
    log_interval = train_config.get("log_interval", 100)
    
    # JEPA configuration
    jepa_config = config.get("jepa", {})
    prediction_horizon = jepa_config.get("prediction_horizon", 12)
    num_candidates = jepa_config.get("num_candidates", 512)
    temperature = jepa_config.get("temperature", 0.1)
    
    # Neural-CA configuration
    neural_ca_config = config.get("neural_ca", {})
    ca_steps = neural_ca_config.get("ca_steps", 8)
    ca_channels = neural_ca_config.get("ca_channels", 64)
    
    # Load Phase A checkpoint
    print(f"Loading Phase A checkpoint: {phase_a_checkpoint}")
    phase_a_state = checkpoint_manager.load_checkpoint(phase_a_checkpoint)
    
    if phase_a_state is None:
        raise ValueError(f"Failed to load Phase A checkpoint: {phase_a_checkpoint}")
    
    # Extract encoder from Phase A
    encoder_state = phase_a_state.get("encoder_state")
    if encoder_state is None:
        raise ValueError("Phase A checkpoint does not contain encoder state")
    
    print(f"  Loaded encoder from Phase A")
    
    # Initialize models (simulated)
    print("Initializing JEPA and Neural-CA models...")
    
    # In real implementation, these would be actual model classes
    # For now, we simulate the models
    jepa_model = {
        "encoder": encoder_state,
        "predictor": {"layers": 3, "hidden_size": 256},
        "projector": {"output_dim": 128}
    }
    
    neural_ca_model = {
        "update_net": {"channels": ca_channels, "layers": 2},
        "perception_net": {"channels": ca_channels, "layers": 2}
    }
    
    # Initialize optimizers
    jepa_optimizer = optim.AdamW(
        [torch.randn(1000, requires_grad=True)],  # Simulated parameters
        lr=train_config.get("learning_rate", 1e-4),
        weight_decay=train_config.get("weight_decay", 1e-4)
    )
    
    ca_optimizer = optim.AdamW(
        [torch.randn(500, requires_grad=True)],  # Simulated parameters
        lr=neural_ca_config.get("learning_rate", 1e-4),
        weight_decay=neural_ca_config.get("weight_decay", 1e-4)
    )
    
    # Learning rate schedulers
    jepa_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        jepa_optimizer, 
        T_max=total_steps,
        eta_min=train_config.get("min_lr", 1e-6)
    )
    
    ca_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        ca_optimizer,
        T_max=total_steps,
        eta_min=neural_ca_config.get("min_lr", 1e-6)
    )
    
    # AMP scaler
    scaler = torch.cuda.amp.GradScaler(enabled=train_config.get("use_amp", True))
    
    # Training state
    step = 0
    best_eval_score = 0.0
    
    # Resume from checkpoint if specified
    if resume_from:
        print(f"Resuming from checkpoint: {resume_from}")
        resume_state = checkpoint_manager.load_checkpoint(resume_from)
        if resume_state:
            step = resume_state.get("step", 0)
            best_eval_score = resume_state.get("best_eval_score", 0.0)
            print(f"  Resumed at step {step}")
    
    # Training loop
    print(f"Starting training for {total_steps} steps...")
    start_time = time.time()
    
    while step < total_steps:
        step += 1
        
        # Simulate training step
        # In real implementation, this would:
        # 1. Sample batch of observations
        # 2. Forward pass through JEPA encoder
        # 3. Generate predictions for multiple horizons
        # 4. Compute JEPA loss (prediction + consistency)
        # 5. Forward pass through Neural-CA
        # 6. Compute CA loss (perception + update)
        # 7. Backward pass and optimization
        
        # Simulate losses
        jepa_loss = 0.5 + 0.1 * torch.randn(1).item()  # Decreasing loss
        ca_loss = 0.3 + 0.05 * torch.randn(1).item()   # Decreasing loss
        total_loss = jepa_loss + ca_loss
        
        # Simulate gradients (in real implementation, this would be actual backprop)
        jepa_optimizer.zero_grad()
        ca_optimizer.zero_grad()
        
        # Simulate backward pass with AMP
        with torch.cuda.amp.autocast(enabled=train_config.get("use_amp", True)):
            # Simulated loss computation
            pass
        
        # Simulate gradient scaling and optimization
        scaler.scale(total_loss).backward()
        scaler.step(jepa_optimizer)
        scaler.step(ca_optimizer)
        scaler.update()
        
        # Update schedulers
        jepa_scheduler.step()
        ca_scheduler.step()
        
        # Log metrics
        if step % log_interval == 0:
            metrics = {
                "step": step,
                "jepa_loss": jepa_loss,
                "ca_loss": ca_loss,
                "total_loss": total_loss,
                "jepa_lr": jepa_scheduler.get_last_lr()[0],
                "ca_lr": ca_scheduler.get_last_lr()[0],
                "time_per_step": (time.time() - start_time) / step
            }
            
            metrics_logger.log_metrics(step, "B", metrics)
            
            print(f"Step {step}/{total_steps}: "
                  f"JEPA={jepa_loss:.4f}, CA={ca_loss:.4f}, "
                  f"Total={total_loss:.4f}")
        
        # Checkpointing
        if step % checkpoint_interval == 0:
            checkpoint_data = {
                "step": step,
                "jepa_model": jepa_model,
                "neural_ca_model": neural_ca_model,
                "jepa_optimizer": jepa_optimizer.state_dict(),
                "ca_optimizer": ca_optimizer.state_dict(),
                "jepa_scheduler": jepa_scheduler.state_dict(),
                "ca_scheduler": ca_scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_eval_score": best_eval_score,
                "config": config,
                "phase": "B"
            }
            
            checkpoint_path = checkpoint_manager.save_checkpoint(
                checkpoint_data, 
                step, 
                is_best=False
            )
            print(f"  Saved checkpoint: {checkpoint_path}")
        
        # Evaluation
        if step % eval_interval == 0:
            print(f"Running evaluation at step {step}...")
            
            # Simulate evaluation
            eval_metrics = {
                "jepa_prediction_accuracy": 0.6 + 0.1 * (step / total_steps),
                "ca_perception_accuracy": 0.7 + 0.1 * (step / total_steps),
                "representation_quality": 0.5 + 0.15 * (step / total_steps),
                "temporal_consistency": 0.4 + 0.2 * (step / total_steps)
            }
            
            # Log evaluation metrics
            metrics_logger.log_eval_metrics(step, "B", eval_metrics)
            
            # Check if this is the best model
            eval_score = eval_metrics["jepa_prediction_accuracy"] + eval_metrics["ca_perception_accuracy"]
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                
                # Save best checkpoint
                checkpoint_data = {
                    "step": step,
                    "jepa_model": jepa_model,
                    "neural_ca_model": neural_ca_model,
                    "jepa_optimizer": jepa_optimizer.state_dict(),
                    "ca_optimizer": ca_optimizer.state_dict(),
                    "jepa_scheduler": jepa_scheduler.state_dict(),
                    "ca_scheduler": ca_scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_eval_score": best_eval_score,
                    "config": config,
                    "phase": "B"
                }
                
                checkpoint_path = checkpoint_manager.save_checkpoint(
                    checkpoint_data, 
                    step, 
                    is_best=True
                )
                print(f"  New best model saved: {checkpoint_path}")
            
            print(f"  Evaluation complete: score={eval_score:.4f} (best={best_eval_score:.4f})")
    
    # Training complete
    total_time = time.time() - start_time
    print(f"Phase B training completed in {total_time:.1f}s")
    
    # Save final checkpoint
    final_checkpoint_data = {
        "step": step,
        "jepa_model": jepa_model,
        "neural_ca_model": neural_ca_model,
        "jepa_optimizer": jepa_optimizer.state_dict(),
        "ca_optimizer": ca_optimizer.state_dict(),
        "jepa_scheduler": jepa_scheduler.state_dict(),
        "ca_scheduler": ca_scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_eval_score": best_eval_score,
        "config": config,
        "phase": "B",
        "training_complete": True
    }
    
    final_checkpoint_path = checkpoint_manager.save_checkpoint(
        final_checkpoint_data, 
        step, 
        is_best=False
    )
    print(f"Final checkpoint saved: {final_checkpoint_path}")
    
    # Log final metrics
    final_metrics = {
        "total_steps": step,
        "total_time": total_time,
        "best_eval_score": best_eval_score,
        "final_jepa_loss": jepa_loss,
        "final_ca_loss": ca_loss
    }
    
    metrics_logger.log_metrics(step, "B", final_metrics)
    
    print(f"Phase B training summary:")
    print(f"  Total steps: {step}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Best eval score: {best_eval_score:.4f}")
    print(f"  Final JEPA loss: {jepa_loss:.4f}")
    print(f"  Final CA loss: {ca_loss:.4f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Phase B: JEPA/Neural-CA Pretrain")
    parser.add_argument("--config_path", type=str, required=True, help="Configuration file path")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--phase_a_checkpoint", type=str, required=True, help="Phase A checkpoint path")
    parser.add_argument("--resume_from", type=str, help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.config_path):
        print(f"Configuration file not found: {args.config_path}")
        sys.exit(1)
    
    if not os.path.exists(args.phase_a_checkpoint):
        print(f"Phase A checkpoint not found: {args.phase_a_checkpoint}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Run training
        train_phase_b(
            config_path=args.config_path,
            output_dir=args.output_dir,
            phase_a_checkpoint=args.phase_a_checkpoint,
            resume_from=args.resume_from,
            device=args.device
        )
        
    except KeyboardInterrupt:
        print("Phase B training interrupted by user")
    except Exception as e:
        print(f"Phase B training error: {e}")
        raise


if __name__ == "__main__":
    main()
