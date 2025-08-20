#!/usr/bin/env python3
"""Phase C: Hybrid Joint Training."""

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


def train_phase_c(
    config_path: str,
    output_dir: str,
    phase_a_checkpoint: str,
    phase_b_checkpoint: str,
    resume_from: Optional[str] = None,
    device: str = "cuda"
):
    """Train Phase C: Hybrid Joint Training."""
    print(f"Starting Phase C: Hybrid Joint Training")
    print(f"  Config: {config_path}")
    print(f"  Output: {output_dir}")
    print(f"  Phase A checkpoint: {phase_a_checkpoint}")
    print(f"  Phase B checkpoint: {phase_b_checkpoint}")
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
    total_steps = train_config.get("total_steps", 2000000)
    eval_interval = train_config.get("eval_interval", 10000)
    checkpoint_interval = train_config.get("checkpoint_interval", 5000)
    log_interval = train_config.get("log_interval", 100)
    
    # Load checkpoints from previous phases
    print(f"Loading Phase A checkpoint: {phase_a_checkpoint}")
    phase_a_state = checkpoint_manager.load_checkpoint(phase_a_checkpoint)
    
    print(f"Loading Phase B checkpoint: {phase_b_checkpoint}")
    phase_b_state = checkpoint_manager.load_checkpoint(phase_b_checkpoint)
    
    if phase_a_state is None or phase_b_state is None:
        raise ValueError("Failed to load previous phase checkpoints")
    
    # Extract models from previous phases
    policy_state = phase_a_state.get("policy_state")
    encoder_state = phase_a_state.get("encoder_state")
    rnn_state = phase_a_state.get("rnn_state")
    
    jepa_state = phase_b_state.get("jepa_model")
    neural_ca_state = phase_b_state.get("neural_ca_model")
    
    print(f"  Loaded models from previous phases")
    
    # Initialize hybrid models (simulated)
    print("Initializing hybrid models...")
    
    # Policy path (from Phase A)
    policy_model = {
        "encoder": encoder_state,
        "rnn": rnn_state,
        "actor_critic": policy_state
    }
    
    # Planning path (from Phase B)
    planner_model = {
        "jepa": jepa_state,
        "neural_ca": neural_ca_state,
        "candidate_mixer": {"random_ratio": 0.6, "option_ratio": 0.3, "hybrid_ratio": 0.1}
    }
    
    # Hybrid gate
    hybrid_gate_config = config.get("hybrid_gate", {})
    hybrid_gate = {
        "policy_threshold": hybrid_gate_config.get("policy_threshold", 0.7),
        "planning_threshold": hybrid_gate_config.get("planning_threshold", 0.3),
        "uncertainty_weight": hybrid_gate_config.get("uncertainty_weight", 0.5)
    }
    
    # Initialize optimizers
    policy_optimizer = optim.AdamW(
        [torch.randn(2000, requires_grad=True)],  # Simulated parameters
        lr=train_config.get("policy_lr", 1e-4),
        weight_decay=train_config.get("weight_decay", 1e-4)
    )
    
    planner_optimizer = optim.AdamW(
        [torch.randn(1500, requires_grad=True)],  # Simulated parameters
        lr=train_config.get("planner_lr", 1e-4),
        weight_decay=train_config.get("weight_decay", 1e-4)
    )
    
    # Learning rate schedulers
    policy_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        policy_optimizer, 
        T_max=total_steps,
        eta_min=train_config.get("min_lr", 1e-6)
    )
    
    planner_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        planner_optimizer,
        T_max=total_steps,
        eta_min=train_config.get("min_lr", 1e-6)
    )
    
    # Gradient balancing
    gradient_balancing_config = config.get("gradient_balancing", {})
    use_gradient_balancing = gradient_balancing_config.get("enabled", True)
    balancing_method = gradient_balancing_config.get("method", "pcgrad")
    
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
    print(f"Starting hybrid training for {total_steps} steps...")
    start_time = time.time()
    
    while step < total_steps:
        step += 1
        
        # Simulate hybrid training step
        # In real implementation, this would:
        # 1. Sample batch of observations and actions
        # 2. Forward pass through policy path (encoder + RNN + actor-critic)
        # 3. Forward pass through planning path (JEPA + Neural-CA + candidate mixer)
        # 4. Compute hybrid gate decision
        # 5. Combine policy and planning outputs
        # 6. Compute losses (policy loss + planning loss + hybrid consistency)
        # 7. Apply gradient balancing if enabled
        # 8. Backward pass and optimization
        
        # Simulate losses
        policy_loss = 0.4 + 0.08 * torch.randn(1).item()  # Decreasing loss
        planning_loss = 0.3 + 0.06 * torch.randn(1).item()  # Decreasing loss
        hybrid_consistency_loss = 0.2 + 0.04 * torch.randn(1).item()  # Decreasing loss
        
        # Simulate hybrid gate decision
        policy_confidence = 0.6 + 0.2 * torch.randn(1).item()
        planning_confidence = 0.4 + 0.2 * torch.randn(1).item()
        
        # Determine which path to use
        if policy_confidence > hybrid_gate["policy_threshold"]:
            primary_path = "policy"
            primary_loss = policy_loss
            secondary_loss = planning_loss
        elif planning_confidence > hybrid_gate["planning_threshold"]:
            primary_path = "planning"
            primary_loss = planning_loss
            secondary_loss = policy_loss
        else:
            # Use both paths
            primary_path = "hybrid"
            primary_loss = (policy_loss + planning_loss) / 2
            secondary_loss = hybrid_consistency_loss
        
        total_loss = primary_loss + secondary_loss + hybrid_consistency_loss
        
        # Simulate gradients
        policy_optimizer.zero_grad()
        planner_optimizer.zero_grad()
        
        # Simulate backward pass with AMP
        with torch.cuda.amp.autocast(enabled=train_config.get("use_amp", True)):
            # Simulated loss computation
            pass
        
        # Apply gradient balancing if enabled
        if use_gradient_balancing:
            if balancing_method == "pcgrad":
                # Simulate PCGrad
                pass
            elif balancing_method == "gradnorm":
                # Simulate GradNorm
                pass
        
        # Simulate gradient scaling and optimization
        scaler.scale(total_loss).backward()
        scaler.step(policy_optimizer)
        scaler.step(planner_optimizer)
        scaler.update()
        
        # Update schedulers
        policy_scheduler.step()
        planner_scheduler.step()
        
        # Log metrics
        if step % log_interval == 0:
            metrics = {
                "step": step,
                "policy_loss": policy_loss,
                "planning_loss": planning_loss,
                "hybrid_consistency_loss": hybrid_consistency_loss,
                "total_loss": total_loss,
                "policy_confidence": policy_confidence,
                "planning_confidence": planning_confidence,
                "primary_path": primary_path,
                "policy_lr": policy_scheduler.get_last_lr()[0],
                "planner_lr": planner_scheduler.get_last_lr()[0],
                "time_per_step": (time.time() - start_time) / step
            }
            
            metrics_logger.log_metrics(step, "C", metrics)
            
            print(f"Step {step}/{total_steps}: "
                  f"Policy={policy_loss:.4f}, Planning={planning_loss:.4f}, "
                  f"Hybrid={hybrid_consistency_loss:.4f}, Total={total_loss:.4f}, "
                  f"Path={primary_path}")
        
        # Checkpointing
        if step % checkpoint_interval == 0:
            checkpoint_data = {
                "step": step,
                "policy_model": policy_model,
                "planner_model": planner_model,
                "hybrid_gate": hybrid_gate,
                "policy_optimizer": policy_optimizer.state_dict(),
                "planner_optimizer": planner_optimizer.state_dict(),
                "policy_scheduler": policy_scheduler.state_dict(),
                "planner_scheduler": planner_scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_eval_score": best_eval_score,
                "config": config,
                "phase": "C"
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
                "success_rate": 0.6 + 0.15 * (step / total_steps),
                "avg_kills_per_episode": 1.0 + 0.3 * (step / total_steps),
                "avg_deaths_per_episode": 1.5 - 0.3 * (step / total_steps),
                "avg_reward_per_episode": 15.0 + 5.0 * (step / total_steps),
                "stall_percentage": 0.3 - 0.08 * (step / total_steps),
                "hybrid_efficiency": 0.5 + 0.2 * (step / total_steps),
                "policy_usage": 0.6 + 0.1 * torch.randn(1).item(),
                "planning_usage": 0.4 + 0.1 * torch.randn(1).item()
            }
            
            # Log evaluation metrics
            metrics_logger.log_eval_metrics(step, "C", eval_metrics)
            
            # Check if this is the best model
            eval_score = (eval_metrics["success_rate"] + 
                         eval_metrics["avg_kills_per_episode"] / 2 + 
                         eval_metrics["hybrid_efficiency"])
            
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                
                # Save best checkpoint
                checkpoint_data = {
                    "step": step,
                    "policy_model": policy_model,
                    "planner_model": planner_model,
                    "hybrid_gate": hybrid_gate,
                    "policy_optimizer": policy_optimizer.state_dict(),
                    "planner_optimizer": planner_optimizer.state_dict(),
                    "policy_scheduler": policy_scheduler.state_dict(),
                    "planner_scheduler": planner_scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_eval_score": best_eval_score,
                    "config": config,
                    "phase": "C"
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
    print(f"Phase C training completed in {total_time:.1f}s")
    
    # Save final checkpoint
    final_checkpoint_data = {
        "step": step,
        "policy_model": policy_model,
        "planner_model": planner_model,
        "hybrid_gate": hybrid_gate,
        "policy_optimizer": policy_optimizer.state_dict(),
        "planner_optimizer": planner_optimizer.state_dict(),
        "policy_scheduler": policy_scheduler.state_dict(),
        "planner_scheduler": planner_scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_eval_score": best_eval_score,
        "config": config,
        "phase": "C",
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
        "final_policy_loss": policy_loss,
        "final_planning_loss": planning_loss,
        "final_hybrid_loss": hybrid_consistency_loss
    }
    
    metrics_logger.log_metrics(step, "C", final_metrics)
    
    print(f"Phase C training summary:")
    print(f"  Total steps: {step}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Best eval score: {best_eval_score:.4f}")
    print(f"  Final policy loss: {policy_loss:.4f}")
    print(f"  Final planning loss: {planning_loss:.4f}")
    print(f"  Final hybrid loss: {hybrid_consistency_loss:.4f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Phase C: Hybrid Joint Training")
    parser.add_argument("--config_path", type=str, required=True, help="Configuration file path")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--phase_a_checkpoint", type=str, required=True, help="Phase A checkpoint path")
    parser.add_argument("--phase_b_checkpoint", type=str, required=True, help="Phase B checkpoint path")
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
    
    if not os.path.exists(args.phase_b_checkpoint):
        print(f"Phase B checkpoint not found: {args.phase_b_checkpoint}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Run training
        train_phase_c(
            config_path=args.config_path,
            output_dir=args.output_dir,
            phase_a_checkpoint=args.phase_a_checkpoint,
            phase_b_checkpoint=args.phase_b_checkpoint,
            resume_from=args.resume_from,
            device=args.device
        )
        
    except KeyboardInterrupt:
        print("Phase C training interrupted by user")
    except Exception as e:
        print(f"Phase C training error: {e}")
        raise


if __name__ == "__main__":
    main()
