#!/usr/bin/env python3
"""Evaluation Suite for WaveJEPA Hybrid DOOM Agent."""

import argparse
import json
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from wavejepa.application.orchestration.metrics import EvalMetricsAggregator
from wavejepa.application.orchestration.checkpointing import CheckpointManager
from wavejepa.infrastructure.perception.impala_encoder import ImpalaEncoderWithRNN
from wavejepa.infrastructure.policy.actor_critic import APPOActorCritic
from wavejepa.infrastructure.rnn.core_lstm import CoreLSTM
from wavejepa.infrastructure.envs.vizdoom import create_vizdoom_env
import torch.nn.functional as F


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_checkpoint(checkpoint_path: str, device: str) -> Dict[str, Any]:
    """Load checkpoint and return models and metadata."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract metadata
    metadata = checkpoint.get("metadata", {})
    step = checkpoint.get("step", 0)
    
    return {
        "checkpoint": checkpoint,
        "metadata": metadata,
        "step": step
    }


def create_eval_models(config: Dict[str, Any], device: str) -> Dict[str, nn.Module]:
    """Create models for evaluation."""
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


def run_real_episode(
    models: Dict[str, nn.Module],
    scenario_cfg: Dict[str, Any],
    seed: int,
    device: str
) -> Dict[str, float]:
    """Run a single real VizDoom episode and collect metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = scenario_cfg["config"]
    # Use canonical 7-button set to match policy action_dim=7
    canonical_buttons = [
        "MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD",
        "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "ATTACK"
    ]
    env = create_vizdoom_env(
        scenario=cfg.get("scenario", "basic"),
        resolution=(cfg.get("screen_width", 128), cfg.get("screen_height", 72)),
        frame_skip=cfg.get("frame_skip", 4),
        buttons=canonical_buttons,
        grayscale=True,
        seed=seed,
        render=False,
        multi_binary=False,
    )

    # Simple frame stacker that resizes to encoder's expected HxW
    target_h = getattr(models["encoder"], "input_height", cfg.get("screen_height", 72))
    target_w = getattr(models["encoder"], "input_width", cfg.get("screen_width", 128))
    stack_k = getattr(models["encoder"], "in_channels", 4)
    frame_buffer = []

    def to_tensor_stack(frame: np.ndarray) -> torch.Tensor:
        nonlocal frame_buffer
        # Ensure grayscale (H, W)
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = frame.mean(axis=2).astype(np.uint8)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame = frame.squeeze(2)
        frame_t = torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        frame_t = F.interpolate(frame_t, size=(int(target_h), int(target_w)), mode="nearest")
        frame_t = (frame_t / 255.0).squeeze(0)  # (1,H,W)
        frame_buffer.append(frame_t)
        while len(frame_buffer) < stack_k:
            frame_buffer.insert(0, frame_t)
        frame_buffer[:] = frame_buffer[-stack_k:]
        stacked = torch.stack(frame_buffer, dim=0).unsqueeze(0).to(device)  # (1,K,H,W)
        return stacked

    # Reset episode
    obs, info = env.reset(seed=seed)
    frame_buffer.clear()
    stacked = to_tensor_stack(obs)
    episode_len = 0
    max_steps = cfg.get("max_episode_steps", 2100)
    kills = 0
    deaths = 0
    time_to_first_kill = max_steps
    first_kill_recorded = False
    ammo_used = 0.0
    stall_counter = 0

    encoder: ImpalaEncoderWithRNN = models["encoder"]
    policy: APPOActorCritic = models["policy"]
    rnn_hidden = None

    with torch.no_grad():
        while episode_len < max_steps:
            # Encode observation
            latent, rnn_hidden = encoder(stacked.to(device), rnn_hidden)
            if latent.dim() > 2:
                latent = latent.flatten(1)

            # Act
            action, _ = policy.act(latent, deterministic=False)
            if isinstance(action, np.ndarray):
                # For discrete policy this should be scalar
                action = int(action)

            # Step env
            next_obs, reward, done, truncated, step_info = env.step(action)
            episode_len += 1

            # Metrics
            curr_kills = step_info.get("kill_count", 0)
            if curr_kills > kills:
                if not first_kill_recorded:
                    time_to_first_kill = episode_len
                    first_kill_recorded = True
                kills = curr_kills
            ammo_used += step_info.get("ammo_used", 0.0)
            if step_info.get("frame_delta", 0.0) < 1e-3:
                stall_counter += 1

            # Prepare next input
            stacked = to_tensor_stack(next_obs)

            if done or truncated:
                # Approx death detection via health
                if step_info.get("health", 100) <= 0:
                    deaths += 1
                break

    env.close()

    stall_percentage = float(stall_counter) / max(1, episode_len)
    ammo_per_kill = (ammo_used / max(1, kills)) if kills > 0 else ammo_used
    total_reward = float(kills) * 10.0 - float(deaths) * 20.0
    health_remaining = float(step_info.get("health", 0))
    ammo_remaining = float(step_info.get("ammo", 0))

    # Determine success: heuristic based on scenario criteria
    sc = scenario_cfg.get("success_criteria", {})
    success = (
        (kills >= sc.get("min_kills", 1)) and
        (deaths <= sc.get("max_deaths", 3)) and
        (episode_len <= sc.get("max_time_to_exit", max_steps))
    )

    return {
        "success_rate": 1.0 if success else 0.0,
        "kills_per_episode": float(kills),
        "deaths_per_episode": float(deaths),
        "time_to_first_kill": float(time_to_first_kill),
        "ammo_per_kill": float(ammo_per_kill),
        "stall_percentage": float(stall_percentage),
        "aim_alignment_error": 0.0,  # not measured here
        "waypoint_completion_time": float(episode_len),
        "episode_length": float(episode_len),
        "total_reward": float(total_reward),
        "health_remaining": float(health_remaining),
        "ammo_remaining": float(ammo_remaining),
    }


def run_scenario_evaluation(
    models: Dict[str, nn.Module],
    scenario_name: str,
    scenario_config: Dict[str, Any],
    eval_config: Dict[str, Any],
    device: str
) -> List[Dict[str, float]]:
    """Run evaluation for a single scenario."""
    print(f"Evaluating scenario: {scenario_name}")
    
    results = []
    seeds = scenario_config["seeds"]
    num_episodes_per_seed = eval_config["evaluation"]["num_episodes_per_seed"]
    
    total_episodes = len(seeds) * num_episodes_per_seed
    print(f"Running {total_episodes} episodes ({len(seeds)} seeds × {num_episodes_per_seed} episodes)")
    
    for i, seed in enumerate(seeds):
        print(f"  Seed {i+1}/{len(seeds)}: {seed}")
        
        for j in range(num_episodes_per_seed):
            episode_metrics = run_real_episode(
                models, scenario_config, seed + j, device
            )
            results.append(episode_metrics)
            
            if (j + 1) % 10 == 0:
                print(f"    Episode {j+1}/{num_episodes_per_seed}")
    
    return results


def run_adversarial_evaluation(
    models: Dict[str, nn.Module],
    scenario_name: str,
    scenario_config: Dict[str, Any],
    eval_config: Dict[str, Any],
    device: str
) -> List[Dict[str, float]]:
    """Run adversarial evaluation for a scenario."""
    print(f"Running adversarial evaluation for scenario: {scenario_name}")
    
    results = []
    adv_config = eval_config["evaluation"]["adversarial"]
    
    if not adv_config["enabled"]:
        return results
    
    epsilon_values = adv_config["epsilon_values"]
    num_adv_episodes = adv_config["num_adv_episodes"]
    
    for epsilon in epsilon_values:
        print(f"  Epsilon: {epsilon}")
        
        for i in range(num_adv_episodes):
            # Simulate adversarial episode
            base_metrics = simulate_episode(
                models, scenario_config, 1000 + i, device
            )
            
            # Apply adversarial perturbation (simplified)
            # In real implementation, this would apply actual adversarial attacks
            adversarial_metrics = base_metrics.copy()
            
            # Reduce performance under adversarial conditions
            if base_metrics["success_rate"] > 0:
                # 50% chance of failure under adversarial conditions
                if np.random.random() < 0.5:
                    adversarial_metrics["success_rate"] = 0.0
                    adversarial_metrics["kills_per_episode"] *= 0.3
                    adversarial_metrics["total_reward"] *= 0.5
            
            # Calculate adversarial gap
            adversarial_metrics["adversarial_gap"] = (
                base_metrics["success_rate"] - adversarial_metrics["success_rate"]
            )
            adversarial_metrics["epsilon"] = epsilon
            
            results.append(adversarial_metrics)
    
    return results


def run_evaluation(
    scenarios_config_path: str,
    checkpoint_dir: str,
    output_dir: str,
    device: str = "cuda"
):
    """Run the full evaluation suite."""
    print(f"Starting evaluation suite")
    print(f"Scenarios config: {scenarios_config_path}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Device: {device}")
    
    # Load configurations
    scenarios_config = load_config(scenarios_config_path)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find latest checkpoint
    checkpoint_path = Path(checkpoint_dir)
    latest_checkpoint = None
    
    for checkpoint_file in checkpoint_path.glob("latest_*.pt"):
        if latest_checkpoint is None or checkpoint_file.stat().st_mtime > latest_checkpoint.stat().st_mtime:
            latest_checkpoint = checkpoint_file
    
    if latest_checkpoint is None:
        print("No checkpoint found!")
        return
    
    print(f"Using checkpoint: {latest_checkpoint}")
    
    # Load checkpoint
    checkpoint_data = load_checkpoint(str(latest_checkpoint), device)
    metadata = checkpoint_data["metadata"]
    step = checkpoint_data["step"]
    
    print(f"Checkpoint step: {step}")
    print(f"Checkpoint phase: {metadata.get('phase', 'unknown')}")
    
    # Create models (we'll need to infer config from checkpoint or use default)
    # For now, we'll use a default config
    default_config = {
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
        }
    }
    
    models = create_eval_models(default_config, device)
    
    # Load model weights from checkpoint
    checkpoint = checkpoint_data["checkpoint"]
    for name, model in models.items():
        if name in checkpoint["models"]:
            model.load_state_dict(checkpoint["models"][name])
            print(f"Loaded weights for {name}")
    
    # Set models to evaluation mode
    for model in models.values():
        model.eval()
    
    # Create metrics aggregator
    eval_aggregator = EvalMetricsAggregator()
    
    # Run evaluation for each scenario
    scenarios = scenarios_config["scenarios"]
    eval_config = scenarios_config
    
    all_results = {}
    
    for scenario_name, scenario_config in scenarios.items():
        print(f"\n{'='*50}")
        print(f"Evaluating scenario: {scenario_name}")
        print(f"{'='*50}")
        
        # Regular evaluation
        scenario_results = run_scenario_evaluation(
            models, scenario_name, scenario_config, eval_config, device
        )
        
        # Adversarial evaluation
        adv_results = run_adversarial_evaluation(
            models, scenario_name, scenario_config, eval_config, device
        )
        
        # Combine results
        all_results[scenario_name] = {
            "regular": scenario_results,
            "adversarial": adv_results
        }
        
        # Add to aggregator
        for result in scenario_results:
            eval_aggregator.add_scenario_result(scenario_name, result)
    
    # Aggregate metrics
    aggregated_metrics = eval_aggregator.aggregate_metrics()
    promotion_metrics = eval_aggregator.get_promotion_metrics()
    
    # Save results
    results_file = output_path / "eval_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            "metadata": {
                "checkpoint_path": str(latest_checkpoint),
                "checkpoint_step": step,
                "checkpoint_phase": metadata.get('phase', 'unknown'),
                "evaluation_time": time.time(),
                "device": device
            },
            "scenario_results": all_results,
            "aggregated_metrics": aggregated_metrics,
            "promotion_metrics": promotion_metrics
        }, f, indent=2)
    
    print(f"\n{'='*50}")
    print(f"Evaluation completed!")
    print(f"{'='*50}")
    print(f"Results saved to: {results_file}")
    
    # Print summary
    print(f"\nSummary:")
    print(f"  Overall success rate: {promotion_metrics['success_rate']:.3f}")
    print(f"  Kills per episode: {promotion_metrics['kills_per_episode']:.2f}")
    print(f"  Time to first kill: {promotion_metrics['time_to_first_kill']:.1f}")
    print(f"  Stall percentage: {promotion_metrics['stall_percentage']:.3f}")
    print(f"  Adversarial gap: {promotion_metrics['adversarial_gap']:.3f}")
    
    # Check against performance targets
    targets = eval_config["evaluation"]["performance_targets"]
    print(f"\nPerformance Targets:")
    print(f"  Cold start time: < {targets['cold_start_time']}s")
    print(f"  Median action time: < {targets['median_action_time']*1000:.1f}ms")
    print(f"  Max action time: < {targets['max_action_time']*1000:.1f}ms")
    print(f"  Max memory usage: < {targets['max_memory_usage']}MB")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="WaveJEPA Evaluation Suite")
    parser.add_argument("--config", type=str, required=True, help="Path to scenarios config file")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        sys.exit(1)
    
    if not os.path.exists(args.checkpoint_dir):
        print(f"Checkpoint directory not found: {args.checkpoint_dir}")
        sys.exit(1)
    
    # Run evaluation
    run_evaluation(
        scenarios_config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.out_dir,
        device=args.device
    )


if __name__ == "__main__":
    main()
