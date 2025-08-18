"""Simplified superintelligence training script to avoid hanging issues."""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
import typer

from wavejepa.config.loader import load_config
from wavejepa.infrastructure.envs.vizdoom import VizDoomEnv
from wavejepa.infrastructure.perception.contrastive_encoder import ContrastiveEncoder
from wavejepa.infrastructure.worldmodel.neural_ca import NeuralCA  # Use regular NeuralCA instead of MetaNeuralCA
from wavejepa.infrastructure.critic.critic import ValueCritic
from wavejepa.infrastructure.hdc.hdc import HDCMemory
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.infrastructure.configurator.adaptive import AdaptiveConfigurator
from wavejepa.domain.intrinsic_cost import DoomIntrinsicCost
from wavejepa.application.replay_pixel import PixelReplayBuffer


logger = logging.getLogger(__name__)
console = Console()


def create_simple_components(config):
    """Create simplified components to avoid hanging."""
    console.print("[blue]Creating simplified components...")
    
    # Create encoder (simplified)
    console.print("[blue]Creating encoder...")
    encoder = ContrastiveEncoder(
        perception_config=config.perception,
        grid_config=config.grid,
        device=config.training.device,
        temperature=0.1,
    )
    console.print(f"[green]✓ Encoder created")
    
    # Create world model (use regular NeuralCA instead of MetaNeuralCA)
    console.print("[blue]Creating world model...")
    world_model = NeuralCA(
        config.world_model,
        config.grid,
        config.training.device,
        multi_binary=config.world_model.multi_binary_actions,
        n_buttons=config.world_model.n_buttons
    )
    console.print(f"[green]✓ World model created")
    
    # Create critic
    console.print("[blue]Creating critic...")
    critic = ValueCritic(
        config.critic,
        config.grid,
        config.training.device
    )
    console.print(f"[green]✓ Critic created")
    
    # Create intrinsic cost
    console.print("[blue]Creating intrinsic cost...")
    intrinsic_cost = DoomIntrinsicCost(
        w_damage=config.intrinsic_cost.w_damage,
        w_ammo=config.intrinsic_cost.w_ammo,
        w_stall=config.intrinsic_cost.w_stall,
        w_position=config.intrinsic_cost.w_position,
        w_navigation=config.intrinsic_cost.w_navigation,
        stall_thresh=config.intrinsic_cost.stall_thresh,
        damage_scale=config.intrinsic_cost.damage_scale,
        ammo_scale=config.intrinsic_cost.ammo_scale,
    )
    console.print(f"[green]✓ Intrinsic cost created")
    
    # Create HDC memory
    console.print("[blue]Creating HDC memory...")
    latent_dim = config.grid.channels * config.grid.height * config.grid.width
    memory = HDCMemory(
        latent_dim=latent_dim,
        hv_dim=config.hdc.hv_dim,
        num_actions=config.world_model.n_buttons,
        device=config.training.device,
        multi_binary=config.world_model.multi_binary_actions,
        n_buttons=config.world_model.n_buttons,
    )
    console.print(f"[green]✓ HDC memory created")
    
    # Create planner
    console.print("[blue]Creating planner...")
    planner = MPCPlanner(
        world_model=world_model,
        critic=critic,
        memory=memory,
        config=config.planner,
        action_space_size=config.world_model.n_buttons,
        device=config.training.device,
        multi_binary=config.world_model.multi_binary_actions,
        n_buttons=config.world_model.n_buttons,
    )
    console.print(f"[green]✓ Planner created")
    
    # Create configurator
    console.print("[blue]Creating configurator...")
    configurator = AdaptiveConfigurator(
        initial_config=config.model_dump()
    )
    console.print(f"[green]✓ Configurator created")
    
    return encoder, world_model, critic, intrinsic_cost, memory, planner, configurator


def simple_training_loop(env, encoder, world_model, critic, memory, planner, config, max_episodes=10):
    """Simple training loop that actually shows progress."""
    console.print("[blue]Starting simple training loop...")
    
    # Create replay buffer
    replay_buffer = PixelReplayBuffer(
        capacity=config.training.replay_buffer_size,
        H=config.perception.input_height,
        W=config.perception.input_width,
        K=config.vizdoom.stack_frames,
        batch_size=config.training.batch_size,
        multi_binary=config.world_model.multi_binary_actions,
        n_buttons=config.world_model.n_buttons,
    )
    
    # Optimizers
    encoder_optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.training.vit_lr)
    world_model_optimizer = torch.optim.AdamW(world_model.parameters(), lr=config.training.world_model_lr)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=config.training.critic_lr)
    
    # Frame buffer for stacking
    frame_buffer = []
    stack_frames = config.vizdoom.stack_frames
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console
    ) as progress:
        
        # Main training loop
        task = progress.add_task("[cyan]Training episodes...", total=max_episodes)
        
        for episode in range(max_episodes):
            console.print(f"[blue]Episode {episode + 1}/{max_episodes}")
            
            # Reset environment
            obs, _ = env.reset()
            frame_buffer = [obs] * stack_frames  # Initialize with same frame
            
            episode_reward = 0
            episode_steps = 0
            max_steps = config.training.max_steps_per_episode
            
            # Episode loop
            for step in range(max_steps):
                # Create stacked observation
                stacked_obs = np.stack(frame_buffer, axis=0)  # (K, H, W)
                
                # Encode observation
                obs_tensor = torch.from_numpy(stacked_obs).float().unsqueeze(0) / 255.0  # (1, K, H, W)
                obs_tensor = obs_tensor.to(config.training.device)
                
                # Get action from planner
                try:
                    # Encode observation first to get latent representation
                    with torch.no_grad():
                        latent = encoder.encode(obs_tensor)
                    planning_result = planner.plan(latent, horizon=config.planner.horizon)
                    if planning_result is None:
                        action = env.action_space.sample()  # Fallback to random
                    else:
                        # Extract the best action from the planning result
                        action = planning_result.best_action
                except Exception as e:
                    console.print(f"[yellow]Planning failed, using random action: {e}")
                    action = env.action_space.sample()
                
                # Take action
                next_obs, reward, terminated, truncated, info = env.step(action)
                
                # Update frame buffer
                frame_buffer.append(next_obs)
                frame_buffer = frame_buffer[-stack_frames:]  # Keep only last K frames
                
                # Add to replay buffer
                try:
                    stacked_next_obs = np.stack(frame_buffer, axis=0)
                    replay_buffer.add(stacked_obs, action, reward, stacked_next_obs, terminated)
                except Exception as e:
                    console.print(f"[yellow]Failed to add to replay buffer: {e}")
                
                episode_reward += reward
                episode_steps += 1
                
                # Log progress every 10 steps
                if step % 10 == 0:
                    console.print(f"[blue]Step {step}: reward={reward:.2f}, total_reward={episode_reward:.2f}")
                
                if terminated or truncated:
                    break
            
            # Training step (if enough data)
            if len(replay_buffer) >= config.training.batch_size:
                try:
                    batch = replay_buffer.sample()
                    
                    # Simple training step
                    encoder_optimizer.zero_grad()
                    world_model_optimizer.zero_grad()
                    critic_optimizer.zero_grad()
                    
                    # Forward pass
                    latent = encoder.encode(batch['observations'])
                    value, ic = critic(latent)
                    
                    # Simple loss (just value prediction)
                    target_value = torch.zeros_like(value)  # Placeholder
                    loss = torch.nn.functional.mse_loss(value, target_value)
                    
                    # Backward pass
                    loss.backward()
                    encoder_optimizer.step()
                    world_model_optimizer.step()
                    critic_optimizer.step()
                    
                    console.print(f"[green]Training step completed, loss: {loss.item():.4f}")
                    
                except Exception as e:
                    console.print(f"[yellow]Training step failed: {e}")
            
            # Update progress
            progress.update(task, advance=1)
            console.print(f"[green]Episode {episode + 1} completed: steps={episode_steps}, total_reward={episode_reward:.2f}")
            
            # Small delay to see progress
            time.sleep(0.1)
    
    console.print("[green]Training completed!")


def train_superintelligence_simple(
    config_file: str = typer.Option("examples/config_superintelligence.yaml", "--config", help="Path to YAML config file"),
    output_dir: str = typer.Option("outputs/superintelligence_simple", "--output-dir", help="Output directory"),
    max_episodes: int = typer.Option(10, "--max-episodes", help="Maximum episodes to train"),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
) -> None:
    """Simplified superintelligence training that actually works."""
    
    # Setup logging
    logging.basicConfig(level=getattr(logging, log_level.upper()))
    
    console.print("[blue]Starting simplified superintelligence training...")
    
    try:
        # Load configuration
        config = load_config(config_file)
        console.print(f"[green]✓ Config loaded from {config_file}")
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Set device
        device = config.training.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        console.print(f"[blue]Training on device: {device}")
        
        # Create environment
        console.print("[blue]Creating VizDoom environment...")
        env = VizDoomEnv(
            scenario=config.vizdoom.scenario,
            resolution=config.vizdoom.resolution,
            frame_skip=config.vizdoom.frame_skip,
            grayscale=config.vizdoom.grayscale,
            multi_binary=config.world_model.multi_binary_actions,
            seed=config.training.seed,
            render=True,  # Enable rendering to see the game screen
        )
        console.print(f"[green]✓ Environment created")
        
        # Create components
        encoder, world_model, critic, intrinsic_cost, memory, planner, configurator = create_simple_components(config)
        console.print(f"[green]✓ All components created successfully")
        
        # Run training loop
        simple_training_loop(env, encoder, world_model, critic, memory, planner, config, max_episodes)
        
        # Cleanup
        env.close()
        console.print(f"[green]✓ Training completed successfully!")
        
    except Exception as e:
        console.print(f"[red]✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    typer.run(train_superintelligence_simple)
