"""VizDoom training CLI for WaveJEPA."""

import logging
import sys
import os
from pathlib import Path
from typing import Optional

import typer
import rich.logging
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

import torch
import numpy as np

from wavejepa.config.schemas import (
    WaveJEPAConfig, GridConfig, PerceptionConfig, WorldModelConfig, 
    CriticConfig, HDCConfig, PlannerConfig, TrainingConfig,
    IntrinsicCostConfig, EnvironmentConfig, ConfiguratorConfig
)
from wavejepa.application.agent import Agent
from wavejepa.application.configurator import create_configurator
from wavejepa.application.replay_pixel import PixelReplayBuffer
from wavejepa.application.training import create_encoder
from wavejepa.infrastructure.envs.vizdoom import create_vizdoom_env
from wavejepa.infrastructure.perception.adapters import VisionAdapter
from wavejepa.infrastructure.worldmodel.neural_ca import NeuralCA
from wavejepa.infrastructure.critic.critic import ValueCritic
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.domain.hdc import HDCMemory
from wavejepa.domain.intrinsic_cost_doom import create_doom_ic, doom_ic
from wavejepa.infrastructure.perception.monitors import create_monitors

# Try to import ViT encoder if available
try:
    from wavejepa.infrastructure.perception.vit_encoder import ViTEncoder
    VIT_AVAILABLE = True
except ImportError:
    VIT_AVAILABLE = False


app = typer.Typer(name="wavejepa-train-vizdoom", help="Train WaveJEPA on VizDoom")
console = Console()


def setup_logging(level: str = "INFO") -> None:
    """Setup rich logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[rich.logging.RichHandler(console=console, rich_tracebacks=True)]
    )


@app.command()
def main(
    steps: int = typer.Option(100_000, "--steps", help="Total training steps"),
    img_size: int = typer.Option(96, "--img-size", help="Input image size"),
    stack: int = typer.Option(4, "--stack", help="Number of frames to stack"),
    encoder: str = typer.Option("conv", "--encoder", help="Encoder type (conv|vit)"),
    patch: int = typer.Option(16, "--patch", help="Patch size for ViT"),
    vit_dim: int = typer.Option(256, "--vit-dim", help="ViT embedding dimension"),
    vit_depth: int = typer.Option(6, "--vit-depth", help="ViT transformer layers"),
    vit_heads: int = typer.Option(8, "--vit-heads", help="ViT attention heads"),
    ca_steps: int = typer.Option(3, "--ca-steps", help="Neural CA steps"),
    hd_topk: int = typer.Option(8, "--hd-topk", help="HDC top-k retrieval"),
    horizon: int = typer.Option(8, "--horizon", help="Planning horizon"),
    batch_size: int = typer.Option(64, "--batch-size", help="Training batch size"),
    lr: float = typer.Option(3e-4, "--lr", help="Learning rate"),
    tau: float = typer.Option(0.995, "--tau", help="EMA tau for target encoder"),
    buffer_size: int = typer.Option(50_000, "--buffer-size", help="Replay buffer size"),
    warmup_steps: int = typer.Option(2000, "--warmup-steps", help="Random warmup steps"),
    train_interval: int = typer.Option(10, "--train-interval", help="Steps between training"),
    train_steps: int = typer.Option(5, "--train-steps", help="Training steps per interval"),
    log_interval: int = typer.Option(5000, "--log-interval", help="Steps between logging"),
    checkpoint_interval: int = typer.Option(25000, "--checkpoint-interval", help="Steps between checkpoints"),
    scenario: str = typer.Option("basic.wad", "--scenario", help="VizDoom scenario"),
    frame_skip: int = typer.Option(4, "--frame-skip", help="Frame skip for VizDoom"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    device: str = typer.Option("auto", "--device", help="Device (cpu|cuda|auto)"),
    output_dir: str = typer.Option("outputs/vizdoom", "--output-dir", help="Output directory"),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume from checkpoint"),
    multi_binary: bool = typer.Option(False, "--multi-binary", help="Use multi-binary action space"),
    n_buttons: int = typer.Option(7, "--n-buttons", help="Number of buttons for multi-binary mode"),
    enable_monitors: bool = typer.Option(True, "--enable-monitors", help="Enable monitoring heads"),
    monitor_weight: float = typer.Option(0.1, "--monitor-weight", help="Weight for monitoring loss"),
) -> None:
    """Train WaveJEPA agent on VizDoom."""
    
    # Setup logging
    setup_logging(log_level)
    logger = logging.getLogger(__name__)
    
    try:
        # Validate encoder
        if encoder not in ["conv", "vit"]:
            raise ValueError(f"Invalid encoder: {encoder}. Must be 'conv' or 'vit'")
        if encoder == "vit" and not VIT_AVAILABLE:
            raise ValueError("ViT encoder not available. Use 'conv' instead.")
        
        # Auto-detect device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        console.print(f"[blue]Training VizDoom with {encoder} encoder on {device}")
        console.print(f"[blue]Steps: {steps}, Image size: {img_size}, Stack: {stack}")
        console.print(f"[blue]Multi-binary: {multi_binary}, Buttons: {n_buttons}, Monitors: {enable_monitors}")
        
        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create VizDoom environment
        console.print("[blue]Creating VizDoom environment...")
        env = create_vizdoom_env(
            scenario=scenario,
            resolution=(128, 128),  # Will be resized by adapter
            frame_skip=frame_skip,
            grayscale=True,
            seed=seed
        )
        
        # Create vision adapter
        console.print("[blue]Creating vision adapter...")
        adapter = VisionAdapter(
            img_size=img_size,
            stack=stack,
            keep_grayscale=True,
            device=device
        )
        
        # Calculate grid dimensions based on encoder and image size
        if encoder == "conv":
            # Conv encoder typically reduces by factor of 8-16
            grid_h = max(6, img_size // 12)
            grid_w = max(6, img_size // 12)
            grid_channels = 64
        else:  # vit
            # ViT with configurable patch size
            grid_h = img_size // patch
            grid_w = img_size // patch
            grid_channels = 64
        
        console.print(f"[blue]Grid configuration: {grid_channels}x{grid_h}x{grid_w}")
        
        # Create configuration
        config = WaveJEPAConfig(
            experiment_name=f"vizdoom_{encoder}_{img_size}x{img_size}",
            output_dir=str(output_path),
            
            grid=GridConfig(
                channels=grid_channels,
                height=grid_h,
                width=grid_w
            ),
            
            perception=PerceptionConfig(
                modality="vision",
                encoder_type=encoder,
                input_channels=stack,
                input_height=img_size,
                input_width=img_size,
                patch_size=patch if encoder == "vit" else 3,
                vit_dim=vit_dim,
                vit_depth=vit_depth,
                vit_heads=vit_heads,
                num_heads=vit_heads if encoder == "vit" else 1,  # Legacy
                num_layers=vit_depth if encoder == "vit" else 1,  # Legacy
            ),
            
                    world_model=WorldModelConfig(
            ca_steps=ca_steps,
            action_dim=n_buttons if multi_binary else 3,  # VizDoom: multi-binary or discrete
            ema_tau=tau,
        ),
            
            critic=CriticConfig(
                gamma=0.98,
            ),
            
            hdc=HDCConfig(
                retrieval_top_k=hd_topk,
            ),
            
            planner=PlannerConfig(
                horizon=horizon,
                num_candidates=128,
            ),
            
            training=TrainingConfig(
                max_episodes=9999999,  # Use steps instead
                world_model_lr=lr,
                critic_lr=lr,
                batch_size=batch_size,
                train_interval=train_interval,
                train_steps=train_steps,
                device=device,
                seed=seed,
            ),
            
            intrinsic_cost=IntrinsicCostConfig(
                cost_type="doom",
            ),
            
            environment=EnvironmentConfig(
                name="VizDoom",
            ),
            
            configurator=ConfiguratorConfig(),
        )
        
        # Create encoder
        console.print(f"[blue]Creating {encoder} encoder...")
        encoder_model = create_encoder(config, device)
        
        # Log encoder-specific information
        if encoder == "vit":
            console.print(f"[blue]ViT configuration: patch={patch}, dim={vit_dim}, depth={vit_depth}, heads={vit_heads}")
            console.print(f"[blue]Token count: {grid_h * grid_w} ({grid_h}x{grid_w})")
        console.print(f"[blue]Output grid: {grid_channels}x{grid_h}x{grid_w}")
        
        # Create world model
        console.print("[blue]Creating Neural CA world model...")
        world_model = NeuralCA(
            config.world_model,
            config.grid,
            device,
            multi_binary=multi_binary,
            n_buttons=n_buttons
        )
        
        # Create intrinsic cost function
        console.print("[blue]Creating DOOM intrinsic cost...")
        intrinsic_cost = create_doom_ic("basic")
        
        # Create critic
        console.print("[blue]Creating critic...")
        critic = ValueCritic(
            config.critic,
            config.grid,
            device
        )
        
        # Create HDC memory
        console.print("[blue]Creating HDC memory...")
        latent_dim = grid_channels * grid_h * grid_w
        memory = HDCMemory(
            latent_dim=latent_dim,
            hv_dim=config.hdc.hv_dim,
            num_actions=n_buttons if multi_binary else 3,
            device=device,
            seed=seed,
            multi_binary=multi_binary,
            n_buttons=n_buttons
        )
        
        # Create planner
        console.print("[blue]Creating MPC planner...")
        planner = MPCPlanner(
            world_model=world_model,
            critic=critic,
            memory=memory,
            config=config.planner,
            action_space_size=n_buttons if multi_binary else 3,
            device=device,
            seed=seed,
            multi_binary=multi_binary,
            n_buttons=n_buttons
        )
        
        # Create configurator
        console.print("[blue]Creating configurator...")
        configurator = create_configurator(
            config.configurator,
            "adaptive",
            initial_horizon=horizon,
            initial_candidates=config.planner.num_candidates
        )
        
        # Create monitoring heads
        monitors = None
        if enable_monitors:
            console.print("[blue]Creating monitoring heads...")
            monitors = create_monitors(grid_channels, device)

        # Create agent
        console.print("[blue]Creating agent...")
        agent = Agent(
            encoder=encoder_model,
            world_model=world_model,
            intrinsic_cost=intrinsic_cost,
            critic=critic,
            memory=memory,
            planner=planner,
            configurator=configurator,
            config=config
        )
        
        # Store additional components for training
        agent.monitors = monitors
        agent.multi_binary = multi_binary
        agent.monitor_weight = monitor_weight
        
        # Create pixel replay buffer
        console.print("[blue]Creating pixel replay buffer...")
        replay_buffer = PixelReplayBuffer(
            capacity=buffer_size,
            H=img_size,
            W=img_size,
            K=stack,
            batch_size=batch_size,
            seed=seed,
            multi_binary=multi_binary,
            n_buttons=n_buttons
        )
        
        # Resume from checkpoint if specified
        if resume:
            console.print(f"[blue]Resuming from checkpoint: {resume}")
            # TODO: Implement checkpoint loading
            logger.warning("Checkpoint loading not yet implemented")
        
        # Training loop
        console.print("[green]Starting training...")
        
        step_count = 0
        episode_count = 0
        episode_reward = 0.0
        episode_ic = 0.0
        episode_steps = 0
        
        # Reset environment and adapter
        frame, info = env.reset(seed=seed)
        obs_tensor = adapter.reset(frame)
        agent.reset_episode()
        
        warmup_complete = False
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            
            task = progress.add_task("Training...", total=steps)
            
            while step_count < steps:
                # Select action
                if not warmup_complete and step_count < warmup_steps:
                    # Random warmup
                    action = env.action_space.sample()
                else:
                    warmup_complete = True
                    # Use agent policy
                    action = agent.plan_action(obs_tensor)
                
                # Step environment
                next_frame, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                # Process next frame
                next_obs_tensor = adapter.append(next_frame)
                
                # Compute intrinsic cost from info
                frame_delta = adapter.get_frame_delta()
                enemy_logit = None
                if enable_monitors and monitors is not None:
                    with torch.no_grad():
                        monitor_outputs = monitors(agent.encoder.encode(obs_tensor))
                        enemy_logit = monitor_outputs["enemy_logit"]
                ic = doom_ic(info, frame_delta, enemy_logit)
                
                # Store experience in pixel buffer
                obs_uint8 = (obs_tensor.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                next_obs_uint8 = (next_obs_tensor.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                
                # Handle action storage based on mode
                if multi_binary:
                    # For multi-binary, action is already a numpy array
                    action_to_store = action if isinstance(action, np.ndarray) else np.array(action)
                else:
                    # For discrete, convert to int
                    action_to_store = int(action)
                
                replay_buffer.add(
                    observation=obs_uint8,
                    action=action_to_store,
                    intrinsic_cost=ic,
                    next_observation=next_obs_uint8,
                    done=done
                )
                
                # Update episode stats
                episode_reward += reward
                episode_ic += ic
                episode_steps += 1
                step_count += 1
                
                # Train periodically
                if (warmup_complete and 
                    len(replay_buffer) >= batch_size and 
                    step_count % train_interval == 0):
                    
                    for _ in range(train_steps):
                        batch = replay_buffer.sample(batch_size)
                        # Move batch to device
                        for key in batch:
                            if isinstance(batch[key], torch.Tensor):
                                batch[key] = batch[key].to(device)
                        
                        # Train agent
                        train_metrics = agent.train_step(batch)
                
                # Log progress
                if step_count % log_interval == 0:
                    buffer_stats = replay_buffer.get_stats()
                    console.print(
                        f"[green]Step {step_count}: "
                        f"Buffer: {len(replay_buffer)}/{buffer_size}, "
                        f"Episodes: {episode_count}, "
                        f"Avg IC: {episode_ic/max(1, episode_steps):.3f}"
                    )
                
                # Save checkpoint
                if step_count % checkpoint_interval == 0:
                    checkpoint_path = output_path / f"checkpoint_{step_count}.pt"
                    console.print(f"[blue]Saving checkpoint: {checkpoint_path}")
                    # TODO: Implement checkpoint saving
                
                # Handle episode end
                if done or episode_steps >= 2100:  # VizDoom timeout
                    if warmup_complete:
                        agent.on_episode_end()
                    
                    console.print(
                        f"[cyan]Episode {episode_count}: "
                        f"Steps: {episode_steps}, "
                        f"Reward: {episode_reward:.2f}, "
                        f"Avg IC: {episode_ic/max(1, episode_steps):.3f}"
                    )
                    
                    # Reset for next episode
                    frame, info = env.reset()
                    obs_tensor = adapter.reset(frame)
                    if warmup_complete:
                        agent.reset_episode()
                    
                    episode_count += 1
                    episode_reward = 0.0
                    episode_ic = 0.0
                    episode_steps = 0
                else:
                    obs_tensor = next_obs_tensor
                
                progress.update(task, advance=1)
        
        console.print("[green]Training completed successfully!")
        
        # Save final model
        final_checkpoint = output_path / "final_model.pt"
        console.print(f"[blue]Saving final model: {final_checkpoint}")
        # TODO: Implement final model saving
        
    except KeyboardInterrupt:
        console.print("[yellow]Training interrupted by user")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        console.print(f"[red]Error: {e}")
        sys.exit(1)
    
    finally:
        # Clean up
        if 'env' in locals():
            env.close()


if __name__ == "__main__":
    app()
