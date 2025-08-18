"""Training script for superintelligence agent with advanced self-learning capabilities."""

import logging
import time
import gc
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import typer

# Try to import psutil for memory monitoring
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    console = Console()
    console.print("[yellow]Warning: psutil not available. Memory monitoring will be limited.")

from wavejepa.config.schemas import WaveJEPAConfig
from wavejepa.config.loader import load_config
from wavejepa.application.superintelligence_agent import SuperintelligenceAgent
from wavejepa.application.replay_pixel import PixelReplayBuffer
from wavejepa.infrastructure.envs.vizdoom import VizDoomEnv
from wavejepa.infrastructure.io.io_utils import save_checkpoint, load_checkpoint
from wavejepa.infrastructure.worldmodel.meta_neural_ca import MetaNeuralCA
from wavejepa.infrastructure.perception.contrastive_encoder import ContrastiveEncoder
from wavejepa.infrastructure.critic.critic import ValueCritic
from wavejepa.infrastructure.hdc.hdc import HDCMemory
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.infrastructure.configurator.adaptive import AdaptiveConfigurator
from wavejepa.infrastructure.llm.factory import ProviderFactory
from wavejepa.infrastructure.llm.controller import LLMControllerImpl
from wavejepa.domain.intrinsic_cost import DoomIntrinsicCost


logger = logging.getLogger(__name__)
console = Console()


def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics."""
    # RAM usage
    ram_percent = 0.0
    ram_gb = 0.0
    if PSUTIL_AVAILABLE:
        ram = psutil.virtual_memory()
        ram_percent = ram.percent
        ram_gb = ram.used / (1024**3)
    
    # GPU usage if available
    gpu_allocated_gb = 0.0
    gpu_reserved_gb = 0.0
    if torch.cuda.is_available():
        gpu_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
        gpu_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
    
    return {
        "ram_percent": ram_percent,
        "ram_gb": ram_gb,
        "gpu_allocated_gb": gpu_allocated_gb,
        "gpu_reserved_gb": gpu_reserved_gb
    }


def clear_memory():
    """Clear memory caches to free up space."""
    # Clear Python garbage collector
    gc.collect()
    
    # Clear PyTorch cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    console.print("[yellow]Memory cache cleared")


def optimize_batch_size(base_batch_size: int, device: str, img_size: int, stack: int) -> int:
    """Optimize batch size based on available memory."""
    if device == "cpu":
        return base_batch_size
    
    # Get current memory usage
    memory_usage = get_memory_usage()
    
    # Estimate memory per sample (rough approximation)
    # Image: img_size * img_size * stack * 4 bytes (float32)
    # Plus overhead for model parameters, gradients, etc.
    bytes_per_sample = img_size * img_size * stack * 4 * 10  # 10x overhead
    
    # Available GPU memory (leave 2GB for system)
    available_gb = 8.0 - memory_usage["gpu_allocated_gb"] - 2.0
    available_bytes = available_gb * (1024**3)
    
    # Calculate optimal batch size
    optimal_batch_size = int(available_bytes / bytes_per_sample)
    
    # Ensure reasonable bounds
    optimal_batch_size = max(1, min(optimal_batch_size, base_batch_size))
    
    console.print(f"[blue]Optimized batch size: {optimal_batch_size} (from {base_batch_size})")
    return optimal_batch_size


def create_superintelligence_components(config: WaveJEPAConfig):
    """Create all components for superintelligence agent."""
    
    # Create contrastive encoder
    if config.perception.encoder_type == "contrastive":
        encoder = ContrastiveEncoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=config.training.device,
            temperature=config.contrastive.temperature if hasattr(config, 'contrastive') else 0.1,
        )
    else:
        # Fallback to standard encoder creation
        from wavejepa.application.training import create_encoder
        encoder = create_encoder(config, config.training.device)
    
    # Create meta-learning world model
    if hasattr(config.world_model, 'type') and config.world_model.type == "meta_neural_ca":
        world_model = MetaNeuralCA(
            world_model_config=config.world_model,
            grid_config=config.grid,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
            meta_context_dim=config.world_model.meta_context_dim if hasattr(config.world_model, 'meta_context_dim') else 256,
        )
    else:
        # Fallback to standard world model
        from wavejepa.infrastructure.worldmodel.neural_ca import NeuralCA
        world_model = NeuralCA(
            config.world_model,
            config.grid,
            config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons
        )
    
    # Create intrinsic cost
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
    
    # Create critic
    critic = ValueCritic(
        config.critic,
        config.grid,
        config.training.device
    )
    
    # Create HDC memory
    latent_dim = config.grid.channels * config.grid.height * config.grid.width
    memory = HDCMemory(
        latent_dim=latent_dim,
        hv_dim=config.hdc.hv_dim,
        num_actions=config.world_model.n_buttons,
        device=config.training.device,
        multi_binary=config.world_model.multi_binary_actions,
        n_buttons=config.world_model.n_buttons,
    )
    
    # Create planner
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
    
    # Create configurator
    configurator = AdaptiveConfigurator(
        initial_config=config.model_dump()
    )
    
    # Create LLM controller if enabled
    llm_controller = None
    if config.llm.enabled:
        try:
            provider = ProviderFactory.create(
                config.llm.provider,
                temperature=config.llm.temperature,
                model=config.llm.model if hasattr(config.llm, 'model') else "gpt-4o-mini",
                max_retries=config.llm.max_retries if hasattr(config.llm, 'max_retries') else 3,
            )
            
            llm_controller = LLMControllerImpl(
                provider=provider,
                pref_max=config.llm.pref_max,
                temperature=config.llm.temperature
            )
            
            console.print(f"[green]LLM controller created with provider: {config.llm.provider}")
        except Exception as e:
            console.print(f"[yellow]Failed to create LLM controller: {e}")
            console.print("[yellow]Continuing without LLM guidance")
    
    return encoder, world_model, intrinsic_cost, critic, memory, planner, configurator, llm_controller


def train_superintelligence(
    config_file: str = typer.Option("examples/config_superintelligence.yaml", "--config", help="Path to YAML config file"),
    output_dir: str = typer.Option("outputs/superintelligence", "--output-dir", help="Output directory"),
    resume_from: Optional[str] = typer.Option(None, "--resume", help="Resume from checkpoint"),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
    enable_memory_optimization: bool = typer.Option(True, "--enable-memory-optimization", help="Enable memory optimization"),
    memory_monitor_interval: int = typer.Option(1000, "--memory-monitor-interval", help="Steps between memory monitoring"),
    gradient_accumulation_steps: int = typer.Option(1, "--gradient-accumulation-steps", help="Gradient accumulation steps"),
) -> None:
    """Train superintelligence agent with advanced capabilities."""
    
    # Setup logging
    logging.basicConfig(level=getattr(logging, log_level.upper()))
    
    # Load configuration
    config = load_config(config_file)
    console.print(f"[blue]Loaded configuration from {config_file}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = config.training.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    console.print(f"[blue]Training on device: {device}")
    
    # Memory optimization setup
    if enable_memory_optimization:
        initial_memory = get_memory_usage()
        console.print(f"[blue]Initial memory usage: {initial_memory}")
        
        # Optimize batch size if needed
        if hasattr(config, 'training') and hasattr(config.training, 'batch_size'):
            optimized_batch_size = optimize_batch_size(
                config.training.batch_size, 
                device, 
                config.perception.input_height, 
                config.perception.input_channels
            )
            config.training.batch_size = optimized_batch_size
    
    console.print(f"[blue]Memory optimization: {enable_memory_optimization}")
    console.print(f"[blue]Gradient accumulation steps: {gradient_accumulation_steps}")
    console.print(f"[blue]Memory monitor interval: {memory_monitor_interval}")
    
    # Create environment
    env = VizDoomEnv(
        scenario=config.vizdoom.scenario,
        resolution=config.vizdoom.resolution,
        frame_skip=config.vizdoom.frame_skip,
        grayscale=config.vizdoom.grayscale,
        multi_binary=config.world_model.multi_binary_actions,
        seed=config.training.seed,
        render=True,  # Enable rendering to see the game screen
    )
    
    # Create frame stacker for handling stacked observations
    class FrameStacker:
        def __init__(self, stack_size: int, frame_shape: tuple):
            self.stack_size = stack_size
            self.frame_shape = frame_shape
            self.frames = [np.zeros(frame_shape, dtype=np.uint8) for _ in range(stack_size)]
        
        def reset(self, frame: np.ndarray) -> np.ndarray:
            """Reset with initial frame."""
            for i in range(self.stack_size):
                self.frames[i] = frame.copy()
            return self.get_stacked_frames()
        
        def update(self, frame: np.ndarray) -> np.ndarray:
            """Update with new frame."""
            # Shift frames and add new one
            self.frames = self.frames[1:] + [frame.copy()]
            return self.get_stacked_frames()
        
        def get_stacked_frames(self) -> np.ndarray:
            """Get stacked frames as (stack_size, height, width)."""
            return np.stack(self.frames, axis=0)
    
    # Initialize frame stacker
    frame_stacker = FrameStacker(
        stack_size=config.perception.input_channels,
        frame_shape=(config.perception.input_height, config.perception.input_width)
    )
    
    # Create replay buffer
    replay_buffer = PixelReplayBuffer(
        capacity=config.training.replay_buffer_size,
        H=config.perception.input_height,
        W=config.perception.input_width,
        K=config.perception.input_channels,
        batch_size=config.training.batch_size,
        multi_binary=config.world_model.multi_binary_actions,
        n_buttons=config.world_model.n_buttons,
    )
    
    # Create superintelligence components
    console.print("[blue]Creating superintelligence components...")
    encoder, world_model, intrinsic_cost, critic, memory, planner, configurator, llm_controller = create_superintelligence_components(config)
    
    # Create superintelligence agent
    console.print("[blue]Creating superintelligence agent...")
    agent = SuperintelligenceAgent(
        encoder=encoder,
        world_model=world_model,
        intrinsic_cost=intrinsic_cost,
        critic=critic,
        memory=memory,
        planner=planner,
        configurator=configurator,
        config=config,
        llm_controller=llm_controller,
    )
    
    # Load checkpoint if resuming
    if resume_from:
        checkpoint = load_checkpoint(resume_from)
        agent.load_state(checkpoint["agent_state"])
        replay_buffer.load_state(checkpoint["replay_state"])
        start_step = checkpoint["step"]
        console.print(f"[green]Resumed from step {start_step}")
    else:
        start_step = 0
    
    # Training parameters
    total_steps = config.training.total_steps if hasattr(config.training, 'total_steps') else 500000
    warmup_steps = config.training.warmup_steps if hasattr(config.training, 'warmup_steps') else 10000
    train_interval = config.training.train_interval if hasattr(config.training, 'train_interval') else 5
    train_steps = config.training.train_steps if hasattr(config.training, 'train_steps') else 10
    log_interval = config.training.log_interval if hasattr(config.training, 'log_interval') else 1000
    checkpoint_interval = config.training.checkpoint_interval if hasattr(config.training, 'checkpoint_interval') else 10000
    render_interval = 1  # Render every frame to see the game
    
    # Training loop
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        
        task = progress.add_task("Training superintelligence...", total=total_steps)
        
        for step in range(start_step, total_steps):
            # Memory monitoring
            if enable_memory_optimization and step % memory_monitor_interval == 0:
                memory_usage = get_memory_usage()
                console.print(f"[blue]Memory usage at step {step}: {memory_usage}")
                
                # Clear memory if usage is high
                if memory_usage['ram_percent'] > 80 or memory_usage['gpu_allocated_gb'] > 8:
                    console.print("[yellow]High memory usage detected, clearing cache...")
                    clear_memory()
            
            # Environment step
            if step == 0:
                single_frame, _ = env.reset()
                obs = frame_stacker.reset(single_frame)
                agent.reset_episode()
            
            # Select action
            action = agent.act(obs)
            
            # Environment step
            single_next_frame, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Stack frames for next observation
            next_obs = frame_stacker.update(single_next_frame)
            
            # Add small delay to make rendering visible
            if step % render_interval == 0:
                time.sleep(0.01)  # 10ms delay to make rendering visible
            
            # Store transition
            replay_buffer.add(obs, action, reward, next_obs, done)
            
            # Update observation
            obs = next_obs
            
            # End episode
            if done:
                episode_stats = agent.end_episode(obs, reward)
                single_frame, _ = env.reset()
                obs = frame_stacker.reset(single_frame)
                agent.reset_episode()
                
                # Log episode stats
                if agent.episode_count % 5 == 0:
                    console.print(
                        f"[green]Episode {agent.episode_count}: "
                        f"steps={episode_stats['steps']}, "
                        f"total_ic={episode_stats['total_intrinsic_cost']:.3f}, "
                        f"total_reward={episode_stats['total_reward']:.3f}, "
                        f"skills={episode_stats['num_skills']}"
                    )
            
            # Training
            if step >= warmup_steps and step % train_interval == 0:
                # Gradient accumulation for memory efficiency
                accumulated_losses = {
                    "world_model_loss": 0.0,
                    "critic_loss": 0.0,
                    "contrastive_loss": 0.0,
                    "meta_loss": 0.0,
                    "skill_loss": 0.0,
                    "adversarial_loss": 0.0,
                    "total_loss": 0.0
                }
                
                for train_step in range(train_steps):
                    batch = replay_buffer.sample(config.training.batch_size)
                    
                    # Move batch to device
                    for key in batch:
                        if isinstance(batch[key], torch.Tensor):
                            batch[key] = batch[key].to(config.training.device)
                    
                    # Train agent with gradient accumulation
                    if enable_memory_optimization and gradient_accumulation_steps > 1:
                        # Scale loss for gradient accumulation
                        metrics = agent.train_step_superintelligence(batch, scale_loss=1.0/gradient_accumulation_steps)
                        
                        # Accumulate losses
                        for key in accumulated_losses:
                            if key in metrics:
                                accumulated_losses[key] += metrics[key] / gradient_accumulation_steps
                        
                        # Only step optimizers every gradient_accumulation_steps
                        if (train_step + 1) % gradient_accumulation_steps == 0:
                            agent.step_optimizers()
                    else:
                        metrics = agent.train_step_superintelligence(batch)
                        
                        # Accumulate losses
                        for key in accumulated_losses:
                            if key in metrics:
                                accumulated_losses[key] += metrics[key]
                
                # Log training metrics
                if step % log_interval == 0:
                    console.print(
                        f"[blue]Step {step}: "
                        f"wm_loss={accumulated_losses['world_model_loss']:.4f}, "
                        f"critic_loss={accumulated_losses['critic_loss']:.4f}, "
                        f"meta_loss={accumulated_losses['meta_loss']:.4f}, "
                        f"skill_loss={accumulated_losses['skill_loss']:.4f}, "
                        f"skills={metrics['num_skills']}"
                    )
            
            # Checkpoint
            if step % checkpoint_interval == 0 and step > 0:
                checkpoint = {
                    "step": step,
                    "agent_state": agent.get_superintelligence_diagnostics(),
                    "replay_state": replay_buffer.get_state(),
                    "config": config.model_dump(),
                }
                save_checkpoint(checkpoint, output_path / f"superintelligence_checkpoint_{step}.pt")
                console.print(f"[yellow]Checkpoint saved at step {step}")
            
            progress.update(task, completed=step + 1)
    
    console.print("[green]Superintelligence training completed!")
    
    # Final memory cleanup
    if enable_memory_optimization:
        console.print("[blue]Performing final memory cleanup...")
        clear_memory()
        final_memory = get_memory_usage()
        console.print(f"[blue]Final memory usage: {final_memory}")
    
    # Final evaluation
    console.print("[blue]Running final evaluation...")
    final_stats = agent.get_superintelligence_diagnostics()
    console.print(f"[green]Final statistics: {final_stats}")


if __name__ == "__main__":
    typer.run(train_superintelligence)
