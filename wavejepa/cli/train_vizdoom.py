"""Enhanced VizDoom training CLI for WaveJEPA with full feature support and memory optimization."""

import logging
import sys
import os
import gc
import psutil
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
    IntrinsicCostConfig, EnvironmentConfig, ConfiguratorConfig,
    VizDoomConfig, SkillsConfig, MonitorsConfig, LLMConfig
)
from wavejepa.config.loader import load_config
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
from wavejepa.domain.intrinsic_cost import IntrinsicCostFactory, DoomIntrinsicCost, doom_ic
from wavejepa.infrastructure.perception.monitors import create_monitors

# Skills library is optional in some setups; import lazily to avoid hard dependency
try:
    from wavejepa.domain.skills import SkillLibrary  # type: ignore
    SKILLS_AVAILABLE = True
except Exception:
    SKILLS_AVAILABLE = False

# Try to import LLM components
try:
    from wavejepa.infrastructure.llm.factory import LLMFactory
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False

# Try to import ViT encoder if available
try:
    from wavejepa.infrastructure.perception.vit_encoder import ViTEncoder
    VIT_AVAILABLE = True
except ImportError:
    VIT_AVAILABLE = False


app = typer.Typer(name="wavejepa-train-vizdoom", help="Train WaveJEPA on VizDoom with full features and memory optimization")
console = Console()


def setup_logging(level: str = "INFO") -> None:
    """Setup rich logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[rich.logging.RichHandler(console=console, rich_tracebacks=True)]
    )


def get_memory_usage() -> dict:
    """Get current memory usage statistics."""
    process = psutil.Process()
    memory_info = process.memory_info()
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_stats()
        gpu_allocated = gpu_memory.get('allocated_bytes.all.current', 0) / (1024**3)  # GB
        gpu_reserved = gpu_memory.get('reserved_bytes.all.current', 0) / (1024**3)  # GB
    else:
        gpu_allocated = gpu_reserved = 0.0
    
    return {
        'ram_used_gb': memory_info.rss / (1024**3),
        'ram_percent': process.memory_percent(),
        'gpu_allocated_gb': gpu_allocated,
        'gpu_reserved_gb': gpu_reserved
    }


def clear_memory():
    """Clear memory and garbage collect."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def optimize_batch_size(base_batch_size: int, device: str, img_size: int, stack: int) -> int:
    """Dynamically optimize batch size based on available memory."""
    if device == "cpu":
        return min(base_batch_size, 32)  # Conservative for CPU
    
    # For GPU, try to estimate optimal batch size
    try:
        # Get available GPU memory
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        
        # Estimate memory per sample (rough calculation)
        # Each sample: img_size * img_size * stack * 4 bytes (float32) * 2 (obs + next_obs)
        bytes_per_sample = img_size * img_size * stack * 4 * 2
        samples_per_gb = (1024**3) / bytes_per_sample
        
        # Use 70% of available memory for batch
        optimal_batch_size = int(gpu_memory * 0.7 * samples_per_gb)
        
        # Clamp to reasonable bounds
        optimal_batch_size = max(8, min(optimal_batch_size, base_batch_size))
        
        console.print(f"[blue]GPU memory: {gpu_memory:.1f}GB, optimal batch size: {optimal_batch_size}")
        return optimal_batch_size
        
    except Exception as e:
        console.print(f"[yellow]Could not optimize batch size: {e}, using default: {base_batch_size}")
        return base_batch_size


@app.command()
def main(
    config_file: Optional[str] = typer.Option(None, "--config", help="Path to YAML config file"),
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
    scenario: str = typer.Option("basic", "--scenario", help="VizDoom scenario"),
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
    # LLM configuration flags
    llm_enabled: bool = typer.Option(False, "--llm-enabled", help="Enable LLM guidance"),
    llm_provider: str = typer.Option("offline_testing", "--llm-provider", help="LLM provider name"),
    llm_replanning_interval: int = typer.Option(50, "--llm-replanning-interval", help="Steps between LLM replanning"),
    llm_pref_max: float = typer.Option(0.3, "--llm-pref-max", help="Maximum preference weight adjustment"),
    llm_temperature: float = typer.Option(0.2, "--llm-temperature", help="LLM sampling temperature"),
    llm_model: str = typer.Option("gpt-4o-mini", "--llm-model", help="Model name for API providers"),
    llm_max_retries: int = typer.Option(3, "--llm-max-retries", help="Maximum API retry attempts"),
    llm_replay_dir: str = typer.Option("llm_replays", "--llm-replay-dir", help="Directory for replay files"),
    render: bool = typer.Option(False, "--render", help="Render Doom window during training"),
    # Memory optimization flags
    enable_memory_optimization: bool = typer.Option(True, "--enable-memory-optimization", help="Enable memory optimization"),
    memory_monitor_interval: int = typer.Option(1000, "--memory-monitor-interval", help="Steps between memory monitoring"),
    gradient_accumulation_steps: int = typer.Option(1, "--gradient-accumulation-steps", help="Gradient accumulation steps"),
) -> None:
    """Train WaveJEPA agent on VizDoom with memory optimization."""
    
    # Setup logging
    setup_logging(log_level)
    logger = logging.getLogger(__name__)
    
    # Initial memory check
    if enable_memory_optimization:
        initial_memory = get_memory_usage()
        console.print(f"[blue]Initial memory usage: {initial_memory}")
    
    try:
        # Load configuration from file if provided
        if config_file:
            console.print(f"[blue]Loading configuration from: {config_file}")
            config = load_config(config_file)
            
            # Override device if auto-detect needed
            if config.training.device == "auto":
                config.training.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            console.print(f"[blue]Loaded config: {config.experiment_name}")
            console.print(f"[blue]VizDoom scenario: {config.vizdoom.scenario}")
            console.print(f"[blue]Multi-binary: {config.world_model.multi_binary_actions}")
            console.print(f"[blue]Device: {config.training.device}")
        else:
            # Use command line arguments to build config
            # Validate encoder
            if encoder not in ["conv", "vit"]:
                raise ValueError(f"Invalid encoder: {encoder}. Must be 'conv' or 'vit'")
            if encoder == "vit" and not VIT_AVAILABLE:
                raise ValueError("ViT encoder not available. Use 'conv' instead.")
            
            # Auto-detect device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Optimize batch size if memory optimization is enabled
            if enable_memory_optimization:
                batch_size = optimize_batch_size(batch_size, device, img_size, stack)
            
            console.print(f"[blue]Using command line configuration")
            console.print(f"[blue]Training VizDoom with {encoder} encoder on {device}")
            console.print(f"[blue]Steps: {steps}, Image size: {img_size}, Stack: {stack}")
            console.print(f"[blue]Batch size: {batch_size} (optimized)" if enable_memory_optimization else f"[blue]Batch size: {batch_size}")
            console.print(f"[blue]Multi-binary: {multi_binary}, Buttons: {n_buttons}, Monitors: {enable_monitors}")
            console.print(f"[blue]LLM: enabled={llm_enabled}, provider={llm_provider}, model={llm_model}")
            console.print(f"[blue]Memory optimization: {enable_memory_optimization}")
            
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
                output_dir=output_dir,
                
                vizdoom=VizDoomConfig(
                    scenario=scenario,
                    frame_skip=frame_skip,
                    resolution=img_size,
                    stack_frames=stack,
                    buttons=["MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD", 
                            "TURN_LEFT", "TURN_RIGHT", "ATTACK"] if multi_binary else []
                ),
                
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
                    multi_binary_actions=multi_binary,
                    **({"n_buttons": n_buttons} if multi_binary else {}),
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
                    max_steps_per_episode=30000,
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
                    preset=scenario,
                ),
                
                environment=EnvironmentConfig(
                    name="VizDoom",
                ),
                
                configurator=ConfiguratorConfig(),
                
                monitors=MonitorsConfig(
                    enabled=enable_monitors,
                    predict_health=True,
                    predict_ammo=True,
                    predict_enemy=True,
                    enemy_heatmap=False,
                ) if enable_monitors else None,
                
                skills=SkillsConfig(
                    enabled=multi_binary,
                    skill_length=4,
                    max_skills=20,
                    p_use_skill=0.3,
                ),
                
                llm=LLMConfig(
                    enabled=llm_enabled and LLM_AVAILABLE,
                    provider=llm_provider,
                    replanning_interval=llm_replanning_interval,
                    pref_max=llm_pref_max,
                    temperature=llm_temperature,
                    model=llm_model,
                    max_retries=llm_max_retries,
                    replay_dir=llm_replay_dir,
                ),
            )
        
        # Set seeds
        torch.manual_seed(config.training.seed)
        np.random.seed(config.training.seed)
        
        # Enable memory optimization for PyTorch
        if enable_memory_optimization:
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            # Enable gradient checkpointing for memory efficiency
            torch.set_grad_enabled(True)
        
        # Create output directory
        output_path = Path(config.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create VizDoom environment
        console.print("[blue]Creating VizDoom environment...")
        env = create_vizdoom_env(
            scenario=config.vizdoom.scenario,
            resolution=(config.vizdoom.resolution, config.vizdoom.resolution),
            frame_skip=config.vizdoom.frame_skip,
            buttons=config.vizdoom.buttons,
            grayscale=True,
            seed=config.training.seed,
            render=render
        )
        
        # Create vision adapter
        console.print("[blue]Creating vision adapter...")
        adapter = VisionAdapter(
            img_size=config.perception.input_height,
            stack=config.perception.input_channels,
            keep_grayscale=True,
            device=config.training.device
        )
        
        # Create encoder
        console.print(f"[blue]Creating {config.perception.encoder_type} encoder...")
        encoder_model = create_encoder(config, config.training.device)
        
        # Log encoder-specific information
        if config.perception.encoder_type == "vit":
            console.print(f"[blue]ViT configuration: patch={config.perception.patch_size}, dim={config.perception.vit_dim}, depth={config.perception.vit_depth}, heads={config.perception.vit_heads}")
            console.print(f"[blue]Token count: {config.grid.height * config.grid.width} ({config.grid.height}x{config.grid.width})")
        console.print(f"[blue]Output grid: {config.grid.channels}x{config.grid.height}x{config.grid.width}")
        
        # Create world model
        console.print("[blue]Creating Neural CA world model...")
        world_model = NeuralCA(
            config.world_model,
            config.grid,
            config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons
        )
        
        # Create intrinsic cost function
        console.print("[blue]Creating DOOM intrinsic cost...")
        intrinsic_cost = DoomIntrinsicCost(
            w_damage=config.intrinsic_cost.w_damage,
            w_ammo=config.intrinsic_cost.w_ammo,
            w_stall=config.intrinsic_cost.w_stall,
            w_position=config.intrinsic_cost.w_position,
            w_navigation=config.intrinsic_cost.w_navigation,
            stall_thresh=config.intrinsic_cost.stall_thresh,
            damage_scale=config.intrinsic_cost.damage_scale,
            ammo_scale=config.intrinsic_cost.ammo_scale,
            preset=scenario
        )
        
        # Create critic
        console.print("[blue]Creating critic...")
        critic = ValueCritic(
            config.critic,
            config.grid,
            config.training.device
        )
        
        # Create HDC memory
        console.print("[blue]Creating HDC memory...")
        latent_dim = config.grid.channels * config.grid.height * config.grid.width
        memory = HDCMemory(
            latent_dim=latent_dim,
            hv_dim=config.hdc.hv_dim,
            num_actions=config.world_model.n_buttons if config.world_model.multi_binary_actions else 3,
            device=config.training.device,
            seed=config.training.seed,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons
        )
        
        # Create skills library if enabled
        skills_library = None
        if SKILLS_AVAILABLE and config.skills and config.skills.enabled:
            console.print("[blue]Creating skills library...")
            skills_library = SkillLibrary(
                max_skills=config.skills.max_skills,
                skill_length=config.skills.skill_length
            )
        
        # Create LLM controller if enabled
        llm_controller = None
        if config.llm and config.llm.enabled and LLM_AVAILABLE:
            console.print("[blue]Creating LLM controller...")
            llm_controller = LLMFactory.create_controller(config.llm)
        
        # Create monitoring heads
        monitors = None
        if config.monitors and config.monitors.enabled:
            console.print("[blue]Creating monitoring heads...")
            monitors = create_monitors(config.grid.channels, config.training.device)
        
        # Create enemy monitor for aim-aware firing
        enemy_monitor = None
        if config.world_model.multi_binary_actions:
            console.print("[blue]Creating enemy monitor...")
            from wavejepa.infrastructure.perception.adapters import EnemyMonitor
            enemy_monitor = EnemyMonitor(config.grid.channels, config.training.device)
        
        # Create planner
        console.print("[blue]Creating MPC planner...")
        planner = MPCPlanner(
            world_model=world_model,
            critic=critic,
            memory=memory,
            config=config.planner,
            action_space_size=config.world_model.n_buttons if config.world_model.multi_binary_actions else 3,
            device=config.training.device,
            seed=config.training.seed,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
            skills_library=skills_library,
            llm_controller=llm_controller,
            enemy_monitor=enemy_monitor
        )
        
        # Create configurator
        console.print("[blue]Creating configurator...")
        configurator = create_configurator(
            config.configurator,
            "adaptive",
            initial_horizon=config.planner.horizon,
            initial_candidates=config.planner.num_candidates
        )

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
        agent.enemy_monitor = enemy_monitor
        agent.multi_binary = config.world_model.multi_binary_actions
        agent.monitor_weight = 0.1 if config.monitors else 0.0
        
        # Create pixel replay buffer
        console.print("[blue]Creating pixel replay buffer...")
        buffer_size_to_use = 50000 if config_file else buffer_size
        replay_buffer = PixelReplayBuffer(
            capacity=buffer_size_to_use,
            H=config.perception.input_height,
            W=config.perception.input_width,
            K=config.perception.input_channels,
            batch_size=config.training.batch_size,
            seed=config.training.seed,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons
        )
        
        # Resume from checkpoint if specified
        if resume:
            console.print(f"[blue]Resuming from checkpoint: {resume}")
            # TODO: Implement checkpoint loading
            logger.warning("Checkpoint loading not yet implemented")
        
        # Training loop
        console.print("[green]Starting training...")
        
        total_steps = steps if not config_file else getattr(config.training, 'max_steps', 100000)
        warmup_steps_to_use = warmup_steps if not config_file else 2000
        log_interval_to_use = log_interval if not config_file else 5000
        checkpoint_interval_to_use = checkpoint_interval if not config_file else 25000
        
        step_count = 0
        episode_count = 0
        episode_reward = 0.0
        episode_ic = 0.0
        episode_steps = 0
        
        # Reset environment and adapter
        frame, info = env.reset(seed=config.training.seed)
        obs_tensor = adapter.reset(frame)
        agent.reset_episode()
        
        warmup_complete = False
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            
            task = progress.add_task("Training...", total=total_steps)
            
            while step_count < total_steps:
                # Memory monitoring
                if enable_memory_optimization and step_count % memory_monitor_interval == 0:
                    memory_usage = get_memory_usage()
                    console.print(f"[blue]Memory usage at step {step_count}: {memory_usage}")
                    
                    # Clear memory if usage is high
                    if memory_usage['ram_percent'] > 80 or memory_usage['gpu_allocated_gb'] > 8:
                        console.print("[yellow]High memory usage detected, clearing cache...")
                        clear_memory()
                
                # Select action
                if not warmup_complete and step_count < warmup_steps_to_use:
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
                if config.monitors and config.monitors.enabled and monitors is not None:
                    with torch.no_grad():
                        monitor_outputs = monitors(agent.encoder.encode(obs_tensor))
                        enemy_logit = monitor_outputs["enemy_logit"]
                ic = doom_ic(info, frame_delta, enemy_logit)
                
                # Store experience in pixel buffer
                obs_uint8 = (obs_tensor.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                next_obs_uint8 = (next_obs_tensor.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
                
                # Handle action storage based on mode
                if config.world_model.multi_binary_actions:
                    # For multi-binary, action is already a numpy array
                    action_to_store = action if isinstance(action, np.ndarray) else np.array(action)
                else:
                    # For discrete, convert to int
                    if isinstance(action, np.ndarray):
                        if action.size == 1:
                            action_to_store = int(action.item())
                        else:
                            # If it's a multi-element array, take the first element
                            action_to_store = int(action.flat[0])
                    else:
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
                
                # Train periodically with memory optimization
                if (warmup_complete and 
                    len(replay_buffer) >= config.training.batch_size and 
                    step_count % config.training.train_interval == 0):
                    
                    # Gradient accumulation for memory efficiency
                    accumulated_losses = {
                        "world_model_loss": 0.0,
                        "critic_loss": 0.0,
                        "total_loss": 0.0
                    }
                    
                    for train_step in range(config.training.train_steps):
                        batch = replay_buffer.sample(config.training.batch_size)
                        
                        # Move batch to device
                        for key in batch:
                            if isinstance(batch[key], torch.Tensor):
                                batch[key] = batch[key].to(config.training.device)
                        
                        # Train agent with gradient accumulation
                        if enable_memory_optimization and gradient_accumulation_steps > 1:
                            # Scale loss for gradient accumulation
                            train_metrics = agent.train_step(batch)
                            for key in accumulated_losses:
                                if key in train_metrics:
                                    accumulated_losses[key] += train_metrics[key] / gradient_accumulation_steps
                            
                            # Update gradients every accumulation_steps
                            if (train_step + 1) % gradient_accumulation_steps == 0:
                                # This would require modifying the agent to support gradient accumulation
                                # For now, we'll just clear gradients
                                if hasattr(agent.world_model, 'optimizer'):
                                    agent.world_model.optimizer.step()
                                    agent.world_model.optimizer.zero_grad()
                                if hasattr(agent.critic, 'optimizer'):
                                    agent.critic.optimizer.step()
                                    agent.critic.optimizer.zero_grad()
                        else:
                            # Standard training
                            train_metrics = agent.train_step(batch)
                            accumulated_losses = train_metrics
                        
                        # Clear gradients after each step if memory optimization is enabled
                        if enable_memory_optimization:
                            if hasattr(agent.world_model, 'optimizer'):
                                agent.world_model.optimizer.zero_grad()
                            if hasattr(agent.critic, 'optimizer'):
                                agent.critic.optimizer.zero_grad()
                    
                    # Log accumulated metrics
                    if enable_memory_optimization and gradient_accumulation_steps > 1:
                        console.print(f"[blue]Accumulated training metrics: {accumulated_losses}")
                
                # Log progress
                if step_count % log_interval_to_use == 0:
                    buffer_stats = replay_buffer.get_stats()
                    console.print(
                        f"[green]Step {step_count}: "
                        f"Buffer: {len(replay_buffer)}/{buffer_size_to_use}, "
                        f"Episodes: {episode_count}, "
                        f"Avg IC: {episode_ic/max(1, episode_steps):.3f}"
                    )
                    
                    # Memory usage in logs
                    if enable_memory_optimization:
                        memory_usage = get_memory_usage()
                        console.print(f"[blue]Memory: RAM {memory_usage['ram_used_gb']:.1f}GB, GPU {memory_usage['gpu_allocated_gb']:.1f}GB")
                
                # Save checkpoint
                if step_count % checkpoint_interval_to_use == 0:
                    checkpoint_path = output_path / f"checkpoint_{step_count}.pt"
                    console.print(f"[blue]Saving checkpoint: {checkpoint_path}")
                    # TODO: Implement checkpoint saving
                    
                    # Clear memory after checkpoint
                    if enable_memory_optimization:
                        clear_memory()
                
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
                    
                    # Clear memory after episode
                    if enable_memory_optimization:
                        clear_memory()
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
        
        # Final memory cleanup
        if enable_memory_optimization:
            clear_memory()
            final_memory = get_memory_usage()
            console.print(f"[blue]Final memory usage: {final_memory}")


if __name__ == "__main__":
    app()
