"""Configuration schemas using Pydantic."""

from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator, ConfigDict
import torch


class GridConfig(BaseModel):
    """Configuration for latent grid dimensions."""
    
    channels: int = Field(default=64, description="Number of latent channels")
    height: int = Field(default=8, description="Grid height")
    width: int = Field(default=8, description="Grid width")
    
    @field_validator("channels", "height", "width")
    @classmethod
    def validate_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Grid dimensions must be positive")
        return v


class PerceptionConfig(BaseModel):
    """Configuration for perception/encoding."""
    
    modality: Literal["vector", "vision", "audio", "signal"] = Field(
        default="vector", description="Input modality type"
    )
    encoder_type: Literal["linear", "conv", "vit", "contrastive"] = Field(
        default="linear", description="Encoder architecture"
    )
    
    # Input dimensions
    input_dim: Optional[int] = Field(
        default=None, description="Input dimension for vector modality"
    )
    input_channels: Optional[int] = Field(
        default=None, description="Input channels for vision/audio"
    )
    input_height: Optional[int] = Field(
        default=None, description="Input height for vision"
    )
    input_width: Optional[int] = Field(
        default=None, description="Input width for vision"
    )
    
    # Encoder-specific configs
    hidden_dims: List[int] = Field(
        default_factory=lambda: [128, 256], description="Hidden layer dimensions"
    )
    activation: str = Field(default="relu", description="Activation function")
    dropout: float = Field(default=0.1, description="Dropout rate")
    
    # Vision-specific (general)
    patch_size: int = Field(default=16, description="Patch size for ViT or conv kernel")
    
    # ViT-specific parameters
    vit_dim: int = Field(default=256, description="ViT embedding dimension")
    vit_depth: int = Field(default=6, description="Number of ViT transformer layers")
    vit_heads: int = Field(default=8, description="Number of ViT attention heads")
    
    # Legacy fields (kept for backwards compatibility)
    num_heads: int = Field(default=8, description="Number of attention heads (legacy)")
    num_layers: int = Field(default=6, description="Number of transformer layers (legacy)")


class WorldModelConfig(BaseModel):
    """Configuration for Neural CA world model."""
    
    # Model type
    type: Literal["neural_ca", "meta_neural_ca"] = Field(
        default="neural_ca", description="World model type"
    )
    
    # CA architecture
    ca_steps: int = Field(default=3, description="Number of CA update steps")
    perception_kernel_size: int = Field(
        default=3, description="Perception kernel size"
    )
    update_hidden_dim: int = Field(
        default=128, description="Hidden dimension for update MLP"
    )
    
    # Action integration
    action_dim: int = Field(default=2, description="Action space dimension")
    action_embedding_dim: int = Field(
        default=32, description="Action embedding dimension"
    )
    
    # Multi-binary actions for ViZDoom
    multi_binary_actions: bool = Field(
        default=False, description="Enable multi-binary action embedding"
    )
    n_buttons: int = Field(default=8, description="Number of buttons for multi-binary")
    
    # Ensemble configuration (M2)
    ensemble: int = Field(default=1, description="Number of CA models in ensemble")
    
    # Training
    ema_tau: float = Field(
        default=0.99, description="EMA update rate for target encoder"
    )
    prediction_steps: List[int] = Field(
        default_factory=lambda: [1, 2, 4], description="JEPA prediction horizons"
    )


class CriticConfig(BaseModel):
    """Configuration for value/cost critic."""
    
    hidden_dims: List[int] = Field(
        default_factory=lambda: [256, 128], description="Hidden layer dimensions"
    )
    activation: str = Field(default="relu", description="Activation function")
    dropout: float = Field(default=0.1, description="Dropout rate")
    
    # Value function
    gamma: float = Field(default=0.99, description="Discount factor")
    td_steps: int = Field(default=1, description="TD(n) steps")
    
    # Loss weights
    value_loss_weight: float = Field(default=1.0, description="Value loss weight")
    ic_loss_weight: float = Field(
        default=1.0, description="Intrinsic cost loss weight"
    )


class HDCConfig(BaseModel):
    """Configuration for HDC episodic memory."""
    
    hv_dim: int = Field(default=10000, description="Hypervector dimension")
    max_episodes: int = Field(
        default=1000, description="Maximum episodes to store"
    )
    retrieval_top_k: int = Field(
        default=5, description="Number of episodes to retrieve"
    )
    
    # Memory management
    cleanup_interval: int = Field(
        default=100, description="Episodes between memory cleanup"
    )
    similarity_threshold: float = Field(
        default=0.1, description="Minimum similarity for retrieval"
    )


class PlannerConfig(BaseModel):
    """Configuration for MPC planner."""
    
    # Planning parameters
    horizon: int = Field(default=10, description="Planning horizon")
    num_candidates: int = Field(
        default=100, description="Number of candidate sequences"
    )
    num_iterations: int = Field(default=1, description="Planning iterations")
    
    # Strategy configuration
    strategy: Literal["random", "cem", "hybrid"] = Field(
        default="random", description="Planning strategy"
    )
    
    # Random shooting
    random_ratio: float = Field(
        default=0.7, description="Ratio of random candidates"
    )
    hdc_ratio: float = Field(
        default=0.3, description="Ratio of HDC-seeded candidates"
    )
    
    # CEM parameters
    use_cem: bool = Field(default=False, description="Enable CEM optimization")
    cem_enabled: bool = Field(default=False, description="Enable CEM optimization (alias)")
    cem_elite_frac: float = Field(default=0.2, description="CEM elite fraction")
    cem_iters: int = Field(default=2, description="CEM iterations")
    cem_noise_std: float = Field(default=0.1, description="CEM noise std")
    
    # Skills integration
    use_skills: bool = Field(default=False, description="Enable skills in planning")
    skill_len: int = Field(default=5, description="Skill sequence length")
    max_skills: int = Field(default=50, description="Maximum skills in library")
    p_use_skill: float = Field(default=0.3, description="Probability of using skill")
    
    # Plan hints
    use_plan_hints: bool = Field(default=False, description="Enable LLM plan hints")
    hint_seed_fraction: float = Field(default=0.3, description="Fraction of candidates seeded by hints")
    
    # Uncertainty
    lambda_uncert: float = Field(default=0.1, description="Uncertainty penalty weight")
    
    # Value computation
    rollout_steps: int = Field(
        default=5, description="Steps for model rollout"
    )
    terminal_value_weight: float = Field(
        default=1.0, description="Weight for terminal value"
    )


class DoomConfig(BaseModel):
    """Configuration for ViZDoom environment."""
    
    scenario: str = Field(default="basic", description="ViZDoom scenario name")
    buttons: List[str] = Field(
        default_factory=lambda: ["MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
        description="Available buttons"
    )
    frame_skip: int = Field(default=4, description="Frame skip for actions")
    resolution: int = Field(default=128, description="Screen resolution")
    stack: int = Field(default=4, description="Frame stacking")
    grayscale: bool = Field(default=True, description="Use grayscale observations")


class TrainingConfig(BaseModel):
    """Training configuration."""
    
    # Training loop
    max_episodes: int = Field(default=1000, description="Maximum training episodes")
    max_steps_per_episode: int = Field(
        default=500, description="Max steps per episode"
    )
    warmup_episodes: int = Field(
        default=10, description="Episodes with random actions"
    )
    
    # Learning rates
    world_model_lr: float = Field(
        default=3e-4, description="World model learning rate"
    )
    critic_lr: float = Field(default=3e-4, description="Critic learning rate")
    vit_lr: float = Field(default=1e-4, description="ViT backbone learning rate")
    
    # Batch training
    batch_size: int = Field(default=32, description="Training batch size")
    train_interval: int = Field(
        default=10, description="Steps between training updates"
    )
    train_steps: int = Field(
        default=10, description="Training steps per update"
    )
    
    # Experience replay
    replay_buffer_size: int = Field(
        default=10000, description="Replay buffer size"
    )
    min_replay_size: int = Field(
        default=1000, description="Minimum replay size before training"
    )
    
    # Multi-scale and multi-delta JEPA (M3)
    multi_scale: bool = Field(default=False, description="Enable multi-scale latent fields")
    jepa_deltas: List[int] = Field(
        default_factory=lambda: [1, 2, 4, 8], description="JEPA prediction deltas"
    )
    
    # Preference learning (M5)
    pref_weight: float = Field(default=0.0, description="Preference cost weight")
    ic_margin_frac: float = Field(default=0.1, description="IC margin fraction for safety")
    
    # Checkpointing
    checkpoint_interval: int = Field(
        default=100, description="Episodes between checkpoints"
    )
    checkpoint_dir: str = Field(
        default="checkpoints", description="Checkpoint directory"
    )
    
    # Logging
    log_interval: int = Field(default=10, description="Episodes between logs")
    metrics_file: str = Field(
        default="training_metrics.csv", description="Metrics output file"
    )
    
    # Device and reproducibility
    device: str = Field(default="cpu", description="Training device")
    seed: int = Field(default=42, description="Random seed")
    deterministic: bool = Field(
        default=True, description="Enable deterministic mode"
    )


class VizDoomConfig(BaseModel):
    """Configuration for ViZDoom environment."""
    
    scenario: Literal[
        "basic", "deadly_corridor", "defend_center", "defend_the_line",
        "health_gathering", "my_way_home", "take_cover"
    ] = Field(default="basic", description="ViZDoom scenario")
    
    wad_path: Optional[str] = Field(
        default=None, description="Custom WAD file path (overrides scenario)"
    )
    
    frame_skip: int = Field(default=4, description="Number of frames to skip")
    resolution: int = Field(default=128, description="Image resolution (square)")
    
    buttons: List[str] = Field(
        default_factory=lambda: [
            "MOVE_LEFT", "MOVE_RIGHT", "MOVE_FORWARD", "MOVE_BACKWARD",
            "TURN_LEFT", "TURN_RIGHT", "ATTACK", "USE"
        ],
        description="Available buttons for the scenario"
    )
    
    # Vision processing
    grayscale: bool = Field(default=True, description="Use grayscale rendering")
    stack_frames: int = Field(default=4, description="Number of frames to stack")
    
    # Game variables to track
    track_health: bool = Field(default=True, description="Track health changes")
    track_ammo: bool = Field(default=True, description="Track ammo usage")
    track_damage: bool = Field(default=True, description="Track damage taken")


class SkillsConfig(BaseModel):
    """Configuration for skill/macro action system."""
    
    enabled: bool = Field(default=False, description="Enable skills system")
    skill_length: int = Field(default=5, description="Length of skill sequences")
    max_skills: int = Field(default=50, description="Maximum skills in library")
    p_use_skill: float = Field(default=0.3, description="Probability of using skill")
    
    # Skill discovery
    min_episode_length: int = Field(
        default=20, description="Minimum episode length for skill extraction"
    )
    skill_overlap_threshold: float = Field(
        default=0.8, description="Threshold for skill similarity detection"
    )


class MonitorsConfig(BaseModel):
    """Configuration for auxiliary prediction heads."""
    
    enabled: bool = Field(default=False, description="Enable monitor heads")
    
    # Monitor types
    predict_health: bool = Field(default=True, description="Predict health changes")
    predict_ammo: bool = Field(default=True, description="Predict ammo usage")
    predict_enemy: bool = Field(default=True, description="Predict enemy presence")
    
    # Architecture
    hidden_dim: int = Field(default=64, description="Monitor hidden dimension")
    
    # Enemy heatmap
    enemy_heatmap: bool = Field(default=False, description="Generate enemy heatmap")
    heatmap_resolution: int = Field(default=32, description="Heatmap spatial resolution")


class IntrinsicCostConfig(BaseModel):
    """Configuration for intrinsic cost functions."""
    
    cost_type: Literal["cartpole", "vision", "doom", "custom"] = Field(
        default="cartpole", description="Type of intrinsic cost"
    )
    
    # CartPole-specific
    angle_weight: float = Field(default=1.0, description="Angle penalty weight")
    position_weight: float = Field(
        default=0.1, description="Position penalty weight"
    )
    angular_velocity_weight: float = Field(
        default=0.01, description="Angular velocity penalty weight"
    )
    linear_velocity_weight: float = Field(
        default=0.01, description="Linear velocity penalty weight"
    )
    angle_threshold: float = Field(
        default=0.2, description="Angle threshold for penalty"
    )
    position_threshold: float = Field(
        default=2.0, description="Position threshold for penalty"
    )
    
    # Vision-specific
    complexity_weight: float = Field(
        default=0.1, description="Visual complexity weight"
    )
    change_weight: float = Field(
        default=0.5, description="Visual change weight"
    )
    
    # Doom-specific weights (scenario-aware presets)
    w_damage: float = Field(default=5.0, description="Weight for damage penalty")
    w_ammo: float = Field(default=0.1, description="Weight for ammo usage penalty")
    w_stall: float = Field(default=0.01, description="Weight for visual stagnation penalty")
    w_position: float = Field(default=0.5, description="Weight for position penalty")
    w_navigation: float = Field(default=0.1, description="Weight for navigation penalty")
    
    # Thresholds
    stall_thresh: float = Field(default=0.02, description="Threshold for stagnation detection")
    damage_scale: float = Field(default=0.01, description="Damage normalization scale")
    ammo_scale: float = Field(default=0.1, description="Ammo usage normalization scale")


class EnvironmentConfig(BaseModel):
    """Environment configuration."""
    
    name: str = Field(default="CartPole-v1", description="Environment name")
    max_episode_steps: int = Field(
        default=500, description="Maximum steps per episode"
    )
    
    # Rendering
    render_mode: Optional[str] = Field(
        default=None, description="Render mode for environment"
    )
    render_interval: int = Field(
        default=100, description="Episodes between rendering"
    )
    
    # Environment-specific kwargs
    env_kwargs: Dict[str, Any] = Field(
        default_factory=dict, description="Additional environment arguments"
    )


class ConfiguratorConfig(BaseModel):
    """Configuration for adaptive configurator."""
    
    # Horizon adaptation
    adapt_horizon: bool = Field(
        default=True, description="Enable horizon adaptation"
    )
    min_horizon: int = Field(default=5, description="Minimum planning horizon")
    max_horizon: int = Field(default=20, description="Maximum planning horizon")
    horizon_adaptation_rate: float = Field(
        default=0.1, description="Horizon adaptation rate"
    )
    
    # Candidate adaptation
    adapt_candidates: bool = Field(
        default=True, description="Enable candidate count adaptation"
    )
    min_candidates: int = Field(
        default=50, description="Minimum number of candidates"
    )
    max_candidates: int = Field(
        default=200, description="Maximum number of candidates"
    )
    candidate_adaptation_rate: float = Field(
        default=0.1, description="Candidate adaptation rate"
    )
    
    # Performance tracking
    performance_window: int = Field(
        default=10, description="Window size for performance tracking"
    )
    performance_threshold: float = Field(
        default=0.1, description="Performance threshold for adaptation"
    )


class MemoryOptimizationConfig(BaseModel):
    """Configuration for memory optimization features."""
    
    enabled: bool = Field(default=True, description="Enable memory optimization")
    memory_monitor_interval: int = Field(
        default=1000, description="Steps between memory monitoring"
    )
    gradient_accumulation_steps: int = Field(
        default=1, description="Gradient accumulation steps"
    )
    chunk_size: int = Field(
        default=8, description="Chunk size for processing"
    )
    clear_memory_interval: int = Field(
        default=1000, description="Steps between memory clearing"
    )
    max_ram_usage_percent: float = Field(
        default=80.0, description="Maximum RAM usage percentage before clearing"
    )
    max_gpu_usage_gb: float = Field(
        default=6.0, description="Maximum GPU usage in GB before clearing"
    )
    
    @field_validator("memory_monitor_interval", "gradient_accumulation_steps", "chunk_size", "clear_memory_interval")
    @classmethod
    def validate_positive_int(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Value must be positive")
        return v
    
    @field_validator("max_ram_usage_percent")
    @classmethod
    def validate_ram_percent(cls, v: float) -> float:
        if v < 0.0 or v > 100.0:
            raise ValueError("RAM usage percentage must be between 0.0 and 100.0")
        return v
    
    @field_validator("max_gpu_usage_gb")
    @classmethod
    def validate_gpu_usage(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError("GPU usage must be non-negative")
        return v


class LLMConfig(BaseModel):
    """Configuration for LLM integration."""
    
    enabled: bool = Field(
        default=False, description="Enable LLM guidance"
    )
    provider: str = Field(
        default="offline_testing", description="LLM provider name"
    )
    replanning_interval: int = Field(
        default=50, description="Steps between LLM replanning"
    )
    pref_max: float = Field(
        default=0.3, description="Maximum preference weight adjustment"
    )
    temperature: float = Field(
        default=0.2, description="LLM sampling temperature"
    )
    
    # Provider-specific settings
    model: str = Field(
        default="gpt-4o-mini", description="Model name for API providers"
    )
    max_retries: int = Field(
        default=3, description="Maximum API retry attempts"
    )
    replay_dir: str = Field(
        default="llm_replays", description="Directory for replay files"
    )
    
    @field_validator("pref_max")
    @classmethod
    def validate_pref_max(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            raise ValueError("pref_max must be between 0.0 and 1.0")
        return v
    
    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if v < 0.0 or v > 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        return v


class MetaLearningConfig(BaseModel):
    """Configuration for meta-learning components."""
    
    enabled: bool = Field(default=True, description="Enable meta-learning")
    meta_context_dim: int = Field(default=256, description="Meta-context dimension")
    adaptation_rate: float = Field(default=0.1, description="Meta-adaptation rate")
    hypernetwork_hidden_dim: int = Field(default=512, description="Hypernetwork hidden dimension")


class ContrastiveConfig(BaseModel):
    """Configuration for contrastive learning."""
    
    temperature: float = Field(default=0.1, description="Contrastive temperature")
    queue_size: int = Field(default=65536, description="Queue size for negative samples")
    momentum: float = Field(default=0.999, description="Momentum encoder update rate")
    projection_dim: int = Field(default=128, description="Projection head dimension")


class AdversarialEvaluationConfig(BaseModel):
    """Configuration for adversarial evaluation."""
    
    enabled: bool = Field(default=True, description="Enable adversarial evaluation")
    evaluation_interval: int = Field(default=100, description="Evaluation interval")
    perturbation_strength: float = Field(default=0.1, description="Perturbation strength")
    robustness_threshold: float = Field(default=0.7, description="Robustness threshold")


class SelfEvaluationConfig(BaseModel):
    """Configuration for self-evaluation system."""
    
    enabled: bool = Field(default=True, description="Enable self-evaluation")
    evaluation_interval: int = Field(default=50, description="Evaluation interval")
    performance_window: int = Field(default=100, description="Performance evaluation window")
    suggestion_interval: int = Field(default=50, description="Suggestion generation interval")


class CurriculumConfig(BaseModel):
    """Configuration for curriculum learning."""
    
    enabled: bool = Field(default=True, description="Enable curriculum learning")
    difficulty_start: float = Field(default=0.1, description="Starting difficulty")
    difficulty_end: float = Field(default=1.0, description="Ending difficulty")
    difficulty_ramp_steps: int = Field(default=10000, description="Steps to ramp difficulty")
    max_difficulty: float = Field(default=1.0, description="Maximum difficulty")


class TransferConfig(BaseModel):
    """Configuration for transfer learning."""
    
    enabled: bool = Field(default=True, description="Enable transfer learning")
    source_tasks: List[str] = Field(default_factory=list, description="Source tasks for transfer")
    transfer_interval: int = Field(default=1000, description="Transfer evaluation interval")


class EnsembleConfig(BaseModel):
    """Configuration for ensemble methods."""
    
    enabled: bool = Field(default=True, description="Enable ensemble methods")
    num_models: int = Field(default=3, description="Number of ensemble models")
    diversity_weight: float = Field(default=0.1, description="Diversity regularization weight")


class MultiScaleConfig(BaseModel):
    """Configuration for multi-scale processing."""
    
    enabled: bool = Field(default=True, description="Enable multi-scale processing")
    scales: List[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0], description="Processing scales")
    fusion_method: str = Field(default="attention", description="Scale fusion method")


class TemporalConfig(BaseModel):
    """Configuration for temporal processing."""
    
    enabled: bool = Field(default=True, description="Enable temporal processing")
    sequence_length: int = Field(default=32, description="Temporal sequence length")
    memory_size: int = Field(default=1024, description="Temporal memory size")


class WaveJEPAConfig(BaseModel):
    """Main configuration for WaveJEPA system."""
    
    # Core components
    grid: GridConfig = Field(default_factory=GridConfig)
    perception: PerceptionConfig = Field(default_factory=PerceptionConfig)
    world_model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    critic: CriticConfig = Field(default_factory=CriticConfig)
    hdc: HDCConfig = Field(default_factory=HDCConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    intrinsic_cost: IntrinsicCostConfig = Field(
        default_factory=IntrinsicCostConfig
    )
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    configurator: ConfiguratorConfig = Field(default_factory=ConfiguratorConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    
    # ViZDoom-specific components
    vizdoom: VizDoomConfig = Field(default_factory=VizDoomConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    monitors: MonitorsConfig = Field(default_factory=MonitorsConfig)
    
    # Memory optimization
    memory_optimization: MemoryOptimizationConfig = Field(default_factory=MemoryOptimizationConfig)
    
    # Superintelligence components
    meta_learning: MetaLearningConfig = Field(default_factory=MetaLearningConfig)
    contrastive: ContrastiveConfig = Field(default_factory=ContrastiveConfig)
    adversarial_evaluation: AdversarialEvaluationConfig = Field(default_factory=AdversarialEvaluationConfig)
    self_evaluation: SelfEvaluationConfig = Field(default_factory=SelfEvaluationConfig)
    curriculum: CurriculumConfig = Field(default_factory=CurriculumConfig)
    transfer: TransferConfig = Field(default_factory=TransferConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    multi_scale: MultiScaleConfig = Field(default_factory=MultiScaleConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    
    # Global settings
    experiment_name: str = Field(
        default="wavejepa_experiment", description="Experiment name"
    )
    output_dir: str = Field(default="outputs", description="Output directory")
    
    @field_validator("training")
    @classmethod
    def validate_training_device(cls, v: TrainingConfig) -> TrainingConfig:
        """Validate training device."""
        if v.device not in ["cpu", "cuda", "auto"]:
            if not v.device.startswith("cuda:"):
                raise ValueError(
                    f"Invalid device '{v.device}'. "
                    "Use 'cpu', 'cuda', 'auto', or 'cuda:N'"
                )
        
        # Auto-detect device
        if v.device == "auto":
            v.device = "cuda" if torch.cuda.is_available() else "cpu"
            
        return v
    
    @field_validator("grid")
    @classmethod
    def validate_grid_compatibility(cls, v: GridConfig) -> GridConfig:
        """Validate grid configuration compatibility."""
        # Ensure grid is compatible with CA operations
        if v.height < 3 or v.width < 3:
            raise ValueError("Grid dimensions must be at least 3x3 for CA operations")
        return v
    
    model_config = ConfigDict(
        validate_assignment=True,
        extra="forbid",
        use_enum_values=True,
    )
