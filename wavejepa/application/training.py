"""Training orchestration and coordination."""

import logging
import time
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from wavejepa.config.schemas import WaveJEPAConfig
from wavejepa.domain.interfaces import Environment, Encoder, LLMController
from wavejepa.domain.types import Observation, Action, LatentGrid
from wavejepa.application.agent import Agent
from wavejepa.application.replay import ReplayBuffer
from wavejepa.application.metrics import MetricsTracker
from wavejepa.infrastructure.worldmodel.jepa import JEPALoss, EMATargetEncoder
from wavejepa.infrastructure.llm.factory import ProviderFactory
from wavejepa.infrastructure.llm.controller import LLMControllerImpl

# Try to import ViT encoder
try:
    from wavejepa.infrastructure.perception.vit_encoder import ViTEncoder, create_vit_encoder
    VIT_AVAILABLE = True
except ImportError:
    VIT_AVAILABLE = False
from wavejepa.infrastructure.io.io_utils import save_checkpoint, load_checkpoint


logger = logging.getLogger(__name__)


def create_llm_controller(config: WaveJEPAConfig) -> Optional[LLMController]:
    """Create LLM controller if enabled in configuration.
    
    Args:
        config: Full system configuration
        
    Returns:
        LLM controller instance or None if disabled
    """
    if not config.llm.enabled:
        return None
    
    try:
        # Create provider using factory
        provider_kwargs = {
            "temperature": config.llm.temperature
        }
        
        # Add provider-specific kwargs
        if config.llm.provider in ["openai", "openai_api"]:
            provider_kwargs["model"] = config.llm.model
            provider_kwargs["max_retries"] = config.llm.max_retries
        elif config.llm.provider == "replay":
            provider_kwargs["replay_dir"] = config.llm.replay_dir
        elif config.llm.provider in ["offline", "offline_testing"]:
            provider_kwargs["seed"] = config.training.seed
        
        provider = ProviderFactory.create(config.llm.provider, **provider_kwargs)
        
        # Create controller
        controller = LLMControllerImpl(
            provider=provider,
            pref_max=config.llm.pref_max,
            temperature=config.llm.temperature
        )
        
        logger.info(f"LLM controller created with provider: {config.llm.provider}")
        return controller
        
    except Exception as e:
        logger.error(f"Failed to create LLM controller: {e}")
        logger.info("Continuing without LLM guidance")
        return None


def create_encoder(
    config: WaveJEPAConfig,
    device: str = "cpu"
) -> Encoder:
    """Create encoder based on configuration.
    
    Args:
        config: Full system configuration
        device: Device for computation
        
    Returns:
        Configured encoder
        
    Raises:
        ValueError: If encoder type is not supported
    """
    encoder_type = config.perception.encoder_type
    
    if encoder_type == "vit":
        if not VIT_AVAILABLE:
            raise ValueError("ViT encoder not available. Install required dependencies.")
        
        return create_vit_encoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=device
        )
    elif encoder_type == "conv":
        from wavejepa.infrastructure.perception.conv_encoder import ConvEncoder
        return ConvEncoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=device
        )
    elif encoder_type == "linear":
        from wavejepa.infrastructure.perception.vector_encoder import VectorEncoder
        return VectorEncoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=device
        )
    else:
        raise ValueError(f"Unsupported encoder type: {encoder_type}")


def setup_vit_optimizers(
    agent: Agent,
    config: WaveJEPAConfig
) -> Dict[str, optim.Optimizer]:
    """Setup optimizers with separate learning rates for ViT components.
    
    Args:
        agent: WaveJEPA agent with ViT encoder
        config: Training configuration
        
    Returns:
        Dictionary of optimizers
    """
    optimizers = {}
    
    # Check if encoder is ViT
    if hasattr(agent.encoder, 'grid_projector'):
        # ViT encoder with separate learning rates
        vit_params = []
        projector_params = []
        
        # ViT backbone parameters
        for name, param in agent.encoder.named_parameters():
            if 'grid_projector' in name:
                projector_params.append(param)
            else:
                vit_params.append(param)
        
        # ViT optimizer (lower learning rate)
        vit_lr = getattr(config.training, 'vit_lr', 1e-4)
        optimizers['vit'] = optim.AdamW(
            vit_params,
            lr=vit_lr,
            weight_decay=0.05
        )
        
        # Projector + world model optimizer (higher learning rate)
        world_model_params = list(projector_params)
        if hasattr(agent.world_model, 'parameters'):
            world_model_params.extend(agent.world_model.parameters())
            
        optimizers['world_model'] = optim.AdamW(
            world_model_params,
            lr=config.training.world_model_lr,
            weight_decay=0.05
        )
        
        # Critic optimizer
        if hasattr(agent.critic, 'parameters'):
            optimizers['critic'] = optim.AdamW(
                agent.critic.parameters(),
                lr=config.training.critic_lr,
                weight_decay=0.05
            )
    else:
        # Standard optimizers for non-ViT encoders
        world_model_params = []
        if hasattr(agent.encoder, 'parameters'):
            world_model_params.extend(agent.encoder.parameters())
        if hasattr(agent.world_model, 'parameters'):
            world_model_params.extend(agent.world_model.parameters())
            
        optimizers['world_model'] = optim.Adam(
            world_model_params,
            lr=config.training.world_model_lr
        )
        
        if hasattr(agent.critic, 'parameters'):
            optimizers['critic'] = optim.Adam(
                agent.critic.parameters(),
                lr=config.training.critic_lr
            )
    
    return optimizers


class Trainer:
    """Coordinates training of WaveJEPA components."""

    def __init__(
        self,
        agent: Agent,
        env: Environment,
        config: WaveJEPAConfig,
        output_dir: str = "outputs",
    ) -> None:
        """Initialize trainer.
        
        Args:
            agent: WaveJEPA agent
            env: Training environment
            config: Training configuration
            output_dir: Output directory for checkpoints and logs
        """
        self.agent = agent
        self.env = env
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set device
        self.device = torch.device(config.training.device)
        logger.info(f"Training on device: {self.device}")
        
        # Initialize components
        self._setup_training_components()
        self._setup_optimizers()
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            capacity=config.training.replay_buffer_size,
            batch_size=config.training.batch_size,
        )
        
        # Metrics tracking
        self.metrics = MetricsTracker()
        self.training_step = 0
        
        # Create LLM controller if enabled
        self.llm_controller = create_llm_controller(config)
        
        logger.info("Trainer initialized")

    def _setup_training_components(self) -> None:
        """Setup training-specific components."""
        # Check if multi-scale training is enabled
        self.use_multiscale = getattr(self.config.training, 'multi_scale', False)
        
        if self.use_multiscale:
            # Multi-scale JEPA loss
            deltas = getattr(self.config.training, 'jepa_deltas', [1, 2, 4, 8])
            self.jepa_loss = MultiScaleJEPALoss(
                prediction_deltas=deltas,
                device=self.device
            )
            logger.info(f"Using multi-scale JEPA with deltas: {deltas}")
            
            # Check if world model supports multi-scale
            if not hasattr(self.agent.world_model, 'predict_multiscale'):
                logger.warning(
                    "Multi-scale training enabled but world model doesn't support it. "
                    "Falling back to standard JEPA loss."
                )
                self.use_multiscale = False
                self.jepa_loss = JEPALoss(
                    prediction_steps=self.config.world_model.prediction_steps,
                    device=self.device
                )
        else:
            # Standard JEPA loss
            self.jepa_loss = JEPALoss(
                prediction_steps=self.config.world_model.prediction_steps,
                device=self.device
            )
        
        # EMA target encoder for JEPA
        self.ema_target = EMATargetEncoder(
            encoder=self.agent.encoder,
            tau=self.config.world_model.ema_tau,
            device=self.device
        )
        
        # Multi-scale projector for EMA target if needed
        if self.use_multiscale and hasattr(self.agent.world_model, 'projector'):
            import copy
            self.ema_projector = copy.deepcopy(self.agent.world_model.projector)
            # Freeze projector parameters for target
            for param in self.ema_projector.parameters():
                param.requires_grad = False
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.td_loss = nn.MSELoss()

    def _setup_optimizers(self) -> None:
        """Setup optimizers for trainable components."""
        # Use specialized ViT optimizer setup if available
        if hasattr(self.agent.encoder, 'grid_projector'):
            # ViT encoder with separate optimizers
            self.optimizers = setup_vit_optimizers(self.agent, self.config)
            
            # For backward compatibility, set primary optimizers
            self.world_model_optimizer = self.optimizers.get('world_model')
            self.critic_optimizer = self.optimizers.get('critic')
            self.vit_optimizer = self.optimizers.get('vit')
            
            logger.info(
                f"ViT optimizers initialized: "
                f"vit_lr={self.vit_optimizer.param_groups[0]['lr']:.6f}, "
                f"world_model_lr={self.world_model_optimizer.param_groups[0]['lr']:.6f}"
            )
        else:
            # Standard optimizer setup
            world_model_params = []
            
            # Add encoder parameters if trainable
            if hasattr(self.agent.encoder, 'parameters'):
                world_model_params.extend(self.agent.encoder.parameters())
            
            # Add world model parameters
            if hasattr(self.agent.world_model, 'parameters'):
                world_model_params.extend(self.agent.world_model.parameters())
            
            self.world_model_optimizer = optim.Adam(
                world_model_params,
                lr=self.config.training.world_model_lr
            )
            
            # Critic optimizer
            if hasattr(self.agent.critic, 'parameters'):
                self.critic_optimizer = optim.Adam(
                    self.agent.critic.parameters(),
                    lr=self.config.training.critic_lr
                )
            else:
                self.critic_optimizer = None
            
            self.vit_optimizer = None
            self.optimizers = {
                'world_model': self.world_model_optimizer,
                'critic': self.critic_optimizer
            }
            
            logger.info("Standard optimizers initialized")

    def set_seed(self, seed: int) -> None:
        """Set random seeds for reproducibility.
        
        Args:
            seed: Random seed value
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        
        if self.config.training.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        logger.info(f"Random seed set to {seed}")

    def step_world_model(
        self, 
        observations: List[Observation],
        actions: List[Action],
        next_observations: List[Observation]
    ) -> Dict[str, float]:
        """Train world model using JEPA loss.
        
        Args:
            observations: Batch of observations
            actions: Batch of actions
            next_observations: Batch of next observations
            
        Returns:
            Training metrics
        """
        if self.world_model_optimizer is None:
            return {"world_model_loss": 0.0}
        
        # Zero gradients for all optimizers
        self.world_model_optimizer.zero_grad()
        if self.vit_optimizer is not None:
            self.vit_optimizer.zero_grad()
        
        # Encode observations
        latents = [self.agent.encoder.encode(obs) for obs in observations]
        target_latents = [self.ema_target.encode(obs) for obs in next_observations]
        
        # Check if world model is ensemble
        is_ensemble = hasattr(self.agent.world_model, 'get_model_count')
        
        # Predict next latents using world model
        predicted_latents = []
        ensemble_loss = 0.0
        
        for latent, action in zip(latents, actions):
            # For each prediction step in JEPA
            pred_steps = {}
            for step in self.config.world_model.prediction_steps:
                if is_ensemble:
                    # For ensemble, train each model separately and average loss
                    individual_preds = self.agent.world_model.get_individual_predictions(
                        latent, action, steps=step
                    )
                    # Use ensemble mean for main prediction
                    pred = self.agent.world_model.predict(latent, action, steps=step)
                    pred_steps[step] = pred
                    
                    # Additional ensemble loss (average across individual models)
                    target_latent = target_latents[0]  # Use first target for consistency
                    for individual_pred in individual_preds:
                        ensemble_loss += self.jepa_loss._cosine_loss(individual_pred, target_latent)
                    ensemble_loss /= len(individual_preds)
                else:
                    pred = self.agent.world_model.predict(latent, action, steps=step)
                    pred_steps[step] = pred
            predicted_latents.append(pred_steps)
        
        # Compute main JEPA loss
        main_loss = self.jepa_loss.compute_loss(predicted_latents, target_latents)
        
        # Total loss includes ensemble regularization if applicable
        if is_ensemble:
            ensemble_loss /= len(latents)  # Average over batch
            total_loss = main_loss + 0.1 * ensemble_loss  # Small weight for ensemble loss
        else:
            total_loss = main_loss
            ensemble_loss = 0.0
        
        # Backward pass
        total_loss.backward()
        
        # Gradient clipping and optimizer steps
        if self.vit_optimizer is not None:
            # Separate gradient clipping for ViT and world model
            torch.nn.utils.clip_grad_norm_(
                self.vit_optimizer.param_groups[0]['params'], 
                max_norm=1.0
            )
            torch.nn.utils.clip_grad_norm_(
                self.world_model_optimizer.param_groups[0]['params'], 
                max_norm=1.0
            )
            self.vit_optimizer.step()
        else:
            torch.nn.utils.clip_grad_norm_(
                self.world_model_optimizer.param_groups[0]['params'], 
                max_norm=1.0
            )
        
        self.world_model_optimizer.step()
        
        # Update EMA target encoder
        self.ema_target.update()
        
        # Update EMA projector if multi-scale
        if self.use_multiscale and hasattr(self, 'ema_projector'):
            with torch.no_grad():
                tau = self.config.world_model.ema_tau
                for target_param, source_param in zip(
                    self.ema_projector.parameters(),
                    self.agent.world_model.projector.parameters()
                ):
                    target_param.data.mul_(tau).add_(
                        source_param.data, alpha=1.0 - tau
                    )
        
        metrics = {"world_model_loss": main_loss.item()}
        if is_ensemble:
            metrics["ensemble_loss"] = ensemble_loss.item()
            metrics["total_world_model_loss"] = total_loss.item()
            metrics["ensemble_size"] = self.agent.world_model.get_model_count()
        if self.use_multiscale:
            metrics["multiscale_enabled"] = True
            metrics["jepa_deltas"] = getattr(self.config.training, 'jepa_deltas', [1, 2, 4, 8])
        
        return metrics

    def step_critic(
        self,
        observations: List[Observation],
        intrinsic_costs: List[float],
        next_observations: List[Observation],
        dones: List[bool]
    ) -> Dict[str, float]:
        """Train critic using TD learning.
        
        Args:
            observations: Batch of observations
            intrinsic_costs: Batch of intrinsic costs
            next_observations: Batch of next observations
            dones: Batch of done flags
            
        Returns:
            Training metrics
        """
        if self.critic_optimizer is None:
            return {"critic_loss": 0.0, "value_loss": 0.0, "ic_loss": 0.0}
        
        self.critic_optimizer.zero_grad()
        
        # Encode observations
        latents = [self.agent.encoder.encode(obs) for obs in observations]
        next_latents = [self.agent.encoder.encode(obs) for obs in next_observations]
        
        # Critic predictions
        values = []
        predicted_ics = []
        next_values = []
        
        for latent in latents:
            value, pred_ic = self.agent.critic.forward(latent)
            values.append(value.item())  # Extract scalar from tensor
            predicted_ics.append(pred_ic.item())  # Extract scalar from tensor
        
        for next_latent, done in zip(next_latents, dones):
            if done:
                next_values.append(0.0)
            else:
                next_value, _ = self.agent.critic.forward(next_latent)
                next_values.append(next_value.item())  # Extract scalar from tensor
        
        # Convert to tensors
        values_tensor = torch.tensor(values, device=self.device)
        predicted_ics_tensor = torch.tensor(predicted_ics, device=self.device)
        next_values_tensor = torch.tensor(next_values, device=self.device)
        intrinsic_costs_tensor = torch.tensor(intrinsic_costs, device=self.device)
        
        # TD targets for value function
        gamma = self.config.critic.gamma
        td_targets = intrinsic_costs_tensor + gamma * next_values_tensor
        
        # Losses
        value_loss = self.td_loss(values_tensor, td_targets.detach())
        ic_loss = self.mse_loss(predicted_ics_tensor, intrinsic_costs_tensor)
        
        # Combined loss
        total_loss = (
            self.config.critic.value_loss_weight * value_loss +
            self.config.critic.ic_loss_weight * ic_loss
        )
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic_optimizer.param_groups[0]['params'],
            max_norm=1.0
        )
        self.critic_optimizer.step()
        
        return {
            "critic_loss": total_loss.item(),
            "value_loss": value_loss.item(),
            "ic_loss": ic_loss.item(),
        }

    def collect_experience(self, num_steps: int, random_policy: bool = False) -> None:
        """Collect experience in the environment.
        
        Args:
            num_steps: Number of steps to collect
            random_policy: Whether to use random policy
        """
        obs, _ = self.env.reset()
        episode_length = 0
        
        for step in range(num_steps):
            if random_policy:
                # Random action for warmup
                if hasattr(self.env.action_space, 'n'):
                    action = self.env.action_space.sample()
                else:
                    action = random.randint(0, 1)  # Binary action space
            else:
                action = self.agent.act(obs)
            
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # Compute intrinsic cost
            intrinsic_cost = self.agent.intrinsic_cost.compute(obs)
            
            # Store experience
            self.replay_buffer.add(obs, action, intrinsic_cost, next_obs, done)
            
            obs = next_obs
            episode_length += 1
            
            if done or episode_length >= self.config.environment.max_episode_steps:
                if not random_policy:
                    self.agent.end_episode(obs)
                
                obs, _ = self.env.reset()
                if not random_policy:
                    self.agent.reset_episode()
                episode_length = 0

    def train_step(self) -> Dict[str, float]:
        """Perform one training step.
        
        Returns:
            Training metrics
        """
        if len(self.replay_buffer) < self.config.training.min_replay_size:
            return {}
        
        metrics = {}
        
        # Sample batch from replay buffer
        batch = self.replay_buffer.sample()
        
        # Train world model
        wm_metrics = self.step_world_model(
            batch["observations"],
            batch["actions"],
            batch["next_observations"]
        )
        metrics.update(wm_metrics)
        
        # Train critic
        critic_metrics = self.step_critic(
            batch["observations"],
            batch["intrinsic_costs"],
            batch["next_observations"],
            batch["dones"]
        )
        metrics.update(critic_metrics)
        
        self.training_step += 1
        return metrics

    def train(self) -> None:
        """Main training loop."""
        logger.info("Starting training")
        
        # Set random seed
        self.set_seed(self.config.training.seed)
        
        # Warmup with random policy
        logger.info(f"Warmup: collecting {self.config.training.warmup_episodes} episodes")
        for episode in range(self.config.training.warmup_episodes):
            obs, _ = self.env.reset()
            done = False
            step_count = 0
            
            while not done and step_count < self.config.environment.max_episode_steps:
                if hasattr(self.env.action_space, 'n'):
                    action = self.env.action_space.sample()
                else:
                    action = random.randint(0, 1)
                
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                intrinsic_cost = self.agent.intrinsic_cost.compute(obs)
                self.replay_buffer.add(obs, action, intrinsic_cost, next_obs, done)
                
                obs = next_obs
                step_count += 1
        
        logger.info(f"Warmup complete. Replay buffer size: {len(self.replay_buffer)}")
        
        # Main training loop
        total_training_steps = 0
        
        for episode in range(self.config.training.max_episodes):
            episode_start_time = time.time()
            
            # Reset environment and agent
            obs, _ = self.env.reset()
            self.agent.reset_episode()
            
            episode_reward = 0.0
            episode_steps = 0
            episode_training_metrics = []
            
            while episode_steps < self.config.environment.max_episode_steps:
                # Agent acts
                action = self.agent.act(obs)
                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                # Store experience
                intrinsic_cost = self.agent.intrinsic_cost.compute(obs)
                self.replay_buffer.add(obs, action, intrinsic_cost, next_obs, done)
                
                episode_reward += reward
                episode_steps += 1
                
                # Training step
                if (
                    total_training_steps % self.config.training.train_interval == 0
                    and len(self.replay_buffer) >= self.config.training.min_replay_size
                ):
                    for _ in range(self.config.training.train_steps):
                        train_metrics = self.train_step()
                        if train_metrics:
                            episode_training_metrics.append(train_metrics)
                
                total_training_steps += 1
                obs = next_obs
                
                if done:
                    break
            
            # End episode
            episode_stats = self.agent.end_episode(obs)
            episode_time = time.time() - episode_start_time
            
            # LLM episode critique and preference adjustment
            if self.llm_controller and self.config.llm.enabled:
                self._llm_episode_analysis(episode_stats, episode)
            
            # Aggregate training metrics
            if episode_training_metrics:
                avg_metrics = {}
                for key in episode_training_metrics[0]:
                    avg_metrics[f"avg_{key}"] = np.mean([m[key] for m in episode_training_metrics])
                episode_stats.update(avg_metrics)
            
            episode_stats.update({
                "episode_reward": episode_reward,
                "episode_time": episode_time,
                "training_steps": len(episode_training_metrics),
                "replay_buffer_size": len(self.replay_buffer),
            })
            
            # Logging
            if episode % self.config.training.log_interval == 0:
                logger.info(
                    f"Episode {episode}: reward={episode_reward:.2f}, "
                    f"steps={episode_steps}, ic={episode_stats['total_intrinsic_cost']:.3f}, "
                    f"time={episode_time:.1f}s"
                )
                
                if episode_training_metrics:
                    latest_metrics = episode_training_metrics[-1]
                    logger.info(
                        f"  Training: wm_loss={latest_metrics.get('world_model_loss', 0):.4f}, "
                        f"critic_loss={latest_metrics.get('critic_loss', 0):.4f}"
                    )
            
            # Save metrics
            self.metrics.log_episode(episode_stats)
            
            # Checkpointing
            if episode % self.config.training.checkpoint_interval == 0:
                self.save_checkpoint(episode)
        
        logger.info("Training completed")
        
        # Save final checkpoint
        self.save_checkpoint(self.config.training.max_episodes)
        
        # Save final metrics
        metrics_path = self.output_dir / self.config.training.metrics_file
        self.metrics.save_to_csv(str(metrics_path))
        logger.info(f"Metrics saved to {metrics_path}")

    def save_checkpoint(self, episode: int) -> None:
        """Save training checkpoint.
        
        Args:
            episode: Current episode number
        """
        checkpoint_path = self.output_dir / f"checkpoint_episode_{episode}.pt"
        
        checkpoint_data = {
            "episode": episode,
            "training_step": self.training_step,
            "agent_state": self.agent.get_state(),
            "config": self.config.model_dump(),
        }
        
        # Add model states if available
        if hasattr(self.agent.encoder, 'state_dict'):
            checkpoint_data["encoder_state"] = self.agent.encoder.state_dict()
        
        if hasattr(self.agent.world_model, 'state_dict'):
            checkpoint_data["world_model_state"] = self.agent.world_model.state_dict()
        
        if hasattr(self.agent.critic, 'state_dict'):
            checkpoint_data["critic_state"] = self.agent.critic.state_dict()
        
        # Add optimizer states
        if self.world_model_optimizer:
            checkpoint_data["world_model_optimizer_state"] = self.world_model_optimizer.state_dict()
        
        if self.critic_optimizer:
            checkpoint_data["critic_optimizer_state"] = self.critic_optimizer.state_dict()
            
        if hasattr(self, 'vit_optimizer') and self.vit_optimizer:
            checkpoint_data["vit_optimizer_state"] = self.vit_optimizer.state_dict()
        
        save_checkpoint(checkpoint_data, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load training checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint_data = load_checkpoint(checkpoint_path, self.device)
        
        # Load agent state
        self.agent.load_state(checkpoint_data["agent_state"])
        self.training_step = checkpoint_data.get("training_step", 0)
        
        # Load model states if available
        if "encoder_state" in checkpoint_data and hasattr(self.agent.encoder, 'load_state_dict'):
            self.agent.encoder.load_state_dict(checkpoint_data["encoder_state"])
        
        if "world_model_state" in checkpoint_data and hasattr(self.agent.world_model, 'load_state_dict'):
            self.agent.world_model.load_state_dict(checkpoint_data["world_model_state"])
        
        if "critic_state" in checkpoint_data and hasattr(self.agent.critic, 'load_state_dict'):
            self.agent.critic.load_state_dict(checkpoint_data["critic_state"])
        
        # Load optimizer states
        if "world_model_optimizer_state" in checkpoint_data and self.world_model_optimizer:
            self.world_model_optimizer.load_state_dict(checkpoint_data["world_model_optimizer_state"])
        
        if "critic_optimizer_state" in checkpoint_data and self.critic_optimizer:
            self.critic_optimizer.load_state_dict(checkpoint_data["critic_optimizer_state"])
            
        if ("vit_optimizer_state" in checkpoint_data and 
            hasattr(self, 'vit_optimizer') and self.vit_optimizer):
            self.vit_optimizer.load_state_dict(checkpoint_data["vit_optimizer_state"])
        
        logger.info(f"Checkpoint loaded: {checkpoint_path}")

    def get_training_stats(self) -> Dict[str, Any]:
        """Get current training statistics.
        
        Returns:
            Training statistics
        """
        return {
            "training_step": self.training_step,
            "replay_buffer_size": len(self.replay_buffer),
            "agent_episodes": self.agent.episode_count,
            "agent_total_steps": self.agent.total_steps,
        }

    def _llm_episode_analysis(self, episode_stats: Dict[str, Any], episode: int) -> None:
        """Perform LLM analysis after episode completion.
        
        Args:
            episode_stats: Episode performance statistics
            episode: Episode number
        """
        try:
            # Episode critique
            critique = self.llm_controller.critique_episode(episode_stats)
            
            # Log critique
            if critique.failure_modes:
                logger.info(f"LLM failure modes: {', '.join(critique.failure_modes[:2])}")
            if critique.suggestions:
                logger.info(f"LLM suggestions: {', '.join(critique.suggestions[:2])}")
            
            # Preference adjustment (every 10 episodes)
            if episode % 10 == 0 and episode > 0:
                # Create transcript from recent episodes
                transcript = [{"episode": episode, "stats": episode_stats}]
                metrics = {
                    "avg_intrinsic_cost": episode_stats.get("average_intrinsic_cost", 0.0),
                    "episode_steps": episode_stats.get("steps", 0),
                    "episode_reward": episode_stats.get("episode_reward", 0.0)
                }
                
                pref_delta = self.llm_controller.reweight_preferences(transcript, metrics)
                
                # Apply preference weight (store for future use)
                if hasattr(self, '_llm_preference_weight'):
                    self._llm_preference_weight += pref_delta.weight
                else:
                    self._llm_preference_weight = pref_delta.weight
                
                # Clamp to safe range
                self._llm_preference_weight = max(
                    -self.config.llm.pref_max, 
                    min(self.config.llm.pref_max, self._llm_preference_weight)
                )
                
                logger.info(f"LLM preference adjustment: {pref_delta.weight:.3f} -> total: {self._llm_preference_weight:.3f}")
                logger.info(f"Rationale: {pref_delta.rationale}")
                
        except Exception as e:
            logger.warning(f"LLM episode analysis failed: {e}")
