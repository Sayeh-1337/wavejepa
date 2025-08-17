"""Agent facade that orchestrates all WaveJEPA components."""

import logging
import time
from typing import Dict, Any, Optional, List

import torch

from wavejepa.config.schemas import WaveJEPAConfig
from wavejepa.domain.interfaces import (
    Encoder, 
    WorldModel, 
    IntrinsicCost, 
    Critic, 
    Memory, 
    Planner,
    Environment,
    Configurator,
    LLMController
)
from wavejepa.domain.types import (
    Action, 
    LatentGrid, 
    Observation, 
    IntrinsicCost as ICType,
    PlanSketch,
    GoalSpec,
    Constraints,
    Skill
)
from wavejepa.application.metrics import MetricsTracker


logger = logging.getLogger(__name__)


class Agent:
    """Main agent that coordinates perception, planning, and action."""

    def __init__(
        self,
        encoder: Encoder,
        world_model: WorldModel,
        intrinsic_cost: IntrinsicCost,
        critic: Critic,
        memory: Memory,
        planner: Planner,
        configurator: Configurator,
        config: WaveJEPAConfig,
        metrics_tracker: Optional[MetricsTracker] = None,
        llm_controller: Optional[LLMController] = None,
    ) -> None:
        """Initialize agent with all components.
        
        Args:
            encoder: Perception encoder
            world_model: Neural CA world model
            intrinsic_cost: Immutable intrinsic cost function
            critic: Value/cost critic
            memory: HDC episodic memory
            planner: MPC planner
            configurator: Adaptive configurator
            config: Full system configuration
            metrics_tracker: Optional metrics tracker
            llm_controller: Optional LLM controller for high-level guidance
        """
        self.encoder = encoder
        self.world_model = world_model
        self.intrinsic_cost = intrinsic_cost
        self.critic = critic
        self.memory = memory
        self.planner = planner
        self.configurator = configurator
        self.config = config
        self.metrics_tracker = metrics_tracker or MetricsTracker()
        self.llm_controller = llm_controller
        
        # Episode tracking
        self.episode_count = 0
        self.step_count = 0
        self.total_steps = 0
        
        # LLM-related state
        self.current_goals: Optional[GoalSpec] = None
        self.current_plan_hints: Optional[PlanSketch] = None
        self.steps_since_replan = 0
        
        # Episode storage for memory
        self.current_episode_latents: List[LatentGrid] = []
        self.current_episode_actions: List[Action] = []
        self.current_episode_costs: List[ICType] = []
        
        llm_status = "enabled" if llm_controller else "disabled"
        logger.info(f"Agent initialized with all components, LLM {llm_status}")

    def reset_episode(self) -> None:
        """Reset agent state for new episode."""
        self.step_count = 0
        self.current_episode_latents.clear()
        self.current_episode_actions.clear()
        self.current_episode_costs.clear()
        
        # Reset LLM state
        self.steps_since_replan = 0
        
        # Generate new goals and plan at episode start if LLM enabled
        if self.llm_controller and self.config.llm.enabled:
            self._llm_episode_start()
        
        logger.debug(f"Agent reset for episode {self.episode_count}")

    def act(self, observation: Observation) -> Action:
        """Select action given observation.
        
        Args:
            observation: Current environment observation
            
        Returns:
            Selected action
        """
        start_time = time.time()
        
        # Encode observation to latent grid
        latent = self.encoder.encode(observation)
        self.current_episode_latents.append(latent)
        
        # Compute intrinsic cost
        intrinsic_cost = self.intrinsic_cost.compute(observation)
        self.current_episode_costs.append(intrinsic_cost)
        
        # Check if we need LLM replanning
        if (self.llm_controller and self.config.llm.enabled and 
            self.steps_since_replan >= self.config.llm.replanning_interval):
            self._llm_replan(latent)
        
        # Plan action using current latent state
        action = self.planner.propose(latent)
        self.current_episode_actions.append(action)
        
        # Update step counters
        self.step_count += 1
        self.total_steps += 1
        self.steps_since_replan += 1
        
        # Track metrics
        planning_time = time.time() - start_time
        self.metrics_tracker.log_step({
            "episode": self.episode_count,
            "step": self.step_count,
            "intrinsic_cost": intrinsic_cost,
            "planning_time": planning_time,
            "action": action,
        })
        
        logger.debug(
            f"Step {self.step_count}: action={action}, "
            f"ic={intrinsic_cost:.3f}, time={planning_time:.3f}s"
        )
        
        return action

    def plan_action(self, observation_tensor: torch.Tensor) -> Action:
        """Plan action given preprocessed observation tensor.
        
        This method is designed for vision modality where observations
        are already preprocessed into tensors by adapters.
        
        Args:
            observation_tensor: Preprocessed observation tensor (e.g., stacked frames)
            
        Returns:
            Selected action
        """
        start_time = time.time()
        
        # Encode tensor observation to latent grid
        if self.config.perception.modality == "vision":
            latent = self._encode_pixels(observation_tensor)
        else:
            # For non-vision modalities, use standard encoder
            latent = self.encoder.encode(observation_tensor)
            
        self.current_episode_latents.append(latent)
        
        # For vision modality, we need to compute intrinsic cost differently
        # since we may not have direct access to info dict
        if hasattr(self.intrinsic_cost, 'compute_from_latent'):
            intrinsic_cost = self.intrinsic_cost.compute_from_latent(latent)
        else:
            intrinsic_cost = 0.01  # Small baseline cost
            
        self.current_episode_costs.append(intrinsic_cost)
        
        # Plan action using current latent state
        action = self.planner.propose(latent)
        self.current_episode_actions.append(action)
        
        # Update step counters
        self.step_count += 1
        self.total_steps += 1
        
        # Track metrics
        planning_time = time.time() - start_time
        self.metrics_tracker.log_step({
            "episode": self.episode_count,
            "step": self.step_count,
            "intrinsic_cost": intrinsic_cost,
            "planning_time": planning_time,
            "action": action,
        })
        
        logger.debug(
            f"Vision step {self.step_count}: action={action}, "
            f"ic={intrinsic_cost:.3f}, time={planning_time:.3f}s"
        )
        
        return action

    def _encode_pixels(self, pixel_tensor: torch.Tensor) -> LatentGrid:
        """Encode pixel tensor to latent grid.
        
        Args:
            pixel_tensor: Pixel tensor of shape (1, K, H, W) in [0, 1]
            
        Returns:
            Encoded latent grid
        """
        if self.config.perception.encoder_type in ["conv", "vit"]:
            # Use forward method for vision encoders (preserves gradients)
            if hasattr(self.encoder, 'forward'):
                latent = self.encoder.forward(pixel_tensor)
            else:
                latent = self.encoder.encode(pixel_tensor)
        else:
            # Fallback to encode method
            latent = self.encoder.encode(pixel_tensor)
            
        return latent

    def train_step(self, pixel_batch: Dict[str, torch.Tensor] = None) -> Dict[str, float]:
        """Perform one training step.
        
        Args:
            pixel_batch: Optional pixel batch for vision training
            
        Returns:
            Training metrics
        """
        if pixel_batch is not None and self.config.perception.modality == "vision":
            return self._train_step_pixels(pixel_batch)
        else:
            # Use standard training (not implemented in base agent)
            logger.warning("Standard training not implemented in base Agent")
            return {}

    def _train_step_pixels(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Training step for pixel observations with memory optimization.
        
        Args:
            batch: Batch from PixelReplayBuffer
            
        Returns:
            Training metrics
        """
        # Move batch to device and ensure proper memory management
        obs = batch["observations"].to(self.config.training.device)  # (B, K, H, W)
        actions = batch["actions"].to(self.config.training.device)   # (B,) for discrete or (B, n_buttons) for multi-binary
        next_obs = batch["next_observations"].to(self.config.training.device)  # (B, K, H, W)
        dones = batch["dones"].to(self.config.training.device)      # (B,)
        
        # World model training (JEPA loss) with memory optimization
        world_model_loss = self._world_model_loss_pixels_optimized(obs, actions, next_obs)
        
        # Critic training with memory optimization
        critic_loss = self._critic_loss_pixels_optimized(obs, batch["intrinsic_costs"], next_obs, dones)
        
        # Update target encoder with EMA
        if hasattr(self.encoder, 'target_encoder'):
            self._update_target_encoder()
        
        # Clear gradients to free memory
        if hasattr(self.world_model, 'optimizer'):
            self.world_model.optimizer.zero_grad()
        if hasattr(self.critic, 'optimizer'):
            self.critic.optimizer.zero_grad()
        
        metrics = {
            "world_model_loss": float(world_model_loss),
            "critic_loss": float(critic_loss),
            "total_loss": float(world_model_loss + critic_loss),
        }
        
        logger.debug(f"Pixel training: {metrics}")
        
        return metrics

    def _world_model_loss_pixels_optimized(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor
    ) -> torch.Tensor:
        """Compute JEPA loss for pixel observations with memory optimization.
        
        Args:
            obs: Current observations (B, K, H, W)
            actions: Actions taken (B,) for discrete or (B, n_buttons) for multi-binary
            next_obs: Next observations (B, K, H, W)
            
        Returns:
            JEPA loss tensor
        """
        batch_size = obs.shape[0]
        
        # Process in smaller chunks to reduce memory usage
        chunk_size = min(batch_size, 16)  # Process 16 samples at a time
        current_latents = []
        predicted_latents = []
        target_latents = []
        
        for i in range(0, batch_size, chunk_size):
            end_idx = min(i + chunk_size, batch_size)
            chunk_obs = obs[i:end_idx]
            chunk_next_obs = next_obs[i:end_idx]
            chunk_actions = actions[i:end_idx]
            
            # Encode current observations
            chunk_current_latents = []
            for j in range(chunk_obs.shape[0]):
                with torch.no_grad():  # Reduce memory usage during encoding
                    latent = self._encode_pixels(chunk_obs[j:j+1])  # (1, C, h, w)
                    chunk_current_latents.append(latent)
            chunk_current_latents = torch.cat(chunk_current_latents, dim=0)  # (chunk_size, C, h, w)
            current_latents.append(chunk_current_latents)
            
            # Predict next latents using world model
            chunk_predicted_latents = []
            for j in range(chunk_current_latents.shape[0]):
                # Handle action based on whether it's multi-binary or discrete
                action = chunk_actions[j]
                if action.dim() > 0 and action.numel() > 1:
                    # Multi-binary action - keep on same device as latent
                    action_to_use = action  # Keep as tensor on same device
                else:
                    # Discrete action - convert to scalar
                    action_to_use = action.item()
                    
                pred_latent = self.world_model.predict(
                    chunk_current_latents[j:j+1].squeeze(0),  # (C, h, w)
                    action_to_use,
                    steps=1
                )
                chunk_predicted_latents.append(pred_latent)
            chunk_predicted_latents = torch.stack(chunk_predicted_latents)  # (chunk_size, C, h, w)
            predicted_latents.append(chunk_predicted_latents)
            
            # Get target latents (no gradients)
            with torch.no_grad():
                if hasattr(self.encoder, 'target_encoder'):
                    target_encoder = self.encoder.target_encoder
                else:
                    target_encoder = self.encoder
                    
                chunk_target_latents = []
                for j in range(chunk_next_obs.shape[0]):
                    if hasattr(target_encoder, 'forward'):
                        target_latent = target_encoder.forward(chunk_next_obs[j:j+1])
                    else:
                        target_latent = target_encoder.encode(chunk_next_obs[j:j+1])
                    chunk_target_latents.append(target_latent.squeeze(0))
                chunk_target_latents = torch.stack(chunk_target_latents)  # (chunk_size, C, h, w)
                target_latents.append(chunk_target_latents)
            
            # Clear intermediate tensors to free memory
            del chunk_obs, chunk_next_obs, chunk_actions, chunk_current_latents, chunk_predicted_latents, chunk_target_latents
        
        # Concatenate all chunks
        current_latents = torch.cat(current_latents, dim=0)  # (B, C, h, w)
        predicted_latents = torch.cat(predicted_latents, dim=0)  # (B, C, h, w)
        target_latents = torch.cat(target_latents, dim=0)  # (B, C, h, w)
        
        # Compute cosine similarity loss efficiently
        pred_flat = predicted_latents.view(predicted_latents.shape[0], -1)
        target_flat = target_latents.view(target_latents.shape[0], -1)
        
        # Normalize vectors for cosine similarity
        pred_norm = torch.nn.functional.normalize(pred_flat, dim=1)
        target_norm = torch.nn.functional.normalize(target_flat, dim=1)
        
        # Cosine similarity (higher is better)
        cos_sim = torch.sum(pred_norm * target_norm, dim=1)
        
        # Convert to loss (1 - similarity, so lower is better)
        loss = torch.tensor(1.0, device=cos_sim.device) - cos_sim.mean()
        
        # Clear intermediate tensors
        del current_latents, predicted_latents, target_latents, pred_flat, target_flat, pred_norm, target_norm, cos_sim
        
        return loss

    def _critic_loss_pixels_optimized(
        self,
        obs: torch.Tensor,
        intrinsic_costs: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor
    ) -> torch.Tensor:
        """Compute critic loss for pixel observations with memory optimization.
        
        Args:
            obs: Current observations (B, K, H, W)
            intrinsic_costs: Intrinsic costs (B,)
            next_obs: Next observations (B, K, H, W)
            dones: Done flags (B,)
            
        Returns:
            Critic loss tensor
        """
        batch_size = obs.shape[0]
        chunk_size = min(batch_size, 16)  # Process 16 samples at a time
        
        current_latents = []
        next_latents = []
        current_values = []
        next_values = []
        predicted_costs = []
        
        for i in range(0, batch_size, chunk_size):
            end_idx = min(i + chunk_size, batch_size)
            chunk_obs = obs[i:end_idx]
            chunk_next_obs = next_obs[i:end_idx]
            chunk_dones = dones[i:end_idx]
            
            # Encode observations to latents
            chunk_current_latents = []
            chunk_next_latents = []
            
            for j in range(chunk_obs.shape[0]):
                with torch.no_grad():  # Reduce memory usage during encoding
                    curr_latent = self._encode_pixels(chunk_obs[j:j+1]).squeeze(0)  # (C, h, w)
                    chunk_current_latents.append(curr_latent)
                    
                    next_latent = self._encode_pixels(chunk_next_obs[j:j+1]).squeeze(0)  # (C, h, w)
                    chunk_next_latents.append(next_latent)
                    
            chunk_current_latents = torch.stack(chunk_current_latents)  # (chunk_size, C, h, w)
            chunk_next_latents = torch.stack(chunk_next_latents)  # (chunk_size, C, h, w)
            
            current_latents.append(chunk_current_latents)
            next_latents.append(chunk_next_latents)
            
            # Get value predictions
            chunk_current_values = []
            chunk_next_values = []
            chunk_predicted_costs = []
            
            for j in range(chunk_current_latents.shape[0]):
                curr_val, curr_ic = self.critic.forward(chunk_current_latents[j])
                chunk_current_values.append(curr_val)
                chunk_predicted_costs.append(curr_ic)
                
                if not chunk_dones[j]:
                    next_val, _ = self.critic.forward(chunk_next_latents[j])
                    chunk_next_values.append(next_val)
                else:
                    # Append 0.0 float for consistency (critic returns floats)
                    chunk_next_values.append(0.0)
            
            current_values.extend(chunk_current_values)
            next_values.extend(chunk_next_values)
            predicted_costs.extend(chunk_predicted_costs)
            
            # Clear intermediate tensors
            del chunk_obs, chunk_next_obs, chunk_dones, chunk_current_latents, chunk_next_latents, chunk_current_values, chunk_next_values, chunk_predicted_costs
        
        # Concatenate all chunks
        current_latents = torch.cat(current_latents, dim=0)  # (B, C, h, w)
        next_latents = torch.cat(next_latents, dim=0)  # (B, C, h, w)
        
        device = intrinsic_costs.device
        current_values = torch.tensor(current_values, device=device, dtype=torch.float32)
        next_values = torch.tensor(next_values, device=device, dtype=torch.float32) 
        predicted_costs = torch.tensor(predicted_costs, device=device, dtype=torch.float32)
        
        # TD targets
        gamma = self.config.critic.gamma
        td_targets = intrinsic_costs + gamma * next_values * (1 - dones)
        
        # Value loss
        value_loss = torch.nn.functional.mse_loss(current_values, td_targets.detach())
        
        # Intrinsic cost prediction loss
        ic_loss = torch.nn.functional.mse_loss(predicted_costs, intrinsic_costs)
        
        # Combined loss
        total_loss = (
            self.config.critic.value_loss_weight * value_loss +
            self.config.critic.ic_loss_weight * ic_loss
        )
        
        # Clear intermediate tensors
        del current_latents, next_latents, current_values, next_values, predicted_costs, td_targets
        
        return total_loss

    def _update_target_encoder(self) -> None:
        """Update target encoder with EMA."""
        if not hasattr(self.encoder, 'target_encoder'):
            return
            
        tau = self.config.world_model.ema_tau
        
        for target_param, param in zip(
            self.encoder.target_encoder.parameters(),
            self.encoder.parameters()
        ):
            target_param.data.mul_(tau).add_(param.data, alpha=1 - tau)

    def on_episode_end(self) -> None:
        """Handle end of episode for vision modality."""
        if self.config.perception.modality == "vision":
            # For vision, we might want to do special processing
            pass

    def end_episode(self, final_observation: Observation) -> Dict[str, Any]:
        """End current episode and store in memory.
        
        Args:
            final_observation: Final observation of the episode
            
        Returns:
            Episode statistics
        """
        # Encode final observation
        final_latent = self.encoder.encode(final_observation)
        final_ic = self.intrinsic_cost.compute(final_observation)
        
        self.current_episode_latents.append(final_latent)
        self.current_episode_costs.append(final_ic)
        
        # Store episode in HDC memory
        if len(self.current_episode_actions) > 0:
            self.memory.add_episode(
                self.current_episode_latents[:-1],  # Exclude final state
                self.current_episode_actions
            )
        
        # Compute episode statistics
        total_ic = sum(self.current_episode_costs)
        avg_ic = total_ic / len(self.current_episode_costs) if self.current_episode_costs else 0.0
        
        episode_stats = {
            "episode": self.episode_count,
            "steps": self.step_count,
            "total_intrinsic_cost": total_ic,
            "average_intrinsic_cost": avg_ic,
            "final_intrinsic_cost": final_ic,
            "memory_episodes": self.memory.size(),
        }
        
        # Update configurator based on performance
        if hasattr(self.configurator, 'update_horizon'):
            new_horizon = self.configurator.update_horizon(
                self.episode_count, -avg_ic  # Use negative IC as performance
            )
            episode_stats["planning_horizon"] = new_horizon
        
        if hasattr(self.configurator, 'update_candidates'):
            new_candidates = self.configurator.update_candidates(
                self.episode_count, -avg_ic
            )
            episode_stats["planning_candidates"] = new_candidates
        
        # Track episode metrics
        self.metrics_tracker.log_episode(episode_stats)
        
        self.episode_count += 1
        
        logger.info(
            f"Episode {self.episode_count - 1} ended: "
            f"steps={self.step_count}, total_ic={total_ic:.3f}, "
            f"avg_ic={avg_ic:.3f}"
        )
        
        return episode_stats

    def evaluate(
        self, 
        env: Environment, 
        num_episodes: int = 10,
        render: bool = False
    ) -> Dict[str, Any]:
        """Evaluate agent performance.
        
        Args:
            env: Environment for evaluation
            num_episodes: Number of episodes to evaluate
            render: Whether to render episodes
            
        Returns:
            Evaluation statistics
        """
        logger.info(f"Starting evaluation for {num_episodes} episodes")
        
        episode_rewards = []
        episode_lengths = []
        episode_ics = []
        
        for eval_episode in range(num_episodes):
            obs, _ = env.reset()
            self.reset_episode()
            
            episode_reward = 0.0
            episode_length = 0
            episode_ic = 0.0
            done = False
            
            while not done:
                action = self.act(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                episode_length += 1
                episode_ic += self.current_episode_costs[-1]
                
                if render and eval_episode == 0:  # Only render first episode
                    env.render()
            
            self.end_episode(obs)
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_ics.append(episode_ic)
            
            logger.debug(
                f"Eval episode {eval_episode}: "
                f"reward={episode_reward:.2f}, length={episode_length}, "
                f"ic={episode_ic:.3f}"
            )
        
        eval_stats = {
            "num_episodes": num_episodes,
            "mean_reward": float(torch.tensor(episode_rewards).mean()),
            "std_reward": float(torch.tensor(episode_rewards).std()),
            "mean_length": float(torch.tensor(episode_lengths).mean()),
            "std_length": float(torch.tensor(episode_lengths).std()),
            "mean_intrinsic_cost": float(torch.tensor(episode_ics).mean()),
            "std_intrinsic_cost": float(torch.tensor(episode_ics).std()),
            "min_reward": min(episode_rewards),
            "max_reward": max(episode_rewards),
        }
        
        logger.info(
            f"Evaluation complete: mean_reward={eval_stats['mean_reward']:.2f} "
            f"±{eval_stats['std_reward']:.2f}, "
            f"mean_length={eval_stats['mean_length']:.1f}"
        )
        
        return eval_stats

    def get_state(self) -> Dict[str, Any]:
        """Get current agent state for checkpointing.
        
        Returns:
            Agent state dictionary
        """
        return {
            "episode_count": self.episode_count,
            "step_count": self.step_count,
            "total_steps": self.total_steps,
            "memory_size": self.memory.size(),
            "config": self.config.model_dump(),
        }

    def load_state(self, state: Dict[str, Any]) -> None:
        """Load agent state from checkpoint.
        
        Args:
            state: Agent state dictionary
        """
        self.episode_count = state.get("episode_count", 0)
        self.step_count = state.get("step_count", 0)
        self.total_steps = state.get("total_steps", 0)
        
        logger.info(f"Agent state loaded: episode={self.episode_count}")

    def get_diagnostics(self) -> Dict[str, Any]:
        """Get diagnostic information about agent components.
        
        Returns:
            Diagnostic information dictionary
        """
        diagnostics = {
            "agent": {
                "episodes": self.episode_count,
                "total_steps": self.total_steps,
                "current_episode_steps": self.step_count,
            },
            "encoder": {
                "output_shape": self.encoder.output_shape,
            },
            "memory": self.memory.get_memory_stats() if hasattr(self.memory, 'get_memory_stats') else {"size": self.memory.size()},
            "intrinsic_cost": {
                "type": type(self.intrinsic_cost).__name__,
                "is_immutable": self.intrinsic_cost.is_immutable,
            },
        }
        
        return diagnostics

    def _llm_episode_start(self) -> None:
        """Handle LLM guidance at episode start."""
        try:
            # Create world summary
            world_summary = {
                "environment": self.config.environment.name,
                "action_space_size": getattr(self, '_action_space_size', 2),
                "episode": self.episode_count,
                "max_steps": self.config.environment.max_episode_steps
            }
            
            # Propose goals
            task_hint = f"Complete {self.config.environment.name} task efficiently"
            self.current_goals = self.llm_controller.propose_goals(task_hint, world_summary)
            
            # Create constraints
            constraints = Constraints(
                max_damage=100.0,  # Default constraints
                max_ammo_use=50.0,
                stall_thresh=0.05
            )
            
            # Create basic skills list
            skills = [
                Skill(name="basic_movement", length=5),
                Skill(name="exploration", length=10),
                Skill(name="goal_approach", length=8)
            ]
            
            # Generate plan sketch
            self.current_plan_hints = self.llm_controller.suggest_plan(
                self.current_goals, skills, constraints
            )
            
            # Apply plan hints to planner if it supports them
            if hasattr(self.planner, 'set_plan_hints'):
                self.planner.set_plan_hints(self.current_plan_hints)
            
            logger.info(f"LLM goals: {self.current_goals.primary}, horizon: {self.current_goals.horizon}")
            
        except Exception as e:
            logger.warning(f"LLM episode start failed: {e}")

    def _llm_replan(self, current_latent: LatentGrid) -> None:
        """Handle LLM replanning during episode."""
        try:
            if self.current_goals:
                # Create basic skills and constraints
                skills = [
                    Skill(name="basic_movement", length=5),
                    Skill(name="exploration", length=10)
                ]
                constraints = Constraints(max_damage=100.0, max_ammo_use=50.0, stall_thresh=0.05)
                
                # Generate new plan hints
                self.current_plan_hints = self.llm_controller.suggest_plan(
                    self.current_goals, skills, constraints
                )
                
                # Apply to planner
                if hasattr(self.planner, 'set_plan_hints'):
                    self.planner.set_plan_hints(self.current_plan_hints)
                
                self.steps_since_replan = 0
                logger.debug("LLM replanning completed")
                
        except Exception as e:
            logger.warning(f"LLM replanning failed: {e}")

    def set_plan_hints(self, sketch: PlanSketch) -> None:
        """Set plan hints on the planner (called from agent).
        
        Args:
            sketch: Plan sketch to apply as hints
        """
        self.current_plan_hints = sketch
        if hasattr(self.planner, 'set_plan_hints'):
            self.planner.set_plan_hints(sketch)
            logger.debug("Plan hints applied to planner")
