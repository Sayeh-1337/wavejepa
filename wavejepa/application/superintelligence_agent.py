"""Superintelligence agent with advanced self-learning capabilities."""

import logging
import time
from typing import Dict, Any, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from wavejepa.config.schemas import WaveJEPAConfig
from wavejepa.domain.interfaces import (
    Encoder, WorldModel, IntrinsicCost, Critic, Memory, Planner,
    Environment, Configurator, LLMController, EventBus, GoalManager, AgentStateMachine,
    EnemySpotted, EnemyKilled, TookDamage, AmmoLow, HealthLow, 
    WaypointReached, KeyItemPicked, ScenarioCompleted
)
from wavejepa.domain.types import (
    Action, LatentGrid, Observation, IntrinsicCost as ICType,
    PlanSketch, GoalSpec, Constraints, Skill
)
from wavejepa.application.metrics import MetricsTracker
from wavejepa.application.events import InMemoryEventBus
from wavejepa.application.goal_manager import HierarchicalGoalManager, GoalFactory
from wavejepa.application.agent_state_machine import FiniteStateMachine
from wavejepa.infrastructure.worldmodel.meta_neural_ca import MetaNeuralCA
from wavejepa.infrastructure.skills.hierarchical_skills import HierarchicalSkillLibrary
from wavejepa.infrastructure.skills.macro_actions import MacroActionFactory
from wavejepa.infrastructure.planner.candidate_mixer import MixedCandidateMixer
from wavejepa.infrastructure.evaluation.adversarial_evaluator import SelfEvaluationSystem


logger = logging.getLogger(__name__)


class SuperintelligenceAgent:
    """Superintelligence agent with advanced self-learning capabilities."""
    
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
        event_bus: Optional[EventBus] = None,
        goal_manager: Optional[GoalManager] = None,
        state_machine: Optional[AgentStateMachine] = None,
    ) -> None:
        """Initialize superintelligence agent."""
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
        
        # Initialize new components
        self.event_bus = event_bus or InMemoryEventBus()
        self.goal_manager = goal_manager or HierarchicalGoalManager()
        self.state_machine = state_machine or FiniteStateMachine(
            action_space_size=config.world_model.n_buttons
        )
        
        # Superintelligence components
        latent_dim = config.grid.channels * config.grid.height * config.grid.width
        self.skill_library = HierarchicalSkillLibrary(
            latent_dim=latent_dim,
            skill_dim=64,  # Default skill dimension
            max_skills=config.skills.max_skills if hasattr(config, 'skills') else 200,
            min_skill_length=config.skills.skill_length if hasattr(config, 'skills') else 5,
            max_skill_length=config.skills.skill_length * 4 if hasattr(config, 'skills') else 30,
            device=config.training.device
        )
        
        # Self-evaluation system
        latent_dim = config.grid.channels * config.grid.height * config.grid.width
        action_dim = config.world_model.action_dim
        self.self_evaluator = SelfEvaluationSystem(
            latent_dim=latent_dim,
            action_dim=action_dim,
            device=config.training.device,
            evaluation_interval=config.self_evaluation.evaluation_interval if hasattr(config, 'self_evaluation') else 1000
        )
        
        # Initialize macro actions and candidate mixer
        self.macro_actions = MacroActionFactory.create_default_macro_actions()
        self.candidate_mixer = MixedCandidateMixer(
            action_space_size=config.world_model.n_buttons,
            skill_library=self.skill_library,
            macro_actions=self.macro_actions,
            random_ratio=0.6,
            skill_ratio=0.3,
            hybrid_ratio=0.1
        )
        
        # Optimizers for all components
        self.encoder_optimizer = optim.AdamW(
            self.encoder.parameters(),
            lr=config.training.vit_lr,
            weight_decay=1e-4
        )
        
        self.world_model_optimizer = optim.AdamW(
            self.world_model.parameters(),
            lr=config.training.world_model_lr,
            weight_decay=1e-4
        )
        
        self.critic_optimizer = optim.AdamW(
            self.critic.parameters(),
            lr=config.training.critic_lr,
            weight_decay=1e-4
        )
        
        # Meta-learning optimizer if using MetaNeuralCA
        if isinstance(self.world_model, MetaNeuralCA):
            self.meta_optimizer = optim.AdamW(
                self.world_model.hypernetwork.parameters(),
                lr=1e-5,  # Default meta-learning rate
                weight_decay=1e-4
            )
        
        # Skill library optimizer
        self.skill_optimizer = optim.AdamW(
            self.skill_library.autoencoder.parameters(),
            lr=config.training.world_model_lr * 0.1,
            weight_decay=1e-4
        )
        
        # Learning rate schedulers
        self.encoder_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.encoder_optimizer, T_max=100000
        )
        self.world_model_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.world_model_optimizer, T_max=100000
        )
        self.critic_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.critic_optimizer, T_max=100000
        )
        
        # Episode tracking
        self.episode_count = 0
        self.step_count = 0
        self.total_steps = 0
        
        # Self-learning state
        self.current_episode_latents: List[LatentGrid] = []
        self.current_episode_actions: List[Action] = []
        self.current_episode_costs: List[ICType] = []
        self.current_episode_rewards: List[float] = []
        
        # Meta-learning state
        self.meta_context_history: List[torch.Tensor] = []
        self.adaptation_steps = 0
        
        # Skill discovery state
        self.skill_discovery_step = 0
        
        logger.info("SuperintelligenceAgent initialized with all advanced components")
    
    def setup_environment_integration(self, environment) -> None:
        """Set up integration with enhanced VizDoom environment."""
        if hasattr(environment, 'set_event_callback'):
            # Set up event callback to receive domain events from environment
            environment.set_event_callback(self._handle_environment_event)
            logger.info("Environment event callback set up")
        
        if hasattr(environment, 'get_waypoint_provider'):
            # Get waypoint provider for navigation
            waypoint_provider = environment.get_waypoint_provider()
            if waypoint_provider:
                # Set up goal manager with scenario goals
                scenario_goal = GoalFactory.create_scenario_goal(
                    environment.scenario if hasattr(environment, 'scenario') else 'basic',
                    waypoint_provider
                )
                self.goal_manager.set_scenario_goal(scenario_goal)
                logger.info(f"Goal manager set up for scenario: {environment.scenario}")
        
        # Subscribe to domain events for state machine transitions
        if self.event_bus:
            self.event_bus.subscribe("enemy_spotted", self._handle_enemy_spotted)
            self.event_bus.subscribe("enemy_killed", self._handle_enemy_killed)
            self.event_bus.subscribe("took_damage", self._handle_took_damage)
            self.event_bus.subscribe("ammo_low", self._handle_ammo_low)
            self.event_bus.subscribe("health_low", self._handle_health_low)
            self.event_bus.subscribe("waypoint_reached", self._handle_waypoint_reached)
            self.event_bus.subscribe("key_item_picked", self._handle_key_item_picked)
            self.event_bus.subscribe("scenario_completed", self._handle_scenario_completed)
            logger.info("Event bus subscriptions set up")
    
    def _handle_environment_event(self, event) -> None:
        """Handle domain events from the environment."""
        if self.event_bus:
            self.event_bus.publish(event)
    
    def _handle_enemy_spotted(self, event: EnemySpotted) -> None:
        """Handle enemy spotted event."""
        if self.state_machine:
            self.state_machine.transition(event)
        logger.debug(f"Enemy spotted: prob={event.enemy_prob}, pos={event.position}")
    
    def _handle_enemy_killed(self, event: EnemyKilled) -> None:
        """Handle enemy killed event."""
        if self.state_machine:
            self.state_machine.transition(event)
        if self.goal_manager:
            self.goal_manager.advance_goal(event)
        logger.debug(f"Enemy killed: count={event.kill_count}")
    
    def _handle_took_damage(self, event: TookDamage) -> None:
        """Handle damage taken event."""
        if self.state_machine:
            self.state_machine.transition(event)
        logger.debug(f"Took damage: {event.damage}, health={event.health}")
    
    def _handle_ammo_low(self, event: AmmoLow) -> None:
        """Handle low ammo event."""
        if self.state_machine:
            self.state_machine.transition(event)
        logger.debug(f"Ammo low: {event.ammo}")
    
    def _handle_health_low(self, event: HealthLow) -> None:
        """Handle low health event."""
        if self.state_machine:
            self.state_machine.transition(event)
        logger.debug(f"Health low: {event.health}")
    
    def _handle_waypoint_reached(self, event: WaypointReached) -> None:
        """Handle waypoint reached event."""
        if self.state_machine:
            self.state_machine.transition(event)
        if self.goal_manager:
            self.goal_manager.advance_goal(event)
        logger.debug(f"Waypoint reached: {event.waypoint_id}")
    
    def _handle_key_item_picked(self, event: KeyItemPicked) -> None:
        """Handle key item picked event."""
        if self.state_machine:
            self.state_machine.transition(event)
        if self.goal_manager:
            self.goal_manager.advance_goal(event)
        logger.debug(f"Key item picked: {event.item_name}")
    
    def _handle_scenario_completed(self, event: ScenarioCompleted) -> None:
        """Handle scenario completed event."""
        if self.state_machine:
            self.state_machine.transition(event)
        if self.goal_manager:
            self.goal_manager.advance_goal(event)
        logger.info(f"Scenario completed with score: {event.score}")
    
    def reset_episode(self) -> None:
        """Reset agent state for new episode."""
        self.step_count = 0
        self.current_episode_latents.clear()
        self.current_episode_actions.clear()
        self.current_episode_costs.clear()
        self.current_episode_rewards.clear()
        
        # Reset meta-learning context
        self.meta_context_history.clear()
        
        # Generate new goals and plan at episode start if LLM enabled
        if self.llm_controller and self.config.llm.enabled:
            self._llm_episode_start()
        
        logger.debug(f"SuperintelligenceAgent reset for episode {self.episode_count}")
    
    def act(self, observation: Observation, reward: float = 0.0) -> Action:
        """Select action with superintelligence capabilities."""
        start_time = time.time()
        
        # Encode observation to latent grid
        latent = self.encoder.encode(observation)
        self.current_episode_latents.append(latent)
        
        # Store reward
        self.current_episode_rewards.append(reward)
        
        # Update agent state with observation info
        self._update_agent_state(observation)
        
        # Process domain events from observation
        self._process_domain_events(observation, observation.info if isinstance(observation, dict) else {})
        
        # Compute intrinsic cost using latent representation
        # Extract features from latent for intrinsic cost computation
        latent_features = self._extract_latent_features(latent)
        intrinsic_cost = self.intrinsic_cost.compute(latent_features)
        self.current_episode_costs.append(intrinsic_cost)
        
        # Meta-learning: update context if using MetaNeuralCA
        if isinstance(self.world_model, MetaNeuralCA):
            self.world_model.update_meta_context(latent)
            if hasattr(self.world_model, 'current_context') and self.world_model.current_context is not None:
                self.meta_context_history.append(self.world_model.current_context)
        
        # Get current state machine state
        current_state = self.state_machine.get_current_state()
        
        # Create observation with enemy detection info for state machine
        enhanced_observation = {
            'raw_obs': observation,
            'enemy_prob': latent_features.get('enemy_prob', 0.0),
            'health': latent_features.get('health', 100.0),
            'ammo': latent_features.get('ammo', 50.0),
            'latent_features': latent_features
        }
        
        # Use state machine to determine action
        action = self.state_machine.act(enhanced_observation)
        
        # If state machine returns default action, use enhanced planning
        if action == 0:  # Default no-op action
            # Skill-based planning
            relevant_skills = self.skill_library.get_relevant_skills(latent, num_skills=3)
            
            # Enhanced planning with skills and meta-learning
            if relevant_skills and np.random.random() < 0.3:  # 30% chance to use skills
                action = self._skill_based_planning(latent, relevant_skills)
            else:
                # Standard planning with meta-learning
                action = self.planner.propose(latent)
        
        self.current_episode_actions.append(action)
        
        # Update step counters
        self.step_count += 1
        self.total_steps += 1
        self.skill_discovery_step += 1
        
        # Track metrics with enhanced information
        planning_time = time.time() - start_time
        self.metrics_tracker.log_step({
            "episode": self.episode_count,
            "step": self.step_count,
            "intrinsic_cost": intrinsic_cost,
            "planning_time": planning_time,
            "action": action,
            "reward": reward,
            "num_skills_used": len(relevant_skills) if 'relevant_skills' in locals() else 0,
            "fsm_state": current_state.value,
            "goal_progress": self.goal_manager.get_progress() if self.goal_manager else 0.0,
        })
        
        logger.debug(
            f"Superintelligence step {self.step_count}: action={action}, "
            f"ic={intrinsic_cost:.3f}, time={planning_time:.3f}s, "
            f"state={current_state.value}, goal_progress={self.goal_manager.get_progress() if self.goal_manager else 0.0:.2f}"
        )
        
        return action
    
    def _extract_latent_features(self, latent: LatentGrid) -> Dict[str, Any]:
        """Extract features from latent representation for intrinsic cost computation."""
        if isinstance(latent, torch.Tensor):
            latent_tensor = latent
        else:
            latent_tensor = torch.tensor(latent, device=self.config.training.device, dtype=torch.float32)
        
        latent_flat = latent_tensor.view(-1)
        
        # Basic features
        features = {
            "health": float(torch.mean(latent_flat).item()) * 100,
            "ammo": float(torch.std(latent_flat).item()) * 50,
            "kill_count": 0, "damage_taken": 0, "ammo_used": 0,
            "position": (0.0, 0.0, 0.0), "frame_delta": 1.0,
            "latent_energy": float(torch.norm(latent_flat).item()),
            "latent_entropy": float(torch.var(latent_flat).item()),
        }
        
        # Enemy detection based on latent patterns
        # High variance in latent space often indicates enemy presence
        latent_variance = float(torch.var(latent_flat).item())
        enemy_prob = min(1.0, latent_variance * 10.0)  # Scale variance to probability
        features["enemy_prob"] = enemy_prob
        
        # Add goal manager state if available
        if self.goal_manager:
            goal_state = self.goal_manager.get_state()
            features.update(goal_state)
        
        return features

    def _update_agent_state(self, observation: Observation) -> None:
        """Update agent state with observation information."""
        if self.goal_manager is None:
            return
        
        # Extract state information from observation
        state_info = {}
        
        if isinstance(observation, dict):
            # Extract from observation dict (enhanced VizDoom environment)
            state_info.update({
                "health": observation.get("health", 100),
                "ammo": observation.get("ammo", 50),
                "kill_count": observation.get("kill_count", 0),
                "position": observation.get("position", (0.0, 0.0, 0.0)),
                "selected_weapon": observation.get("selected_weapon", 0),
                "items": observation.get("items", {}),
                "mission_progress": observation.get("mission_progress", 0.0),
                "current_waypoint": observation.get("current_waypoint"),
                "waypoint_progress": observation.get("waypoint_progress", 0.0),
            })
        else:
            # Default values if observation is not a dict
            state_info.update({
                "health": 100,
                "ammo": 50,
                "kill_count": 0,
                "position": (0.0, 0.0, 0.0),
                "selected_weapon": 0,
                "items": {},
                "mission_progress": 0.0,
                "current_waypoint": None,
                "waypoint_progress": 0.0,
            })
        
        # Update goal manager state
        self.goal_manager.update_state(state_info)
    
    def _process_domain_events(self, observation: Observation, info: Dict[str, Any]) -> None:
        """Process domain events from observation and info."""
        # Check for enemy spotted
        if hasattr(observation, 'get') and callable(observation.get):
            enemy_prob = observation.get('enemy_prob', 0.0)
            if enemy_prob > 0.3:
                event = EnemySpotted(
                    enemy_prob=enemy_prob,
                    position=info.get('position', (0.0, 0.0, 0.0)),
                    timestamp=time.time()
                )
                self._handle_enemy_spotted(event)
        
        # Check for damage taken
        damage_taken = info.get('damage_taken', 0)
        if damage_taken > 0:
            event = TookDamage(
                damage=damage_taken,
                health=info.get('health', 100.0),
                timestamp=time.time()
            )
            self._handle_took_damage(event)
        
        # Check for low ammo
        ammo = info.get('ammo', 50.0)
        if ammo < 10.0:
            event = AmmoLow(
                ammo=ammo,
                timestamp=time.time()
            )
            self._handle_ammo_low(event)
        
        # Check for low health
        health = info.get('health', 100.0)
        if health < 30.0:
            event = HealthLow(
                health=health,
                timestamp=time.time()
            )
            self._handle_health_low(event)
        
        # Check for enemy killed (simplified - would need more sophisticated detection)
        kill_count = info.get('kill_count', 0)
        if kill_count > getattr(self, '_last_kill_count', 0):
            event = EnemyKilled(
                kill_count=kill_count,
                timestamp=time.time()
            )
            self._handle_enemy_killed(event)
            self._last_kill_count = kill_count
    
    def _skill_based_planning(self, latent: LatentGrid, skills: List[Skill]) -> Action:
        """Plan using discovered skills."""
        if not skills:
            return self.planner.propose(latent)
        
        # Evaluate skills for current state
        skill_values = []
        for skill in skills:
            # Use skill autoencoder to predict outcome
            skill_embedding = torch.tensor(skill.embedding, device=self.config.training.device)
            predicted_latent = self.skill_library.autoencoder.predict_with_skill(latent, skill_embedding)
            
            # Evaluate predicted outcome
            value, _ = self.critic(predicted_latent)
            skill_values.append(value.item())
        
        # Select best skill
        best_skill_idx = np.argmax(skill_values)
        best_skill = skills[best_skill_idx]
        
        # Return first action of the skill
        if best_skill.actions and len(best_skill.actions) > 0:
            return best_skill.actions[0]
        else:
            return self.planner.propose(latent)
    
    def train_step_superintelligence(self, batch: Dict[str, torch.Tensor], scale_loss: float = 1.0) -> Dict[str, float]:
        """Enhanced training step with all superintelligence components."""
        obs = batch["observations"].to(self.config.training.device)
        actions = batch["actions"].to(self.config.training.device)
        next_obs = batch["next_observations"].to(self.config.training.device)
        dones = batch["dones"].to(self.config.training.device)
        intrinsic_costs = batch["intrinsic_costs"].to(self.config.training.device)
        rewards = batch.get("rewards", torch.zeros_like(intrinsic_costs))
        
        # Standard losses
        world_model_loss = self._world_model_loss(obs, actions, next_obs)
        critic_loss = self._critic_loss(obs, intrinsic_costs, next_obs, dones)
        
        # Contrastive learning loss (if using contrastive encoder)
        contrastive_loss = torch.tensor(0.0, device=self.config.training.device)
        if hasattr(self.encoder, 'contrastive_loss'):
            contrastive_loss = self.encoder.contrastive_loss(obs)
        
        # Meta-learning loss (if using MetaNeuralCA)
        meta_loss = torch.tensor(0.0, device=self.config.training.device)
        if isinstance(self.world_model, MetaNeuralCA) and len(self.meta_context_history) > 1:
            # Use recent latents for meta-learning
            recent_latents = self.current_episode_latents[-10:] if len(self.current_episode_latents) >= 10 else self.current_episode_latents
            recent_actions = self.current_episode_actions[-10:] if len(self.current_episode_actions) >= 10 else self.current_episode_actions
            
            if len(recent_latents) >= 2:
                meta_loss = self.world_model.meta_loss(recent_latents, recent_actions)
        
        # Skill learning loss
        skill_loss = torch.tensor(0.0, device=self.config.training.device)
        if len(self.current_episode_latents) >= 2:
            skill_loss = self.skill_library.train_autoencoder(self.current_episode_latents)
            skill_loss = torch.tensor(skill_loss, device=self.config.training.device)
        
        # Adversarial training loss
        adversarial_loss = torch.tensor(0.0, device=self.config.training.device)
        if hasattr(self.config, 'adversarial_evaluation') and self.config.adversarial_evaluation.enabled:
            # Sample a few observations for adversarial training
            sample_obs = obs[:4]  # Use first 4 observations
            for i in range(sample_obs.shape[0]):
                original_latent = self.encoder(sample_obs[i:i+1])
                perturbed_latent = self.self_evaluator.adversarial_evaluator.generate_adversarial_perturbation(
                    original_latent, epsilon=self.config.adversarial_evaluation.epsilon
                )
                adv_loss = self.self_evaluator.adversarial_evaluator.adversarial_loss(original_latent, perturbed_latent)
                adversarial_loss += adv_loss
            adversarial_loss = adversarial_loss / sample_obs.shape[0]
        
        # Total loss with superintelligence components
        total_loss = (
            world_model_loss + 
            critic_loss +
            self.config.training.aux_weight * contrastive_loss +
            0.1 * meta_loss +
            0.05 * skill_loss +
            0.01 * adversarial_loss
        ) * scale_loss
        
        # Backward pass
        self.encoder_optimizer.zero_grad()
        self.world_model_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        
        if isinstance(self.world_model, MetaNeuralCA):
            self.meta_optimizer.zero_grad()
        
        self.skill_optimizer.zero_grad()
        
        total_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), self.config.training.gradient_clip)
        torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.config.training.gradient_clip)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.training.gradient_clip)
        
        if isinstance(self.world_model, MetaNeuralCA):
            torch.nn.utils.clip_grad_norm_(self.world_model.hypernetwork.parameters(), self.config.training.gradient_clip)
        
        torch.nn.utils.clip_grad_norm_(self.skill_library.autoencoder.parameters(), self.config.training.gradient_clip)
        
        # Note: Optimizer steps are now handled by step_optimizers() method for gradient accumulation
        
        # Update schedulers (only when optimizers step)
        if scale_loss == 1.0:  # Only update schedulers on full steps
            self.encoder_scheduler.step()
            self.world_model_scheduler.step()
            self.critic_scheduler.step()
        
        # Skill discovery
        if self.skill_discovery_step % 50 == 0:  # Every 50 steps
            self.skill_library.add_episode(self.current_episode_latents, self.current_episode_actions)
        
        metrics = {
            "world_model_loss": float(world_model_loss),
            "critic_loss": float(critic_loss),
            "contrastive_loss": float(contrastive_loss),
            "meta_loss": float(meta_loss),
            "skill_loss": float(skill_loss),
            "adversarial_loss": float(adversarial_loss),
            "total_loss": float(total_loss),
            "encoder_lr": self.encoder_scheduler.get_last_lr()[0],
            "num_skills": len(self.skill_library.skills),
        }
        
        return metrics
    
    def _world_model_loss(self, obs: torch.Tensor, actions: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
        """Compute world model loss."""
        batch_size = obs.shape[0]
        total_loss = 0.0
        
        for i in range(batch_size):
            # Encode current and next observations
            current_latent = self.encoder(obs[i:i+1])
            next_latent = self.encoder(next_obs[i:i+1])
            
            # Predict next latent
            predicted_latent = self.world_model.predict(current_latent, actions[i], steps=1)
            
            # Compute loss
            if isinstance(predicted_latent, torch.Tensor) and isinstance(next_latent, torch.Tensor):
                loss = nn.functional.mse_loss(predicted_latent, next_latent)
            else:
                pred_tensor = torch.tensor(predicted_latent, device=self.config.training.device)
                next_tensor = torch.tensor(next_latent, device=self.config.training.device)
                loss = nn.functional.mse_loss(pred_tensor, next_tensor)
            
            total_loss += loss
        
        return total_loss / batch_size
    
    def _critic_loss(self, obs: torch.Tensor, intrinsic_costs: torch.Tensor, next_obs: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """Compute critic loss."""
        batch_size = obs.shape[0]
        
        # Encode observations
        current_latents = []
        next_latents = []
        
        for i in range(batch_size):
            current_latent = self.encoder(obs[i:i+1])
            current_latents.append(current_latent)
            
            next_latent = self.encoder(next_obs[i:i+1])
            next_latents.append(next_latent)
        
        # Get value predictions
        current_values = []
        next_values = []
        predicted_costs = []
        
        for i in range(batch_size):
            curr_val, curr_ic = self.critic(current_latents[i])
            current_values.append(curr_val)
            predicted_costs.append(curr_ic)
            
            if not dones[i]:
                next_val, _ = self.critic(next_latents[i])
                next_values.append(next_val)
            else:
                next_values.append(0.0)
        
        current_values = torch.tensor(current_values, device=self.config.training.device)
        next_values = torch.tensor(next_values, device=self.config.training.device)
        predicted_costs = torch.tensor(predicted_costs, device=self.config.training.device)
        
        # TD targets
        gamma = self.config.critic.gamma
        td_targets = intrinsic_costs + gamma * next_values * (1 - dones)
        
        # Value loss
        value_loss = nn.functional.mse_loss(current_values, td_targets.detach())
        
        # Intrinsic cost prediction loss
        ic_loss = nn.functional.mse_loss(predicted_costs, intrinsic_costs)
        
        # Combined loss
        total_loss = (
            self.config.critic.value_loss_weight * value_loss +
            self.config.critic.ic_loss_weight * ic_loss
        )
        
        return total_loss
    
    def end_episode(self, final_observation: Observation, final_reward: float = 0.0) -> Dict[str, Any]:
        """End current episode with superintelligence evaluation."""
        # Encode final observation
        final_latent = self.encoder.encode(final_observation)
        
        # Extract features from final latent for intrinsic cost
        final_features = self._extract_latent_features(final_latent)
        final_ic = self.intrinsic_cost.compute(final_features)
        
        self.current_episode_latents.append(final_latent)
        self.current_episode_costs.append(final_ic)
        self.current_episode_rewards.append(final_reward)
        
        # Store episode in HDC memory
        if len(self.current_episode_actions) > 0:
            self.memory.add_episode(
                self.current_episode_latents[:-1],  # Exclude final state
                self.current_episode_actions
            )
        
        # Self-evaluation
        evaluation_metrics = self.self_evaluator.evaluate_episode(
            self.current_episode_latents,
            self.current_episode_actions,
            self.current_episode_rewards
        )
        
        # Skill discovery
        self.skill_library.add_episode(self.current_episode_latents, self.current_episode_actions)
        
        # Compute episode statistics
        total_ic = sum(self.current_episode_costs)
        avg_ic = total_ic / len(self.current_episode_costs) if self.current_episode_costs else 0.0
        total_reward = sum(self.current_episode_rewards)
        
        episode_stats = {
            "episode": self.episode_count,
            "steps": self.step_count,
            "total_intrinsic_cost": total_ic,
            "average_intrinsic_cost": avg_ic,
            "total_reward": total_reward,
            "final_intrinsic_cost": final_ic,
            "memory_episodes": self.memory.size(),
            "num_skills": len(self.skill_library.skills),
            **evaluation_metrics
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
        
        # Get improvement suggestions
        suggestions = self.self_evaluator.get_improvement_suggestions()
        if suggestions:
            logger.info(f"Improvement suggestions: {suggestions}")
        
        logger.info(
            f"Superintelligence episode {self.episode_count - 1} ended: "
            f"steps={self.step_count}, total_ic={total_ic:.3f}, "
            f"total_reward={total_reward:.3f}, skills={len(self.skill_library.skills)}"
        )
        
        return episode_stats
    
    def step_optimizers(self) -> None:
        """Step all optimizers (for gradient accumulation)."""
        self.encoder_optimizer.step()
        self.world_model_optimizer.step()
        self.critic_optimizer.step()
        
        if isinstance(self.world_model, MetaNeuralCA):
            self.meta_optimizer.step()
        
        self.skill_optimizer.step()
        
        # Update schedulers
        self.encoder_scheduler.step()
        self.world_model_scheduler.step()
        self.critic_scheduler.step()
    
    def get_superintelligence_diagnostics(self) -> Dict[str, Any]:
        """Get diagnostic information about superintelligence components."""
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
            "skill_library": self.skill_library.get_skill_statistics(),
            "self_evaluation": self.self_evaluator.get_evaluation_summary(),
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
                "max_steps": self.config.environment.max_episode_steps,
                "num_skills": len(self.skill_library.skills),
                "evaluation_summary": self.self_evaluator.get_evaluation_summary(),
            }
            
            # Propose goals
            task_hint = f"Complete {self.config.environment.name} task with superintelligence capabilities"
            self.current_goals = self.llm_controller.propose_goals(task_hint, world_summary)
            
            # Create constraints
            constraints = Constraints(
                max_damage=100.0,
                max_ammo_use=50.0,
                stall_thresh=0.05
            )
            
            # Create skills list
            skills = [
                Skill(name="meta_learning", length=10),
                Skill(name="skill_composition", length=15),
                Skill(name="adversarial_robustness", length=8),
                Skill(name="long_term_planning", length=20),
            ]
            
            # Generate plan sketch
            self.current_plan_hints = self.llm_controller.suggest_plan(
                self.current_goals, skills, constraints
            )
            
            # Apply plan hints to planner if it supports them
            if hasattr(self.planner, 'set_plan_hints'):
                self.planner.set_plan_hints(self.current_plan_hints)
            
            logger.info(f"LLM superintelligence goals: {self.current_goals.primary}, horizon: {self.current_goals.horizon}")
            
        except Exception as e:
            logger.warning(f"LLM episode start failed: {e}")
