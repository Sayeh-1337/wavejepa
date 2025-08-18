"""Debug script for superintelligence training to identify hanging issues."""

import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
from rich.console import Console
import typer

from wavejepa.config.loader import load_config
from wavejepa.infrastructure.envs.vizdoom import VizDoomEnv
from wavejepa.infrastructure.worldmodel.meta_neural_ca import MetaNeuralCA
from wavejepa.infrastructure.perception.contrastive_encoder import ContrastiveEncoder
from wavejepa.infrastructure.critic.critic import ValueCritic
from wavejepa.infrastructure.hdc.hdc import HDCMemory
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.infrastructure.configurator.adaptive import AdaptiveConfigurator
from wavejepa.domain.intrinsic_cost_doom import DoomIntrinsicCost


logger = logging.getLogger(__name__)
console = Console()


def test_environment_creation(config_file: str):
    """Test VizDoom environment creation."""
    console.print("[blue]Testing VizDoom environment creation...")
    
    try:
        config = load_config(config_file)
        console.print(f"[green]✓ Config loaded successfully")
        
        # Test environment creation
        console.print("[blue]Creating VizDoom environment...")
        env = VizDoomEnv(
            scenario=config.vizdoom.scenario,
            resolution=config.vizdoom.resolution,
            frame_skip=config.vizdoom.frame_skip,
            grayscale=config.vizdoom.grayscale,
            multi_binary=config.world_model.multi_binary_actions,
            seed=config.training.seed,
            render=False,  # Disable rendering for debugging
        )
        console.print(f"[green]✓ Environment created successfully")
        
        # Test environment reset
        console.print("[blue]Testing environment reset...")
        obs, _ = env.reset()
        console.print(f"[green]✓ Environment reset successful, observation shape: {obs.shape}")
        
        # Test one step
        console.print("[blue]Testing environment step...")
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)
        console.print(f"[green]✓ Environment step successful, reward: {reward}")
        
        env.close()
        console.print(f"[green]✓ Environment closed successfully")
        
    except Exception as e:
        console.print(f"[red]✗ Environment test failed: {e}")
        raise


def test_component_creation(config_file: str):
    """Test superintelligence component creation."""
    console.print("[blue]Testing superintelligence component creation...")
    
    try:
        config = load_config(config_file)
        
        # Test contrastive encoder
        console.print("[blue]Creating contrastive encoder...")
        encoder = ContrastiveEncoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=config.training.device,
            temperature=0.1,
        )
        console.print(f"[green]✓ Contrastive encoder created")
        
        # Test meta-learning world model
        console.print("[blue]Creating meta-learning world model...")
        world_model = MetaNeuralCA(
            world_model_config=config.world_model,
            grid_config=config.grid,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
            meta_context_dim=256,
        )
        console.print(f"[green]✓ Meta-learning world model created")
        
        # Test critic
        console.print("[blue]Creating critic...")
        critic = ValueCritic(
            config.critic,
            config.grid,
            config.training.device
        )
        console.print(f"[green]✓ Critic created")
        
        # Test HDC memory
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
        
        # Test planner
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
        
        # Test intrinsic cost
        console.print("[blue]Creating intrinsic cost...")
        intrinsic_cost = DoomIntrinsicCost(
            w_damage=config.intrinsic_cost.w_damage,
            w_ammo=config.intrinsic_cost.w_ammo,
            w_stall=config.intrinsic_cost.w_stall,
            w_density=0.5,
            w_focus=-0.3,
            w_align=0.2,
            stall_thresh=config.intrinsic_cost.stall_thresh,
            damage_scale=config.intrinsic_cost.damage_scale,
            ammo_scale=config.intrinsic_cost.ammo_scale,
        )
        console.print(f"[green]✓ Intrinsic cost created")
        
        # Test configurator
        console.print("[blue]Creating configurator...")
        configurator = AdaptiveConfigurator(
            initial_config=config.model_dump()
        )
        console.print(f"[green]✓ Configurator created")
        
        # Test new superintelligence components
        console.print("[blue]Testing new superintelligence components...")
        
        # Test event bus
        from wavejepa.application.events import InMemoryEventBus
        event_bus = InMemoryEventBus()
        console.print(f"[green]✓ Event bus created")
        
        # Test goal manager
        from wavejepa.application.goal_manager import HierarchicalGoalManager, GoalFactory
        goal_manager = HierarchicalGoalManager()
        scenario = GoalFactory.create_basic_scenario()
        goal_manager.set_scenario_goal(scenario)
        console.print(f"[green]✓ Goal manager created")
        
        # Test state machine
        from wavejepa.application.agent_state_machine import FiniteStateMachine
        state_machine = FiniteStateMachine(action_space_size=8)
        console.print(f"[green]✓ State machine created")
        
        # Test candidate mixer
        from wavejepa.infrastructure.planner.candidate_mixer import MixedCandidateMixer
        candidate_mixer = MixedCandidateMixer(
            action_space_size=8,
            random_ratio=0.6,
            skill_ratio=0.3,
            hybrid_ratio=0.1
        )
        console.print(f"[green]✓ Candidate mixer created")
        
        # Test macro actions
        from wavejepa.infrastructure.skills.macro_actions import MacroActionFactory
        macro_actions = MacroActionFactory.create_default_macro_actions()
        console.print(f"[green]✓ Macro actions created ({len(macro_actions)} actions)")
        
        console.print(f"[green]✓ All components created successfully")
        
    except Exception as e:
        console.print(f"[red]✗ Component creation failed: {e}")
        raise


def test_forward_pass(config_file: str):
    """Test forward pass through components."""
    console.print("[blue]Testing forward pass through components...")
    
    try:
        config = load_config(config_file)
        
        # Create components
        encoder = ContrastiveEncoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=config.training.device,
            temperature=0.1,
        )
        
        world_model = MetaNeuralCA(
            world_model_config=config.world_model,
            grid_config=config.grid,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
            meta_context_dim=256,
        )
        
        critic = ValueCritic(
            config.critic,
            config.grid,
            config.training.device
        )
        
        # Create dummy input
        batch_size = 2
        obs = torch.randn(batch_size, config.perception.input_channels, 
                         config.perception.input_height, config.perception.input_width,
                         device=config.training.device)
        
        # Test encoder
        console.print("[blue]Testing encoder forward pass...")
        latent = encoder.encode(obs)
        console.print(f"[green]✓ Encoder forward pass successful, latent shape: {latent.shape}")
        
        # Test world model
        console.print("[blue]Testing world model forward pass...")
        if config.world_model.multi_binary_actions:
            # For multi-binary actions, create one-hot encoded action vectors
            action = torch.zeros(batch_size, config.world_model.n_buttons, device=config.training.device)
            # Randomly activate some buttons for each batch
            for i in range(batch_size):
                num_active = torch.randint(1, min(4, config.world_model.n_buttons + 1), (1,)).item()
                active_buttons = torch.randperm(config.world_model.n_buttons)[:num_active]
                action[i, active_buttons] = 1.0
        else:
            # For discrete actions, create single action indices
            action = torch.randint(0, config.world_model.n_buttons, (batch_size,), device=config.training.device)
        predicted_latent = world_model.predict(latent, action, steps=1)
        console.print(f"[green]✓ World model forward pass successful")
        
        # Test critic
        console.print("[blue]Testing critic forward pass...")
        # Test with single latent (first one from batch)
        single_latent = latent[0:1]  # Keep batch dimension for critic
        value, intrinsic_cost = critic(single_latent)
        console.print(f"[green]✓ Critic forward pass successful, value: {value:.4f}, ic: {intrinsic_cost:.4f}")
        
        console.print(f"[green]✓ All forward passes successful")
        
    except Exception as e:
        console.print(f"[red]✗ Forward pass failed: {e}")
        raise


def debug_superintelligence(
    config_file: str = typer.Option("examples/config_superintelligence.yaml", "--config", help="Path to YAML config file"),
    test_env: bool = typer.Option(True, "--test-env", help="Test environment creation"),
    test_components: bool = typer.Option(True, "--test-components", help="Test component creation"),
    test_forward: bool = typer.Option(True, "--test-forward", help="Test forward pass"),
) -> None:
    """Debug superintelligence training to identify hanging issues."""
    
    console.print("[blue]Starting superintelligence debugging...")
    
    try:
        if test_env:
            test_environment_creation(config_file)
        
        if test_components:
            test_component_creation(config_file)
        
        if test_forward:
            test_forward_pass(config_file)
        
        console.print("[green]✓ All tests passed! Superintelligence components are working correctly.")
        
    except Exception as e:
        console.print(f"[red]✗ Debugging failed: {e}")
        raise


if __name__ == "__main__":
    typer.run(debug_superintelligence)
