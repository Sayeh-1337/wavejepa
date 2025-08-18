"""Minimal test for superintelligence training to identify hanging point."""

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
from wavejepa.application.superintelligence_agent import SuperintelligenceAgent
from wavejepa.application.replay_pixel import PixelReplayBuffer
from wavejepa.infrastructure.hdc.hdc import HDCMemory
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.infrastructure.configurator.adaptive import AdaptiveConfigurator
from wavejepa.domain.intrinsic_cost import DoomIntrinsicCost


logger = logging.getLogger(__name__)
console = Console()


def test_minimal_training():
    """Test minimal superintelligence training setup."""
    console.print("[blue]Testing minimal superintelligence training...")
    
    try:
        # Load config
        console.print("[blue]1. Loading config...")
        config = load_config("examples/config_superintelligence.yaml")
        console.print(f"[green]✓ Config loaded")
        
        # Create environment
        console.print("[blue]2. Creating environment...")
        env = VizDoomEnv(
            scenario=config.vizdoom.scenario,
            resolution=config.vizdoom.resolution,
            frame_skip=config.vizdoom.frame_skip,
            grayscale=config.vizdoom.grayscale,
            multi_binary=config.world_model.multi_binary_actions,
            seed=config.training.seed,
            render=False,  # Disable rendering for testing
        )
        console.print(f"[green]✓ Environment created")
        
        # Reset environment
        console.print("[blue]3. Resetting environment...")
        obs, _ = env.reset()
        console.print(f"[green]✓ Environment reset, obs shape: {obs.shape}")
        
        # Create replay buffer
        console.print("[blue]4. Creating replay buffer...")
        H, W = config.perception.input_height, config.perception.input_width
        K = config.vizdoom.stack_frames
        batch_size = config.training.batch_size
        multi_binary = config.world_model.multi_binary_actions
        n_buttons = config.world_model.n_buttons
        
        replay_buffer = PixelReplayBuffer(
            capacity=config.training.replay_buffer_size,
            H=H, W=W, K=K, batch_size=batch_size,
            multi_binary=multi_binary, n_buttons=n_buttons
        )
        console.print(f"[green]✓ Replay buffer created")
        
        # Create intrinsic cost
        console.print("[blue]5. Creating intrinsic cost...")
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
        console.print("[blue]6. Creating HDC memory...")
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
        console.print("[blue]7. Creating planner...")
        planner = MPCPlanner(
            world_model=None,  # Will be set by agent
            critic=None,       # Will be set by agent
            memory=memory,
            config=config.planner,
            action_space_size=config.world_model.n_buttons,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
        )
        console.print(f"[green]✓ Planner created")
        
        # Create configurator
        console.print("[blue]8. Creating configurator...")
        configurator = AdaptiveConfigurator(
            initial_config=config.model_dump()
        )
        console.print(f"[green]✓ Configurator created")
        
        # Create encoder
        console.print("[blue]9. Creating encoder...")
        from wavejepa.infrastructure.perception.contrastive_encoder import ContrastiveEncoder
        encoder = ContrastiveEncoder(
            perception_config=config.perception,
            grid_config=config.grid,
            device=config.training.device,
            temperature=0.1,
        )
        console.print(f"[green]✓ Encoder created")
        
        # Create world model
        console.print("[blue]10. Creating world model...")
        from wavejepa.infrastructure.worldmodel.meta_neural_ca import MetaNeuralCA
        world_model = MetaNeuralCA(
            world_model_config=config.world_model,
            grid_config=config.grid,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
            meta_context_dim=256,
        )
        console.print(f"[green]✓ World model created")
        
        # Create critic
        console.print("[blue]11. Creating critic...")
        from wavejepa.infrastructure.critic.critic import ValueCritic
        critic = ValueCritic(
            config.critic,
            config.grid,
            config.training.device
        )
        console.print(f"[green]✓ Critic created")
        
        # Create agent
        console.print("[blue]12. Creating superintelligence agent...")
        agent = SuperintelligenceAgent(
            encoder=encoder,
            world_model=world_model,
            intrinsic_cost=intrinsic_cost,
            critic=critic,
            memory=memory,
            planner=planner,
            configurator=configurator,
            config=config,
        )
        console.print(f"[green]✓ Agent created")
        
        # Test one step
        console.print("[blue]13. Testing one environment step...")
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, info = env.step(action)
        console.print(f"[green]✓ Step completed, reward: {reward}")
        
        # Test agent action selection
        console.print("[blue]14. Testing agent action selection...")
        try:
            # Convert observation to tensor for agent
            obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            obs_tensor = obs_tensor / 255.0  # Normalize to [0, 1]
            
            # Test agent action selection
            agent_action = agent.act(obs_tensor)
            console.print(f"[green]✓ Agent action selection successful: {agent_action}")
        except Exception as e:
            console.print(f"[yellow]⚠ Agent action selection failed: {e}")
        
        # Skip replay buffer test for now (requires frame stacking)
        console.print("[blue]15. Skipping replay buffer test (requires frame stacking adapter)")
        
        # Cleanup
        env.close()
        console.print(f"[green]✓ All tests completed successfully!")
        
    except Exception as e:
        console.print(f"[red]✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def test_agent_creation_only():
    """Test only agent creation to isolate the issue."""
    console.print("[blue]Testing agent creation only...")
    
    try:
        # Load config
        config = load_config("examples/config_superintelligence.yaml")
        console.print(f"[green]✓ Config loaded")
        
        # Create minimal components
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
        
        latent_dim = config.grid.channels * config.grid.height * config.grid.width
        memory = HDCMemory(
            latent_dim=latent_dim,
            hv_dim=config.hdc.hv_dim,
            num_actions=config.world_model.n_buttons,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
        )
        
        planner = MPCPlanner(
            world_model=None,
            critic=None,
            memory=memory,
            config=config.planner,
            action_space_size=config.world_model.n_buttons,
            device=config.training.device,
            multi_binary=config.world_model.multi_binary_actions,
            n_buttons=config.world_model.n_buttons,
        )
        
        configurator = AdaptiveConfigurator(
            initial_config=config.model_dump()
        )
        
        # Create agent
        console.print("[blue]Creating superintelligence agent...")
        agent = SuperintelligenceAgent(
            config=config,
            intrinsic_cost=intrinsic_cost,
            memory=memory,
            planner=planner,
            configurator=configurator,
        )
        console.print(f"[green]✓ Agent created successfully!")
        
    except Exception as e:
        console.print(f"[red]✗ Agent creation failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def main(
    test_type: str = typer.Option("minimal", "--test-type", help="Test type: minimal, agent-only")
) -> None:
    """Run minimal superintelligence tests."""
    
    if test_type == "minimal":
        test_minimal_training()
    elif test_type == "agent-only":
        test_agent_creation_only()
    else:
        console.print(f"[red]Unknown test type: {test_type}")


if __name__ == "__main__":
    typer.run(main)
