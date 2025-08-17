"""Integration test for WaveJEPA agent on CartPole."""

import pytest
import torch

from wavejepa.config.loader import load_config
from wavejepa.application.agent import Agent
from wavejepa.infrastructure.envs.cartpole import create_environment
from wavejepa.infrastructure.perception.vector_encoder import create_vector_encoder
from wavejepa.infrastructure.worldmodel.neural_ca import NeuralCA
from wavejepa.infrastructure.critic.critic import ValueCritic
from wavejepa.infrastructure.planner.mpc import MPCPlanner
from wavejepa.domain.hdc import HDCMemory
from wavejepa.domain.intrinsic_cost import IntrinsicCostFactory
from wavejepa.application.configurator import create_configurator


@pytest.fixture
def cartpole_config():
    """Create test configuration for CartPole."""
    config_data = {
        "grid": {"channels": 16, "height": 4, "width": 4},
        "perception": {
            "modality": "vector",
            "encoder_type": "linear", 
            "input_dim": 4,
            "hidden_dims": [64],
            "activation": "relu",
            "dropout": 0.0
        },
        "world_model": {
            "ca_steps": 2,
            "perception_kernel_size": 3,
            "update_hidden_dim": 32,
            "action_dim": 2,
            "action_embedding_dim": 16,
            "ema_tau": 0.99,
            "prediction_steps": [1]
        },
        "critic": {
            "hidden_dims": [64],
            "activation": "relu",
            "dropout": 0.0,
            "gamma": 0.99,
            "td_steps": 1,
            "value_loss_weight": 1.0,
            "ic_loss_weight": 1.0
        },
        "hdc": {
            "hv_dim": 1000,
            "max_episodes": 10,
            "retrieval_top_k": 3,
            "cleanup_interval": 5,
            "similarity_threshold": 0.1
        },
        "planner": {
            "horizon": 5,
            "num_candidates": 20,
            "num_iterations": 1,
            "strategy": "random",
            "random_ratio": 1.0,
            "hdc_ratio": 0.0,
            "cem_enabled": False,
            "rollout_steps": 1,
            "terminal_value_weight": 0.99
        },
        "intrinsic_cost": {"cost_type": "cartpole"},
        "environment": {
            "name": "CartPole-v1",
            "max_episode_steps": 50,
            "render_mode": None,
            "env_kwargs": {}
        },
        "training": {
            "device": "cpu",
            "seed": 42
        },
        "configurator": {
            "adapt_horizon": False,
            "adapt_candidates": False,
            "performance_window": 5,
            "performance_threshold": 0.1
        }
    }
    
    from wavejepa.config.schemas import WaveJEPAConfig
    return WaveJEPAConfig(**config_data)


def test_agent_creation(cartpole_config):
    """Test that agent can be created with all components."""
    # Create environment
    env = create_environment(cartpole_config.environment, seed=42)
    
    # Create encoder
    encoder = create_vector_encoder(
        cartpole_config.perception,
        cartpole_config.grid,
        "cpu"
    )
    
    # Create world model
    world_model = NeuralCA(
        cartpole_config.world_model,
        cartpole_config.grid,
        "cpu"
    )
    
    # Create intrinsic cost
    intrinsic_cost = IntrinsicCostFactory.create("cartpole")
    
    # Create critic
    critic = ValueCritic(
        cartpole_config.critic,
        cartpole_config.grid,
        "cpu"
    )
    
    # Create memory
    memory = HDCMemory(
        latent_dim=16 * 4 * 4,  # channels * height * width
        hv_dim=1000,
        num_actions=2,
        device="cpu",
        seed=42
    )
    
    # Create planner
    planner = MPCPlanner(
        world_model=world_model,
        critic=critic,
        memory=memory,
        config=cartpole_config.planner,
        action_space_size=2,
        device="cpu",
        seed=42
    )
    
    # Create configurator
    configurator = create_configurator(cartpole_config.configurator)
    
    # Create agent
    agent = Agent(
        encoder=encoder,
        world_model=world_model,
        intrinsic_cost=intrinsic_cost,
        critic=critic,
        memory=memory,
        planner=planner,
        configurator=configurator,
        config=cartpole_config
    )
    
    assert agent is not None
    assert agent.episode_count == 0
    

def test_agent_episode(cartpole_config):
    """Test agent can run a short episode."""
    # Create minimal agent setup
    env = create_environment(cartpole_config.environment, seed=42)
    encoder = create_vector_encoder(cartpole_config.perception, cartpole_config.grid, "cpu")
    world_model = NeuralCA(cartpole_config.world_model, cartpole_config.grid, "cpu")
    intrinsic_cost = IntrinsicCostFactory.create("cartpole")
    critic = ValueCritic(cartpole_config.critic, cartpole_config.grid, "cpu")
    memory = HDCMemory(16*4*4, 1000, 2, "cpu", 42)
    planner = MPCPlanner(world_model, critic, memory, cartpole_config.planner, 2, "cpu", 42)
    configurator = create_configurator(cartpole_config.configurator)
    
    agent = Agent(encoder, world_model, intrinsic_cost, critic, memory, planner, configurator, cartpole_config)
    
    # Run short episode
    reset_result = env.reset(seed=42)
    obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
    agent.reset_episode()
    
    for step in range(5):
        action = agent.act(obs)
        assert isinstance(action, (int, torch.Tensor))
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            break
    
    # End episode
    stats = agent.end_episode(obs)
    
    assert stats["episode"] == 0
    assert stats["steps"] > 0
    assert "total_intrinsic_cost" in stats
    
    env.close()


if __name__ == "__main__":
    pytest.main([__file__])
